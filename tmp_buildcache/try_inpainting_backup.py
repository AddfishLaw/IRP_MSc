import os
import argparse
from tqdm import tqdm
import torch
import torchvision.transforms as transforms
from med_seg_diff_pytorch import Unet, MedSegDiff
from med_seg_diff_pytorch.dataset import ISICDataset, GenericNpyDataset
from accelerate import Accelerator
from skimage.io import imsave
from PIL import Image
import numpy as np
import random
import cv2

## Parse CLI arguments ##
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-od', '--output_dir', type=str, default="/root/autodl-tmp/output", help="Output dir.")
    parser.add_argument('-mp', '--mixed_precision', type=str, default="fp16", choices=["no", "fp16", "bf16"],
                        help="Whether to do mixed precision")
    parser.add_argument('-sc', '--self_condition', action='store_true', help='Whether to do self condition')
    parser.add_argument('-ic', '--mask_channels', type=int, default=1, help='input channels for training (default: 3)')
    parser.add_argument('-c', '--input_img_channels', type=int, default=3,
                        help='output channels for training (default: 3)')
    parser.add_argument('-is', '--image_size', type=int, default=128, help='input image size (default: 128)')
    parser.add_argument('-d', '--dim', type=int, default=64, help='dim (default: 64)')
    parser.add_argument('-e', '--epochs', type=int, default=10000, help='number of epochs (default: 10000)')
    parser.add_argument('-bs', '--batch_size', type=int, default=1, help='batch size to train on (default: 8)')
    parser.add_argument('--timesteps', type=int, default=1000, help='number of timesteps (default: 1000)')
    parser.add_argument('-ds', '--dataset', default='ISIC', help='Dataset to use')
    parser.add_argument('--num_ens', type=int, default=2,
                        help='number of times to sample to make an ensable of predictions like in the paper (default: 5)')
    parser.add_argument('--load_model_from', default='/root/autodl-tmp/output/checkpoints/state_dict_epoch_370_loss_0.19563992251642048.pt', help='path to pt file to load from')
    parser.add_argument('--save_uncertainty', action='store_true',
                        help='Whether to store the uncertainty in predictions (only works for ensablmes)')

    return parser.parse_args()


def apply_soft_clamp(pred_mask, scribble_mask, alpha_value, device):
    """
    对预测结果应用soft clamp
    pred_mask: 模型预测的mask (batch, 1, H, W)
    scribble_mask: 用户绘制的涂鸦mask (batch, 1, H, W)
    alpha_value: 控制约束强度 (0-1)
    """
    if scribble_mask is None or alpha_value == 0:
        return pred_mask
    
    # 软约束：混合预测值和涂鸦值
    # 涂鸦mask中的正值表示前景，负值表示背景
    binary_scribble = (scribble_mask > 0).float()
    
    # 应用alpha权重进行软约束
    # 在涂鸦区域，混合预测值和涂鸦值
    # 在非涂鸦区域，保持原始预测值
    scribble_region = (torch.abs(scribble_mask) > 0).float()
    
    # 混合预测值和涂鸦值
    result = pred_mask * (1 - alpha_value * scribble_region) + \
             binary_scribble * alpha_value * scribble_region
    
    return result


def infer_single_image_with_inpainting(diffusion, args, image_path, positive_mask=None, negative_mask=None, alpha_value=0.5, device=None):
    """
    带inpainting功能的单图像推理
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    image_pil = Image.open(image_path).convert('RGB')

    # 1) 定义与数据集一致的预处理 transforms
    if args.dataset == 'ISIC':
        transform_list = [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor()
        ]
    elif args.dataset == 'generic':
        transform_list = [
            transforms.ToPILImage(),
            transforms.Resize(args.image_size),
            transforms.ToTensor()
        ]
    else:
        raise NotImplementedError(f"Dataset {args.dataset} 未实现对应的预处理逻辑。")
    
    transform_infer = transforms.Compose(transform_list)
    
    # 2) 打开图像并转换为 Tensor
    input_tensor = transform_infer(image_pil)
    input_tensor = input_tensor.unsqueeze(0).to(device)
    
    # 3) 处理涂鸦mask
    scribble_mask = None
    if positive_mask is not None or negative_mask is not None:
        # 合并正负mask
        combined_mask = np.zeros((args.image_size, args.image_size), dtype=np.float32)
        if positive_mask is not None:
            combined_mask += positive_mask
        if negative_mask is not None:
            combined_mask -= negative_mask
        
        # 转换为tensor
        scribble_mask = torch.from_numpy(combined_mask).unsqueeze(0).unsqueeze(0).to(device)
    
    # 4) 多次采样
    num_ens = args.num_ens
    _, _, H, W = input_tensor.shape
    preds = torch.zeros((num_ens, 1, H, W), device=device)
    
    print(f"try_inpainting: 开始多次采样，次数: {num_ens}")
    with torch.no_grad():
        for i in range(num_ens):
            print(f"try_inpainting: 第{i+1}次采样...")
            # 使用原始采样方法
            pred_mask = diffusion.sample(input_tensor)
            
            # 如果有涂鸦mask，应用soft clamp后处理
            if scribble_mask is not None and alpha_value > 0:
                # 将预测结果转换为tensor格式（pred_mask已经是tensor）
                pred_tensor = pred_mask.unsqueeze(0) if pred_mask.dim() == 3 else pred_mask
                
                # 应用soft clamp
                pred_tensor = apply_soft_clamp(pred_tensor, scribble_mask, alpha_value, device)
                
                # 确保维度正确
                if pred_tensor.dim() == 4:
                    pred_tensor = pred_tensor.squeeze(0)
                
                preds[i] = pred_tensor
            else:
                # 没有涂鸦时，直接使用原始预测结果
                pred_tensor = pred_mask.unsqueeze(0) if pred_mask.dim() == 3 else pred_mask
                preds[i] = pred_tensor

    # 5) 计算均值和标准差
    preds_mean = preds.mean(dim=0)  # (1, H, W)
    preds_std = preds.std(dim=0)    # (1, H, W)

    # 6) 返回到 CPU
    preds_mean = preds_mean.squeeze(0).cpu().numpy()  # (H, W)
    preds_std = preds_std.squeeze(0).cpu().numpy()    # (H, W)

    return preds_mean, preds_std


def run_inpainting_inference(image_path, positive_mask=None, negative_mask=None, alpha_value=0.5):
    """
    带inpainting功能的推理主函数
    """
    print(f"try_inpainting: 开始推理，图像路径: {image_path}")
    print(f"try_inpainting: 正区域mask: {positive_mask is not None}")
    print(f"try_inpainting: 负区域mask: {negative_mask is not None}")
    print(f"try_inpainting: Alpha值: {alpha_value}")
    
    args = parse_args()

    inference_dir = os.path.join(args.output_dir, 'inference')
    os.makedirs(inference_dir, exist_ok=True)
    
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
    )

    ## DEFINE MODEL ##
    model = Unet(
        dim=args.dim,
        image_size=args.image_size,
        dim_mults=(1, 2, 4, 8),
        mask_channels=args.mask_channels,
        input_img_channels=args.input_img_channels,
        self_condition=args.self_condition
    )

    diffusion = MedSegDiff(
        model,
        timesteps=args.timesteps,
        sampling_timesteps=50,
    ).to(accelerator.device)

    if args.load_model_from is not None:
        save_dict = torch.load(args.load_model_from)
        diffusion.model.load_state_dict(save_dict['model_state_dict'])

    print(f"try_inpainting: 模型加载完成，开始推理...")
    
    # 运行带inpainting的推理
    preds_mean, preds_std = infer_single_image_with_inpainting(
        diffusion, 
        args, 
        image_path,
        positive_mask,
        negative_mask,
        alpha_value,
        device=accelerator.device
    )

    print(f"try_inpainting: 推理完成，开始后处理...")
    
    # 后处理
    out_mean = (preds_mean - preds_mean.min()) / (preds_mean.max() - preds_mean.min() + 1e-8)
    mean = (out_mean * 255).astype(np.uint8)
    _, otsu_mask = cv2.threshold(mean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out_mask = (otsu_mask > 0).astype(np.uint8)
    
    print(f"try_inpainting: 后处理完成，输出mask形状: {out_mask.shape}")
            
    return out_mean, out_mask


# 为了兼容性，保留原始推理函数
def run_inference(image_path):
    """
    原始推理函数，不带inpainting
    """
    return run_inpainting_inference(image_path, None, None, 0.0)


if __name__ == "__main__":
    # 测试代码
    image_path = "/root/autodl-tmp/datasets/Test/ISBI2016_ISIC_Part3B_Test_Data/ISIC_0000013.jpg"
    out_mean, out_mask = run_inpainting_inference(image_path)
    print(f"推理完成，输出mask形状: {out_mask.shape}") 