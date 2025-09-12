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
    parser.add_argument('--num_ens', type=int, default=5,
                        help='number of times to sample to make an ensable of predictions like in the paper (default: 5)')
    parser.add_argument('--load_model_from', default='/root/autodl-tmp/output/checkpoints/state_dict_epoch_370_loss_0.19563992251642048.pt', help='path to pt file to load from')
    parser.add_argument('--save_uncertainty', action='store_true',
                        help='Whether to store the uncertainty in predictions (only works for ensablmes)')

    return parser.parse_args()


def apply_scribble_constraint(pred_mask, scribble_mask, alpha_pos, alpha_neg, device):
    """
    对预测结果应用涂鸦约束，支持正负涂鸦的独立控制
    pred_mask: (1,H,W) 预测概率
    scribble_mask: (1, H, W)，正涂鸦用 +1，负涂鸦用 -1，未标记用 0
    alpha_pos: [0,1]，正涂鸦软融合强度
    alpha_neg: [0,1]，负涂鸦抑制强度，通常设为 1
    """
    if scribble_mask is None or (alpha_pos == 0 and alpha_neg == 0):
        return pred_mask

    pos = (scribble_mask > 0).float()
    neg = (scribble_mask < 0).float()

    # 对正区：软推向 1；对负区：软推向 0（alpha_neg=1 就是硬清零）
    result = pred_mask * (1 - alpha_pos * pos - alpha_neg * neg) \
             + pos * alpha_pos * 1 \
             + 0 * alpha_neg * neg

    return result


def infer_single_image_with_control(diffusion, args, image_path, positive_mask=None, negative_mask=None, alpha_value=0.5, device=None):
    """
    Control-guided single-image inference.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    image_pil = Image.open(image_path).convert('RGB')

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
        raise NotImplementedError(f"Dataset {args.dataset} preprocessing logic not implemented.")
    
    transform_infer = transforms.Compose(transform_list)
    
    input_tensor = transform_infer(image_pil)
    input_tensor = input_tensor.unsqueeze(0).to(device)
    
    # Build scribble mask
    scribble_mask = None
    if positive_mask is not None or negative_mask is not None:
        # Combine positive and negative masks
        combined_mask = np.zeros((args.image_size, args.image_size), dtype=np.float32)
        if positive_mask is not None:
            combined_mask += positive_mask
        if negative_mask is not None:
            combined_mask -= negative_mask
        
        # To tensor
        scribble_mask = torch.from_numpy(combined_mask).unsqueeze(0).unsqueeze(0).to(device)
    
    # Ensemble sampling
    num_ens = args.num_ens
    _, _, H, W = input_tensor.shape
    preds = torch.zeros((num_ens, 1, H, W), device=device)
    
    with torch.no_grad():
        for i in range(num_ens):
            pred_mask = diffusion.sample(input_tensor)
            
            # Apply constraint if scribble exists
            if scribble_mask is not None and alpha_value > 0:
                pred_tensor = pred_mask.unsqueeze(0) if pred_mask.dim() == 3 else pred_mask
                pred_tensor = apply_scribble_constraint(
                    pred_tensor,
                    scribble_mask,
                    alpha_pos=alpha_value,
                    alpha_neg=1.0,
                    device=device
                )
                
                if pred_tensor.dim() == 4:
                    pred_tensor = pred_tensor.squeeze(0)
                
                preds[i] = pred_tensor
            else:
                pred_tensor = pred_mask.unsqueeze(0) if pred_mask.dim() == 3 else pred_mask
                preds[i] = pred_tensor

    # Mean and std of ensemble
    preds_mean = preds.mean(dim=0)  # (1, H, W)
    preds_std = preds.std(dim=0)    # (1, H, W)

    # To CPU
    preds_mean = preds_mean.squeeze(0).cpu().numpy()  # (H, W)
    preds_std = preds_std.squeeze(0).cpu().numpy()    # (H, W)

    return preds_mean, preds_std


def run_inpainting_inference(image_path, positive_mask=None, negative_mask=None, alpha_value=0.5):
    """
    Control-guided main inference function.
    """
    args = parse_args()

    inference_dir = os.path.join(args.output_dir, 'inference')
    os.makedirs(inference_dir, exist_ok=True)
    
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
    )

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
        sampling_timesteps=100,
    ).to(accelerator.device)

    if args.load_model_from is not None:
        save_dict = torch.load(args.load_model_from)
        diffusion.model.load_state_dict(save_dict['model_state_dict'])

    preds_mean, preds_std = infer_single_image_with_control(
        diffusion, 
        args, 
        image_path,
        positive_mask,
        negative_mask,
        alpha_value,
        device=accelerator.device
    )

    # Post-process
    out_mean = (preds_mean - preds_mean.min()) / (preds_mean.max() - preds_mean.min() + 1e-8)
    mean = (out_mean * 255).astype(np.uint8)
    _, otsu_mask = cv2.threshold(mean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out_mask = (otsu_mask > 0).astype(np.uint8)
            
    return out_mean, out_mask


def run_control_guided_inference(image_path, positive_mask=None, negative_mask=None, alpha_value=0.5):
    """
    Public control-guided inference.
    """
    return run_inpainting_inference(image_path, positive_mask, negative_mask, alpha_value)

def run_inference(image_path):
    return run_inpainting_inference(image_path, None, None, 0.0)


if __name__ == "__main__":
    image_path = "/root/autodl-tmp/datasets/Test/ISBI2016_ISIC_Part3B_Test_Data/ISIC_0000013.jpg"
    out_mean, out_mask = run_control_guided_inference(image_path)
    print(f"Inference completed, output mask shape: {out_mask.shape}")