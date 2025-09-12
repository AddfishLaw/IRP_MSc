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
    # parser.add_argument('-ld', '--logging_dir', type=str, default="logs", help="Logging dir.")
    parser.add_argument('-mp', '--mixed_precision', type=str, default="fp16", choices=["no", "fp16", "bf16"],
                        help="Whether to do mixed precision")
    parser.add_argument('--single_img_path', type=str, default='/root/autodl-tmp/datasets/Test/ISBI2016_ISIC_Part3B_Test_Data/ISIC_0000013.jpg',
                        help='Path to a single image file for inference (if provided, will do single-image inference).')

    # parser.add_argument('-img', '--img_folder', type=str, default='/root/autodl-tmp/datasets/Test/ISBI2016_ISIC_Part3B_Test_Data',
    #                     help='The image file path from data_path')
    # parser.add_argument('-csv', '--csv_file', type=str, default='/root/autodl-tmp/datasets/Test/ISBI2016_ISIC_Part3B_Test_GroundTruth.csv',
    #                     help='The csv file to load in from data_path')
    parser.add_argument('-sc', '--self_condition', action='store_true', help='Whether to do self condition')
    parser.add_argument('-ic', '--mask_channels', type=int, default=1, help='input channels for training (default: 3)')
    parser.add_argument('-c', '--input_img_channels', type=int, default=3,
                        help='output channels for training (default: 3)')
    parser.add_argument('-is', '--image_size', type=int, default=128, help='input image size (default: 128)')
    # parser.add_argument('-dd', '--data_path', default='/root/autodl-tmp/datasets', help='directory of input image')
    parser.add_argument('-d', '--dim', type=int, default=64, help='dim (default: 64)')
    parser.add_argument('-e', '--epochs', type=int, default=10000, help='number of epochs (default: 10000)')
    parser.add_argument('-bs', '--batch_size', type=int, default=1, help='batch size to train on (default: 8)')
    parser.add_argument('--timesteps', type=int, default=1000, help='number of timesteps (default: 1000)')
    parser.add_argument('-ds', '--dataset', default='ISIC', help='Dataset to use')
    # parser.add_argument('--save_every', type=int, default=100, help='save_every n epochs (default: 100)')
    parser.add_argument('--num_ens', type=int, default=3,
                        help='number of times to sample to make an ensable of predictions like in the paper (default: 5)')
    parser.add_argument('--load_model_from', default='/root/autodl-tmp/output/checkpoints/state_dict_epoch_370_loss_0.19563992251642048.pt', help='path to pt file to load from')
    parser.add_argument('--save_uncertainty', action='store_true',
                        help='Whether to store the uncertainty in predictions (only works for ensablmes)')

    return parser.parse_args()


def infer_single_image(diffusion, args, image_path, device):
    
    image_pil = Image.open(image_path).convert('RGB')

    # ------- 1) 定义与数据集一致的预处理 transforms -------
    if args.dataset == 'ISIC':
        transform_list = [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor()
        ]
    elif args.dataset == 'generic':
        transform_list = [
            transforms.ToPILImage(),    # 如果你要读入的是 numpy 或者 PIL，需要根据情况调整
            transforms.Resize(args.image_size),
            transforms.ToTensor()
        ]
    else:
        raise NotImplementedError(f"Dataset {args.dataset} 未实现对应的预处理逻辑。")
    
    transform_infer = transforms.Compose(transform_list)
    
    # 2) 打开图像并转换为 Tensor
    input_tensor = transform_infer(image_pil)
    input_tensor = input_tensor.unsqueeze(0).to(device)  # <-- 用 device
    
    # 3) 多次采样
    num_ens = args.num_ens
    _, _, H, W = input_tensor.shape
    preds = torch.zeros((num_ens, 1, H, W), device=device)
    
    with torch.no_grad():
        for i in range(num_ens):
            # diffusion.sample -> (batch, 1, H, W)
            pred_mask = diffusion.sample(input_tensor)   
            preds[i] = pred_mask[0]

    # 4) 计算均值和标准差
    preds_mean = preds.mean(dim=0)  # (1, H, W)
    preds_std = preds.std(dim=0)    # (1, H, W)

    # 5) 返回到 CPU
    preds_mean = preds_mean.squeeze(0).cpu().numpy()  # (H, W)
    preds_std = preds_std.squeeze(0).cpu().numpy()    # (H, W)

    return preds_mean, preds_std


def run_inference(image_path):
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
        sampling_timesteps=20,
    ).to(accelerator.device)

    if args.load_model_from is not None:
        save_dict = torch.load(args.load_model_from)
        diffusion.model.load_state_dict(save_dict['model_state_dict'])

    base_name = os.path.splitext(os.path.basename(image_path))[0]
    out_mean = [None, None]
    out_mask = [None, None]
    
    for run_i in range(2):

        preds_mean, preds_std = infer_single_image(diffusion, 
                                                   args, 
                                                   image_path,
                                                   device=accelerator.device)

        out_mean[run_i] = (preds_mean - preds_mean.min()) / (preds_mean.max() - preds_mean.min() + 1e-8)
        mean = (out_mean[run_i] * 255).astype(np.uint8)
        
        _, otsu_mask = cv2.threshold(mean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        out_mask[run_i] = (otsu_mask > 0).astype(np.uint8)
        
    return out_mean[0], out_mean[1], out_mask[0], out_mask[1]