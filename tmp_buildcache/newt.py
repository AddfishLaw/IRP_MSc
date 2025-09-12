# grid_runtime_dice_min.py
import os
import csv
import time
import argparse
from contextlib import nullcontext

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
import cv2
from tqdm import tqdm

# —— 你的库（与示例一致）——
from med_seg_diff_pytorch import Unet, MedSegDiff

# ----------------------------
# Args
# ----------------------------
def parse_args():
    p = argparse.ArgumentParser("Grid benchmark: model-only runtime (p95) + single Dice gate")

    # 数据/模型
    p.add_argument('--single_img_path', type=str, default="/root/autodl-tmp/datasets/Train/ISBI2016_ISIC_Part3B_Training_Data/ISIC_0000000.jpg")
    p.add_argument('--gt_mask_path', type=str, default="/root/autodl-tmp/datasets/Train/ISBI2016_ISIC_Part3B_Training_Data/ISIC_0000000_Segmentation.png")
    p.add_argument('--load_model_from', type=str, default="/root/autodl-tmp/output/checkpoints/state_dict_epoch_370_loss_0.19563992251642048.pt")
    p.add_argument('-ds', '--dataset', default='ISIC', choices=['ISIC', 'generic'])
    p.add_argument('-is', '--image_size', type=int, default=128)
    p.add_argument('-d', '--dim', type=int, default=64)
    p.add_argument('-ic', '--mask_channels', type=int, default=1)
    p.add_argument('-c', '--input_img_channels', type=int, default=3)
    p.add_argument('-sc', '--self_condition', action='store_true')
    p.add_argument('--timesteps', type=int, default=1000,
                   help='扩散总步数（训练/噪声表），非采样步数')

    # 网格
    p.add_argument('--min_ens', type=int, default=1)
    p.add_argument('--max_ens', type=int, default=10)
    p.add_argument('--sampling_steps_list', type=str, default="1,2,3,4,5,6,7,8,9,10,11,13,15,17,19,22,25,29,33,38,44,50",
                   help="逗号分隔，比如 '10,20,30,50,75,100'")
    p.add_argument('--warmup', type=int, default=1,
                   help='每个参数组合的预热轮数（不计时统计）')
    p.add_argument('--repeats', type=int, default=10,
                   help='每个参数组合重复次数（计时统计）')

    # 精度阈值
    p.add_argument('--dice_thresholds', type=str, default="0.90,0.95",
                   help="同时记录 0.90 与 0.95，可自定义，比如 '0.85,0.90,0.95'")

    # 其他
    p.add_argument('-mp', '--mixed_precision', type=str, default="fp16",
                   choices=["no", "fp16", "bf16"])
    p.add_argument('-od', '--output_dir', type=str, default="/root/autodl-tmp/output")
    p.add_argument('--csv_name', type=str, default="aggregated.csv")

    return p.parse_args()

# ----------------------------
# Utils
# ----------------------------
def build_model(args, device):
    model = Unet(
        dim=args.dim,
        image_size=args.image_size,
        dim_mults=(1, 2, 4, 8),
        mask_channels=args.mask_channels,
        input_img_channels=args.input_img_channels,
        self_condition=args.self_condition
    )
    sd = torch.load(args.load_model_from, map_location='cpu')
    state = sd['model_state_dict'] if isinstance(sd, dict) and 'model_state_dict' in sd else sd
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model

def build_diffusion(model, args, sampling_steps, device):
    return MedSegDiff(
        model,
        timesteps=args.timesteps,
        sampling_timesteps=sampling_steps
    ).to(device)

def make_transform(args):
    if args.dataset == 'ISIC':
        return transforms.Compose([
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor()
        ])
    else:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(args.image_size),
            transforms.ToTensor()
        ])

def load_img_tensor(path, args, device):
    pil = Image.open(path).convert('RGB')
    x = make_transform(args)(pil).unsqueeze(0).to(device)  # [1,C,H,W]
    return x

def load_gt_mask(path, out_hw):
    gt = Image.open(path)
    if gt.mode != 'L':
        gt = gt.convert('L')
    gt = np.array(gt)
    H, W = out_hw
    gt = cv2.resize(gt, (W, H), interpolation=cv2.INTER_NEAREST)
    gt_bin = (gt > 0).astype(np.uint8)  # 前景>0视为1
    return gt_bin

def dice_coef(pred_bin_u8, gt_bin_u8):
    pred = pred_bin_u8.astype(bool)
    gt = gt_bin_u8.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * inter / (denom + 1e-8))

def percentile(vals, q):
    return float(np.percentile(np.asarray(vals, dtype=np.float64), q))

# —— 单次运行：返回（纯推理时间, 预测二值掩码）——
def run_once(diffusion, x, num_ens, device, autocast_ctx):
    # 计时范围：num_ens 次 sample + GPU 上求均值；不含后处理和 CPU 拷贝
    _, _, H, W = x.shape
    preds = torch.empty((num_ens, 1, H, W), device=device)

    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.inference_mode(), autocast_ctx:
        for i in range(num_ens):
            y = diffusion.sample(x)    # (1,1,H,W)
            preds[i] = y[0]
        mean_map = preds.mean(dim=0).squeeze(0)  # (H,W) on device

    if device.type == 'cuda':
        torch.cuda.synchronize()
    infer_time_s = time.perf_counter() - t0

    # —— 后处理（不计时）：转 CPU、归一化、OTSU 得二值掩码 —— 
    mm = mean_map.detach().float().cpu().numpy()
    min_v, max_v = float(mm.min()), float(mm.max())
    norm = (mm - min_v) / (max_v - min_v + 1e-8)
    u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    _, otsu = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pred_bin = (otsu > 0).astype(np.uint8)

    return infer_time_s, pred_bin

# ----------------------------
# Main
# ----------------------------
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, args.csv_name)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = (device.type == 'cuda')

    # autocast 设定
    if args.mixed_precision == 'fp16' and device.type == 'cuda':
        autocast_ctx = torch.autocast('cuda', dtype=torch.float16)
    elif args.mixed_precision == 'bf16' and device.type == 'cuda':
        autocast_ctx = torch.autocast('cuda', dtype=torch.bfloat16)
    else:
        autocast_ctx = nullcontext()

    sampling_steps_list = [int(s.strip()) for s in args.sampling_steps_list.split(',') if s.strip()]
    dice_thrs = [float(s.strip()) for s in args.dice_thresholds.split(',') if s.strip()]

    # 模型 & 输入
    model = build_model(args, device)
    x = load_img_tensor(args.single_img_path, args, device)
    _, _, H, W = x.shape
    gt = load_gt_mask(args.gt_mask_path, (H, W))

    # 写 CSV 头
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'num_ens', 'sampling_timesteps', 'repeats', 'warmup',
            'infer_mean_s', 'infer_p50_s', 'infer_p90_s', 'infer_p95_s', 'infer_min_s', 'infer_max_s',
            'dice_single',
            'pass_time_2s',
            'pass_dice_0_90', 'pass_dice_0_95',
            'pass_both_0_90', 'pass_both_0_95'
        ])

    for steps in sampling_steps_list:
        diffusion = build_diffusion(model, args, steps, device)

        for ens in range(args.min_ens, args.max_ens + 1):
            # 预热
            for _ in range(args.warmup):
                _ = run_once(diffusion, x, ens, device, autocast_ctx)

            times = []
            dice_single = None

            for run_idx in tqdm(range(args.repeats), desc=f"steps={steps}, ens={ens}"):
                t, pred_bin = run_once(diffusion, x, ens, device, autocast_ctx)
                times.append(t)

                # 只在第一次正式统计时计算一次 Dice
                if run_idx == 0 and dice_single is None:
                    dice_single = dice_coef(pred_bin, gt)

            p50 = percentile(times, 50)
            p90 = percentile(times, 90)
            p95 = percentile(times, 95)
            mean_t = float(np.mean(times))

            pass_time_2s = (p95 <= 2.0)
            pass_dice_0_90 = (dice_single >= 0.90)
            pass_dice_0_95 = (dice_single >= 0.95)
            pass_both_0_90 = pass_time_2s and pass_dice_0_90
            pass_both_0_95 = pass_time_2s and pass_dice_0_95

            # 记录
            with open(csv_path, 'a', newline='') as f:
                csv.writer(f).writerow([
                    ens, steps, args.repeats, args.warmup,
                    mean_t, p50, p90, p95, min(times), max(times),
                    dice_single,
                    int(pass_time_2s),
                    int(pass_dice_0_90), int(pass_dice_0_95),
                    int(pass_both_0_90), int(pass_both_0_95)
                ])

            print(f"[RESULT] ens={ens:2d}, steps={steps:3d} -> "
                  f"p95={p95:.3f}s, dice={dice_single:.3f} | "
                  f"pass_time_2s={pass_time_2s}, pass0.90={pass_dice_0_90}, pass0.95={pass_dice_0_95}")

    print(f"\nDone. Aggregated results saved to: {csv_path}")

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
