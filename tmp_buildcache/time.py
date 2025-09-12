# grid_benchmark.py
import os, argparse, time, csv
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
import cv2
from tqdm import tqdm
from contextlib import nullcontext
from statistics import mean

from med_seg_diff_pytorch import Unet, MedSegDiff

def parse_args():
    p = argparse.ArgumentParser("Benchmark runtime & Dice on (num_ens x sampling_timesteps) for a single image")
    # 模型/数据
    p.add_argument('--single_img_path', required=True, type=str)
    p.add_argument('--gt_mask_path', type=str, help='可选：GT 掩码路径（若提供则计算 Dice）')
    p.add_argument('--load_model_from', required=True, type=str)
    p.add_argument('-od','--output_dir', type=str, default="/root/autodl-tmp/output")
    p.add_argument('-mp','--mixed_precision', type=str, default="fp16", choices=["no","fp16","bf16"])
    p.add_argument('-is','--image_size', type=int, default=128)
    p.add_argument('-d','--dim', type=int, default=64)
    p.add_argument('-ic','--mask_channels', type=int, default=1)
    p.add_argument('-c','--input_img_channels', type=int, default=3)
    p.add_argument('-sc','--self_condition', action='store_true')
    p.add_argument('--timesteps', type=int, default=1000)
    p.add_argument('--dataset', default='ISIC', choices=['ISIC','generic'])

    # 网格/统计
    p.add_argument('--min_ens', type=int, default=1)
    p.add_argument('--max_ens', type=int, default=10)
    p.add_argument('--sampling_steps_list', type=str, default="1,2,3,4,5,6,7,8,9,10,11,13,15,17,19,22,25,29,33,38,44,50")
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--p95_threshold', type=float, default=2.0)
    p.add_argument('--dice_ok_thresholds', type=str, default="0.95,0.90",
                   help="逗号分隔阈值；用于报告满足 Dice≥阈值 的组合")
    p.add_argument('--csv_name', type=str, default='grid_benchmark_results.csv')
    return p.parse_args()

def build_model(args, device):
    model = Unet(
        dim=args.dim,
        image_size=args.image_size,
        dim_mults=(1,2,4,8),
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
    return MedSegDiff(model, timesteps=args.timesteps, sampling_timesteps=sampling_steps).to(device)

def make_transform(args):
    if args.dataset == 'ISIC':
        return transforms.Compose([transforms.Resize((args.image_size,args.image_size)), transforms.ToTensor()])
    else:
        return transforms.Compose([transforms.ToPILImage(), transforms.Resize(args.image_size), transforms.ToTensor()])

def load_img_tensor(path, args, device):
    pil = Image.open(path).convert('RGB')
    x = make_transform(args)(pil).unsqueeze(0).to(device)
    return x

def load_gt_mask(path, out_hw):
    if path is None:
        return None
    gt = Image.open(path)
    if gt.mode != 'L':
        gt = gt.convert('L')
    gt = np.array(gt)
    # resize 到网络输出大小（最近邻，不模糊边界）
    H,W = out_hw
    gt = cv2.resize(gt, (W,H), interpolation=cv2.INTER_NEAREST)
    gt_bin = (gt > 0).astype(np.uint8)  # 统一二值化规则
    return gt_bin

def dice_coef(pred_bin_u8, gt_bin_u8):
    # 输入应为 0/1 的二维数组
    pred = pred_bin_u8.astype(bool)
    gt = gt_bin_u8.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0  # GT 与预测均为空时记 1.0
    return float(2.0 * inter / (denom + 1e-8))

def run_one(diffusion, x, num_ens, device, autocast_ctx):
    # 返回：elapsed_s, pred_bin_mask(np.uint8 0/1)
    _, _, H, W = x.shape
    preds = torch.zeros((num_ens,1,H,W), device=device)

    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.inference_mode(), autocast_ctx:
        for i in range(num_ens):
            y = diffusion.sample(x)   # (1,1,H,W)
            preds[i] = y[0]

        # 取均值 -> 归一化 -> OTSU 二值化
        mean_map = preds.mean(dim=0).squeeze(0)
        min_v, max_v = mean_map.min(), mean_map.max()
        norm = (mean_map - min_v) / (max_v - min_v + 1e-8)
        u8 = (norm.clamp(0,1) * 255).byte().detach().cpu().numpy()
        _, otsu = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        pred_bin = (otsu > 0).astype(np.uint8)  # 0/1

    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return elapsed, pred_bin

def percentile(vals, q): return float(np.percentile(np.asarray(vals, dtype=np.float64), q))

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, args.csv_name)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = (device.type == 'cuda')

    # autocast
    if args.mixed_precision == 'fp16' and device.type == 'cuda':
        autocast_ctx = torch.autocast('cuda', dtype=torch.float16)
    elif args.mixed_precision == 'bf16' and device.type == 'cuda':
        autocast_ctx = torch.autocast('cuda', dtype=torch.bfloat16)
    else:
        autocast_ctx = nullcontext()

    sampling_steps_list = [int(s.strip()) for s in args.sampling_steps_list.split(',') if s.strip()]
    dice_ok_thresholds = [float(s.strip()) for s in args.dice_ok_thresholds.split(',') if s.strip()]

    # 模型与输入
    model = build_model(args, device)
    x = load_img_tensor(args.single_img_path, args, device)
    _, _, H, W = x.shape
    gt = load_gt_mask(args.gt_mask_path, (H,W)) if args.gt_mask_path else None
    has_gt = gt is not None

    # CSV 表头
    with open(csv_path, 'w', newline='') as f:
        csv.writer(f).writerow([
            'num_ens','sampling_timesteps','repeats','warmup',
            'mean_time_s','p50_time_s','p90_time_s','p95_time_s','min_time_s','max_time_s',
            'mean_dice','p50_dice','p90_dice','p95_dice'
        ])

    offenders_time = []           # p95_time > 阈值
    achievers_by_thr = {thr: [] for thr in dice_ok_thresholds}  # 满足 Dice≥thr

    for steps in sampling_steps_list:
        diffusion = build_diffusion(model, args, steps, device)

        for ens in range(args.min_ens, args.max_ens+1):
            # 预热
            for _ in range(args.warmup):
                _ = run_one(diffusion, x, ens, device, autocast_ctx)

            times, dices = [], []

            for _ in tqdm(range(args.repeats), desc=f"steps={steps}, ens={ens}"):
                t, pred_bin = run_one(diffusion, x, ens, device, autocast_ctx)
                times.append(t)
                if has_gt:
                    dices.append(dice_coef(pred_bin, gt))

            # 时间统计
            p50_t = percentile(times, 50); p90_t = percentile(times, 90); p95_t = percentile(times, 95)
            mean_t = mean(times)
            # Dice 统计（若无 GT 则 NaN）
            if has_gt and len(dices)>0:
                mean_d = float(np.mean(dices))
                p50_d = percentile(dices, 50); p90_d = percentile(dices, 90); p95_d = percentile(dices, 95)
            else:
                mean_d = p50_d = p90_d = p95_d = float('nan')

            # 记录 CSV
            with open(csv_path, 'a', newline='') as f:
                csv.writer(f).writerow([
                    ens, steps, args.repeats, args.warmup,
                    mean_t, p50_t, p90_t, p95_t, min(times), max(times),
                    mean_d, p50_d, p90_d, p95_d
                ])

            print(f"[RESULT] ens={ens:2d}, steps={steps:3d} -> time_p95={p95_t:.3f}s"
                  + ("" if not has_gt else f", dice_p50={p50_d:.3f}, dice_p95={p95_d:.3f}"))

            if p95_t > args.p95_threshold:
                offenders_time.append((ens, steps, p95_t))

            if has_gt:
                for thr in dice_ok_thresholds:
                    # 这里用 p50（中位数）作为稳健标准；你也可以换成 mean 或 p95
                    if p50_d >= thr:
                        achievers_by_thr[thr].append((ens, steps, p50_d, p95_t))

            if device.type == 'cuda':
                torch.cuda.empty_cache()

    # 汇总
    if offenders_time:
        offenders_time.sort(key=lambda x: x[2], reverse=True)
        print("\n=== p95 用时超过阈值的组合（按 time_p95 降序） ===")
        for ens, steps, p95_t in offenders_time:
            print(f"ens={ens:2d}, steps={steps:3d} -> time_p95={p95_t:.3f}s > {args.p95_threshold}s")
    else:
        print("\n所有组合的 time_p95 均 ≤ 阈值。")

    if has_gt:
        for thr, lst in achievers_by_thr.items():
            if lst:
                lst.sort(key=lambda x: (-x[2], x[3]))  # 先看 dice_p50 高低，再看 time_p95
                print(f"\n=== 满足 Dice ≥ {thr} 的组合（按 dice_p50 降序） ===")
                for ens, steps, d50, t95 in lst:
                    print(f"ens={ens:2d}, steps={steps:3d} -> dice_p50={d50:.3f}, time_p95={t95:.3f}s")
            else:
                print(f"\n未找到满足 Dice ≥ {thr} 的组合。")

    print(f"\n明细已保存到: {csv_path}")

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
