# multi.py —— 单图推理：保存 3 张 (b) + 1 张 (c) 的 jet 热图
# 另外保存：原始输入图、resize 后的输入图；若提供 --gt_path，同时保存原始 GT 与 resize 后 GT
import os
import argparse
import numpy as np
import torch
import torchvision.transforms as transforms
from accelerate import Accelerator
from skimage.io import imsave
from PIL import Image
from med_seg_diff_pytorch import Unet, MedSegDiff

# ======================
# CLI
# ======================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-od', '--output_dir', type=str, default="/root/autodl-tmp/output")
    parser.add_argument('-mp', '--mixed_precision', type=str, default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument('--single_img_path', type=str,
                        default='/root/autodl-tmp/datasets/Test/ISBI2016_ISIC_Part3B_Test_Data/ISIC_0000213.jpg',
                        help='输入原图路径')
    parser.add_argument('--gt_path', type=str, default='/root/autodl-tmp/datasets/Test/ISBI2016_ISIC_Part3B_Test_Data/ISIC_0000213_Segmentation.png',
                        help='可选：对应的 GT 掩膜路径（PNG/JPG 等）。若提供，将保存原始与 resize 后的 GT。')

    parser.add_argument('-sc', '--self_condition', action='store_true')
    parser.add_argument('-ic', '--mask_channels', type=int, default=1)
    parser.add_argument('-c', '--input_img_channels', type=int, default=3)
    parser.add_argument('-is', '--image_size', type=int, default=128)
    parser.add_argument('-d', '--dim', type=int, default=64)
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument('-ds', '--dataset', default='ISIC')

    parser.add_argument('--num_ens', type=int, default=20, help='总采样次数 (>=3)')
    parser.add_argument('--num_b_samples', type=int, default=3, help='导出的 (b) 图数量')
    parser.add_argument('--load_model_from',
                        default='/root/autodl-tmp/output/checkpoints/state_dict_epoch_370_loss_0.19563992251642048.pt',
                        help='已训练权重路径(.pt)')

    # 可选：颜色拉伸
    parser.add_argument('--b_stretch', action='store_true', default=True,
                        help='(b) 图做 0-1 拉伸，增强色带（默认 True）')
    parser.add_argument('--c_stretch', action='store_true', default=False,
                        help='(c) 图做 0-1 拉伸（默认 False，保持绝对概率）')
    return parser.parse_args()

# ======================
# 概率图 -> jet 颜色图 (RGB, uint8)
# ======================
def prob_to_jet_img(prob_2d: np.ndarray, stretch: bool = False) -> np.ndarray:
    import matplotlib.cm as cm
    x = np.asarray(prob_2d, dtype=np.float32)
    if stretch:
        vmin, vmax = float(x.min()), float(x.max())
        if vmax > vmin:
            x = (x - vmin) / (vmax - vmin)
        else:
            x = np.zeros_like(x)
    else:
        x = np.clip(x, 0.0, 1.0)
    rgba = cm.get_cmap('jet')(x)          # (H,W,4) in [0,1]
    rgb  = (rgba[..., :3] * 255).astype(np.uint8)
    return rgb

# ======================
# 将模型原始输出映射为概率 [0,1]
# ======================
def to_prob(t: torch.Tensor) -> torch.Tensor:
    tmin = float(t.min()); tmax = float(t.max())
    print(f"raw pred range: min={tmin:.4f}, max={tmax:.4f}")
    # 1) 已是概率
    if (tmin >= -0.05) and (tmax <= 1.05):
        p = t
    # 2) 可能是 tanh [-1,1]
    elif (tmin >= -1.2) and (tmax <= 1.2):
        p = (t + 1.0) / 2.0
    # 3) 视为 logit
    else:
        p = torch.sigmoid(t)
    return p.clamp(0.0, 1.0)

# ======================
# 单图推理：返回所有样本 [T,H,W] 和平均图 [H,W]
# ======================
@torch.no_grad()
def infer_single_image(diffusion: MedSegDiff, args, image_path: str, device):
    image_pil = Image.open(image_path).convert('RGB')
    transform_infer = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor()
    ])
    x = transform_infer(image_pil).unsqueeze(0).to(device)  # [1,3,H,W]
    T = max(args.num_ens, args.num_b_samples)

    diffusion.eval()
    all_probs = []
    for _ in range(T):
        pred = diffusion.sample(x)  # 期望 [1, Cmask, H, W] 或相近维度
        if pred.dim() == 4:        # [B,C,H,W]
            pred = pred[0, 0]
        elif pred.dim() == 3:      # [C,H,W]
            pred = pred[0]
        elif pred.dim() == 2:      # [H,W]
            pass
        else:
            raise RuntimeError(f"Unexpected pred shape: {pred.shape}")
        prob = to_prob(pred)       # 转为概率
        all_probs.append(prob)

    all_probs = torch.stack(all_probs, dim=0)         # [T,H,W]
    mean_prob = all_probs.mean(dim=0)                 # [H,W]
    print(f"prob range after mapping: min={float(all_probs.min()):.4f}, max={float(all_probs.max()):.4f}")
    print(f"mean prob range: min={float(mean_prob.min()):.4f}, max={float(mean_prob.max()):.4f}")

    return all_probs.cpu().numpy(), mean_prob.cpu().numpy()

# ======================
# 主流程
# ======================
def run_inference(image_path: str):
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    out_dir = os.path.join(args.output_dir, 'inference')
    os.makedirs(out_dir, exist_ok=True)

    base = os.path.splitext(os.path.basename(image_path))[0]

    # -------- 保存原图 & resize 后原图 --------
    img_pil = Image.open(image_path).convert('RGB')
    img_np = np.array(img_pil)  # 原始尺寸
    imsave(os.path.join(out_dir, f"{base}_img_orig.png"), img_np)

    img_resized = img_pil.resize((args.image_size, args.image_size), Image.BILINEAR)
    img_resized_np = np.array(img_resized)
    imsave(os.path.join(out_dir, f"{base}_img_resized.png"), img_resized_np)

    # -------- 若提供 GT，保存原始 & resize 后 GT --------
    if args.gt_path is not None:
        if os.path.exists(args.gt_path):
            gt_pil = Image.open(args.gt_path).convert('L')  # 灰度
            gt_np = np.array(gt_pil)
            imsave(os.path.join(out_dir, f"{base}_gt_orig.png"), gt_np)

            # 最近邻缩放，避免标签插值
            gt_resized = gt_pil.resize((args.image_size, args.image_size), Image.NEAREST)
            gt_resized_np = np.array(gt_resized)
            imsave(os.path.join(out_dir, f"{base}_gt_resized.png"), gt_resized_np)
            print("Saved GT: orig & resized.")
        else:
            print(f"WARNING: gt_path 不存在：{args.gt_path}")

    # -------- 模型与推理 --------
    accelerator = Accelerator(mixed_precision=args.mixed_precision)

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
        sampling_timesteps=10,
    ).to(accelerator.device)

    if args.load_model_from and os.path.exists(args.load_model_from):
        ckpt = torch.load(args.load_model_from, map_location=accelerator.device)
        diffusion.model.load_state_dict(ckpt['model_state_dict'])
    else:
        print("WARNING: 未加载权重，使用随机参数推理。")

    # 推理
    all_probs, mean_prob = infer_single_image(diffusion, args, image_path, device=accelerator.device)

    # -------- 保存 (b) 三张 --------
    num_b = min(args.num_b_samples, all_probs.shape[0])
    idxs = list(range(num_b))  # 如需随机可改：random.sample(range(all_probs.shape[0]), k=num_b)
    for i, idx in enumerate(idxs, start=1):
        heat = prob_to_jet_img(all_probs[idx], stretch=args.b_stretch)
        imsave(os.path.join(out_dir, f"{base}_b{i}.png"), heat)

    # -------- 保存 (c) 平均图 --------
    heat_c = prob_to_jet_img(mean_prob, stretch=args.c_stretch)
    imsave(os.path.join(out_dir, f"{base}_c.png"), heat_c)

    print(f"All saved to: {out_dir}")
    return out_dir

# ======================
# 入口
# ======================
if __name__ == "__main__":
    args = parse_args()
    if not args.single_img_path or not os.path.exists(args.single_img_path):
        raise FileNotFoundError("请通过 --single_img_path 提供要推理的图片路径。")
    run_inference(args.single_img_path)
