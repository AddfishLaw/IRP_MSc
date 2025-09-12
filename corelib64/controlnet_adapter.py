"""
ControlNet 控制引导适配层。

该适配器提供基于涂鸦（scribble）的控制引导接口，并为内部 Unet / MedSegDiff 主干提供一致的条件张量构建工具；
同时保留对通用 ControlNet 推理管线的桥接能力（可选依赖 diffusers）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any

from med_seg_diff_pytorch import Unet, MedSegDiff  # 用于类型与主干对齐


@dataclass
class ControlNetConfig:
    device: str = "cuda"
    dtype: str = "fp16"  # 可选："fp16" | "bf16" | "fp32"
    image_size: int = 512
    inject_scales: Tuple[float, ...] = (0.75, 0.5, 0.35, 0.2)  # 对应各分辨率注入强度（与 Unet 下采样层数一致）


class ControlNetScribbleAdapter:
    """
    ControlNet 涂鸦引导的适配器骨架。

    典型使用：
        adapter = ControlNetScribbleAdapter(ControlNetConfig(...))
        adapter.load()
        # ControlNet 生成：
        out_img, hint = adapter.run(image_path, scribble_mask)
        # 主干条件张量：
        cond = adapter.as_feature_condition(image_path, scribble_mask, image_size=128, device="cpu")
    """

    def __init__(self, config: ControlNetConfig, use_diffusers: bool = False) -> None:
        self.config = config
        self.use_diffusers = use_diffusers  # 兼容旧接口，现默认不使用外部管线
        self._pipe = None
        self._hooks: List[Any] = []
        self._proj: Dict[int, Any] = {}  # 分辨率级别 -> 1x1 投影层
        self._cached_hint_pyr: Optional[List[Any]] = None

    # --------------------------
    # 基础工具
    # --------------------------
    def _lazy_import(self):
        return None

    # --------------------------
    # 模型加载
    # --------------------------
    def load(self):
        """
        预留接口（当前不依赖外部管线）。
        """
        return

    def _get_torch_dtype(self):
        try:
            import torch
            if self.config.dtype == "fp16":
                return torch.float16
            if self.config.dtype == "bf16":
                return torch.bfloat16
            return torch.float32
        except Exception:
            return None

    # --------------------------
    # 预处理/提示构建
    # --------------------------
    def preprocess(self, image, scribble_mask) -> Tuple[object, object]:
        """
        将输入图像与涂鸦掩膜预处理为 hint。
        """
        from PIL import Image
        import numpy as np

        def to_pil(img_like):
            if isinstance(img_like, Image.Image):
                return img_like
            if isinstance(img_like, str):
                return Image.open(img_like).convert("RGB")
            arr = np.array(img_like)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            return Image.fromarray(arr.astype("uint8"))

        base = to_pil(image).resize((self.config.image_size, self.config.image_size))
        if scribble_mask is None:
            hint = Image.new("RGB", base.size, (0, 0, 0))
        else:
            # 将正负涂鸦合成为单通道线条，并着色为白色线条（常见的 scribble hint 约定）
            arr = np.array(scribble_mask)
            if arr.ndim == 3:
                arr = arr[..., 0]
            arr = (arr > 0).astype("uint8") * 255
            hint = Image.fromarray(arr).convert("RGB")

        return base, hint

    # --------------------------
    # 与主干的条件特征桥接
    # --------------------------
    def as_feature_condition(self, image_path: str, scribble_mask=None, image_size: int = 128, device: str = "cpu"):
        """
        构造与 MedSegDiff/Unet 一致的条件张量（形状 [1, C, H, W]，C 通常为 3）。
        该张量可直接作为 `cond_img` 输入到主干（例如 MedSegDiff.sample / forward）。
        """
        import torch
        import torchvision.transforms as T
        from PIL import Image
        import numpy as np

        img = Image.open(image_path).convert("RGB")
        tfm = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
        ])
        img_tensor = tfm(img)  # [3, H, W]

        # 将涂鸦信息以提示通道的方式融合为轻量扰动，不改变通道数
        if scribble_mask is not None:
            if isinstance(scribble_mask, np.ndarray):
                arr = scribble_mask
            else:
                arr = np.array(scribble_mask)
            if arr.ndim == 2:
                arr = arr[..., None]
            arr = (arr[..., 0] > 0).astype("float32")
            arr = torch.from_numpy(arr)
            arr = arr.unsqueeze(0)  # [1, H, W]
            arr = torch.nn.functional.interpolate(arr.unsqueeze(0), size=(image_size, image_size), mode="nearest").squeeze(0)
            # 以极小权重叠加到 RGB 空间，表现为极轻的引导痕迹
            img_tensor = torch.clamp(img_tensor + 0.01 * arr.repeat(3, 1, 1), 0.0, 1.0)

        cond = img_tensor.unsqueeze(0).to(device)
        return cond

    # --------------------------
    # ControlNet-style 注入（Unet 编码阶段特征注入）
    # --------------------------
    def _build_hint_pyramid(self, hint: "torch.Tensor", num_levels: int) -> List["torch.Tensor"]:
        import torch
        pyr = []
        h = hint
        for i in range(num_levels):
            pyr.append(h)
            if i < num_levels - 1:
                h = torch.nn.functional.avg_pool2d(h, kernel_size=2, stride=2)
        return pyr

    def _project_to_channels(self, level: int, tgt_channels: int, device: str):
        import torch
        if level not in self._proj:
            self._proj[level] = torch.nn.Conv2d(1, tgt_channels, kernel_size=1, bias=False).to(device)
        return self._proj[level]

    def install_hooks(self, unet: Unet, scribble_mask: "np.ndarray|torch.Tensor|PIL.Image.Image", image_size: int = 128, device: str = "cpu"):
        """
        在 Unet 的编码路径（downs）按层注入由涂鸦提示编码出的特征（ControlNet-style）。
        - 基于分辨率金字塔将单通道 hint 投影到各层通道维并按 inject_scales 融合。
        """
        import torch
        from PIL import Image
        import numpy as np

        # 构造单通道 hint 张量 [1,1,H,W]
        if isinstance(scribble_mask, Image.Image):
            arr = np.array(scribble_mask)
        elif isinstance(scribble_mask, np.ndarray):
            arr = scribble_mask
        else:
            try:
                arr = scribble_mask.detach().cpu().numpy()
            except Exception:
                raise ValueError("无法解析 scribble_mask")

        if arr.ndim == 3:
            arr = arr[..., 0]
        arr = (arr > 0).astype("float32")
        hint = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
        hint = torch.nn.functional.interpolate(hint, size=(image_size, image_size), mode="nearest")

        num_levels = len(unet.downs)
        self._cached_hint_pyr = self._build_hint_pyramid(hint, num_levels)

        # 为每个 down 层的第一个块（block1）注册 hook
        for level, group in enumerate(unet.downs):
            block1 = group[0]
            scale = self.config.inject_scales[level] if level < len(self.config.inject_scales) else self.config.inject_scales[-1]

            def make_hook(lvl: int, scl: float):
                def _hook(module, inputs, output):
                    h = self._cached_hint_pyr[lvl]
                    proj = self._project_to_channels(lvl, output.shape[1], device=output.device)
                    h_proj = proj(h.to(output.device))
                    # 尺寸对齐（安全检查）
                    if h_proj.shape[-2:] != output.shape[-2:]:
                        h_proj = torch.nn.functional.interpolate(h_proj, size=output.shape[-2:], mode="nearest")
                    return output + scl * h_proj
                return _hook

            handle = block1.register_forward_hook(make_hook(level, scale))
            self._hooks.append(handle)

    def uninstall_hooks(self):
        for h in self._hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks = []
        self._cached_hint_pyr = None

    # --------------------------
    # 推理
    # --------------------------
    def run(self, image_path: str, scribble_mask=None, prompt: str = "medical segmentation mask"):
        """
        预留：若集成外部生成栈可用于生成演示，此处返回 (None, None)。
        """
        return None, None


__all__ = [
    "ControlNetConfig",
    "ControlNetScribbleAdapter",
]


