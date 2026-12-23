"""Canonical DAWNBench ResNet-9 and BatchNorm utilities for Ghost Weights (v1)."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def conv_bn_relu(in_channels: int, out_channels: int, pool: bool = False) -> nn.Sequential:
    """3x3 Conv -> BatchNorm -> ReLU, optionally followed by 2x2 MaxPool."""
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class ResNet9(nn.Module):
    """Canonical DAWNBench ResNet-9 ([64, 128, 256, 512], ~6.57M params for CIFAR-10).

    Exact parameter count with ``head_bias=False`` and 10 classes is 6,573,120.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        head_bias: bool = False,
    ) -> None:
        super().__init__()
        self.prep = conv_bn_relu(in_channels, 64, pool=False)

        self.layer1 = conv_bn_relu(64, 128, pool=True)
        self.res1 = nn.Sequential(
            conv_bn_relu(128, 128, pool=False),
            conv_bn_relu(128, 128, pool=False),
        )

        self.layer2 = conv_bn_relu(128, 256, pool=True)

        self.layer3 = conv_bn_relu(256, 512, pool=True)
        self.res2 = nn.Sequential(
            conv_bn_relu(512, 512, pool=False),
            conv_bn_relu(512, 512, pool=False),
        )

        self.classifier = nn.Sequential(
            nn.MaxPool2d(4),
            nn.Flatten(),
            nn.Linear(512, num_classes, bias=head_bias),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.prep(x)
        out = self.layer1(out)
        out = self.res1(out) + out
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.res2(out) + out
        return self.classifier(out)


def build_resnet9(num_classes: int = 10, head_bias: bool = False) -> ResNet9:
    """Factory returning a freshly initialized DAWNBench ResNet-9."""
    return ResNet9(in_channels=3, num_classes=num_classes, head_bias=head_bias)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count total (or trainable) scalar parameters in a module."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def set_bn_mode(model: nn.Module, mode: str) -> None:
    """Switch all BatchNorm2d layers to ``'eval'`` or ``'train'`` without altering other layers."""
    if mode not in {"eval", "train"}:
        raise ValueError(f"Expected mode 'eval' or 'train', got {mode!r}")
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.train(mode == "train")


def snapshot_bn_stats(model: nn.Module) -> Dict[str, Dict[str, torch.Tensor]]:
    """Capture detached CPU copies of every BatchNorm2d running_mean and running_var."""
    stats: Dict[str, Dict[str, torch.Tensor]] = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            stats[name] = {
                "running_mean": module.running_mean.detach().float().cpu().clone(),
                "running_var": module.running_var.detach().float().cpu().clone(),
            }
    return stats


def compute_bn_drift(
    before: Dict[str, Dict[str, torch.Tensor]],
    after: Dict[str, Dict[str, torch.Tensor]],
) -> Dict[str, float]:
    """Compute summary L2 drift metrics between two BatchNorm stat snapshots."""
    mean_l2_list = []
    var_l2_list = []
    for name, b in before.items():
        a = after[name]
        mean_l2_list.append(torch.norm(a["running_mean"] - b["running_mean"]).item())
        var_l2_list.append(torch.norm(a["running_var"] - b["running_var"]).item())
    return {
        "mean_running_mean_l2": float(sum(mean_l2_list) / max(len(mean_l2_list), 1)),
        "max_running_mean_l2": float(max(mean_l2_list, default=0.0)),
        "mean_running_var_l2": float(sum(var_l2_list) / max(len(var_l2_list), 1)),
        "max_running_var_l2": float(max(var_l2_list, default=0.0)),
    }


def save_checkpoint_fp16(
    model: nn.Module,
    path: str,
    meta: Dict | None = None,
) -> None:
    """Persist model state_dict cast to FP16 (keeping BN integer buffers intact)."""
    fp16_state = {}
    for k, v in model.state_dict().items():
        if torch.is_floating_point(v):
            fp16_state[k] = v.detach().cpu().half()
        else:
            fp16_state[k] = v.detach().cpu()
    payload = {"state_dict": fp16_state, "meta": meta or {}}
    torch.save(payload, path)


def load_checkpoint(
    model: nn.Module,
    path: str,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Dict:
    """Load an FP16/FP32 checkpoint back into ``model`` and return its metadata dict."""
    payload = torch.load(path, map_location="cpu")
    raw_state = payload["state_dict"] if "state_dict" in payload else payload
    cast_state = {}
    for k, v in raw_state.items():
        cast_state[k] = v.to(dtype) if torch.is_floating_point(v) else v
    model.load_state_dict(cast_state, strict=True)
    model.to(device)
    return payload.get("meta", {})
