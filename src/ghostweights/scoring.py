"""10-view deterministic logit margin and cross-entropy loss extraction (v1)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def generate_10_views(x: torch.Tensor) -> torch.Tensor:
    """Create 10 deterministic views (2 flips x 5 positions) from a (B, C, 32, 32) batch.

    Positions: center (0, 0) and four 2-pixel shifts (+/-2 in H, +/-2 in W),
    evaluated on both the original and horizontally flipped tensor.
    Returns shape ``(10, B, C, 32, 32)``.
    """
    _, _, h, w = x.shape
    padded = F.pad(x, (2, 2, 2, 2), mode="constant", value=0.0)
    crops = (
        padded[:, :, 2 : 2 + h, 2 : 2 + w],  # center
        padded[:, :, 0:h, 2 : 2 + w],        # up 2px
        padded[:, :, 4 : 4 + h, 2 : 2 + w],  # down 2px
        padded[:, :, 2 : 2 + h, 0:w],        # left 2px
        padded[:, :, 2 : 2 + h, 4 : 4 + w],  # right 2px
    )
    views = []
    for c in crops:
        views.append(c)
        views.append(torch.flip(c, dims=[-1]))
    return torch.stack(views, dim=0)


def compute_logit_margin(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute ``z_y - logsumexp(z_{c != y})`` in float32 for numerical stability."""
    logits_f = logits.float()
    z_y = logits_f.gather(1, targets.unsqueeze(1)).squeeze(1)

    masked = logits_f.clone()
    masked.scatter_(1, targets.unsqueeze(1), float("-inf"))
    logsumexp_other = torch.logsumexp(masked, dim=1)
    return z_y - logsumexp_other


@torch.no_grad()
def evaluate_10view_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Compute 10-view mean logit margin, mean CE loss, and accuracy over a DataLoader."""
    model.eval()
    margins_all = []
    losses_all = []
    preds_all = []
    labels_all = []
    indices_all = []

    use_amp = device.type == "cuda"
    for x, y, raw_idx in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        b = x.size(0)

        views = generate_10_views(x)  # (10, B, C, H, W)
        flat_views = views.view(10 * b, *x.shape[1:])
        flat_y = y.unsqueeze(0).expand(10, b).reshape(10 * b)

        with torch.amp.autocast("cuda", enabled=use_amp):
            flat_logits = model(flat_views)

        flat_logits_f = flat_logits.float()
        flat_margins = compute_logit_margin(flat_logits_f, flat_y).view(10, b)
        flat_losses = F.cross_entropy(flat_logits_f, flat_y, reduction="none").view(10, b)
        mean_logits = flat_logits_f.view(10, b, -1).mean(dim=0)

        margins_all.append(flat_margins.mean(dim=0).cpu().numpy())
        losses_all.append(flat_losses.mean(dim=0).cpu().numpy())
        preds_all.append(mean_logits.argmax(dim=1).cpu().numpy())
        labels_all.append(y.cpu().numpy())
        indices_all.append(raw_idx.numpy())

    margins = np.concatenate(margins_all).astype(np.float16)
    losses = np.concatenate(losses_all).astype(np.float16)
    preds = np.concatenate(preds_all).astype(np.int64)
    labels = np.concatenate(labels_all).astype(np.int64)
    indices = np.concatenate(indices_all).astype(np.int64)

    return {
        "margins": margins,
        "losses": losses,
        "preds": preds,
        "labels": labels,
        "indices": indices,
        "accuracy": np.array([float((preds == labels).mean())], dtype=np.float32),
    }


def extract_and_save_bundle(
    model: nn.Module,
    loaders: Dict[str, DataLoader],
    device: torch.device,
    out_path: str | Path,
) -> Dict[str, float]:
    """Evaluate all named evaluation splits and persist a compact FP16 ``.npz`` bundle."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, np.ndarray] = {}
    acc_summary: Dict[str, float] = {}

    for split_name, loader in loaders.items():
        res = evaluate_10view_loader(model, loader, device)
        payload[f"{split_name}__margins"] = res["margins"]
        payload[f"{split_name}__losses"] = res["losses"]
        payload[f"{split_name}__preds"] = res["preds"]
        payload[f"{split_name}__indices"] = res["indices"]
        acc_summary[f"{split_name}_acc"] = float(res["accuracy"][0])

    np.savez_compressed(out_path, **payload)
    return acc_summary
