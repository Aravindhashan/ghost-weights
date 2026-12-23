"""Deterministic, strictly disjoint, class-balanced CIFAR-10 splits for Ghost Weights (v1).

Key invariants enforced here:
- All splits are drawn disjointly from CIFAR-10's 50,000 training images.
- D_retain: 12,000 clean (1,200 / class).
- Pool (1,800): 1,400 ordinary (140 / class) + 400 mislabeled (40 / class).
  Deterministic uniform wrong labels (y' != y) are assigned to the 400 mislabeled
  records *before* splitting the pool 50/50 within each class and stratum into
  D_forget (700 ord + 200 mis) and Twins (700 ord + 200 mis).
- Unseen: 2,000 ordinary (200 / class) + 500 wrong-labeled (50 / class, same y' != y rule).
- Backdoor: 100 non-truck images (true label != 9), with a 3x3 red patch (255, 0, 0)
  at the bottom-right corner applied *after* RandomCrop and RandomHorizontalFlip.
- Complementary shadow pairs: N/2 pairs so every pool record appears in exactly half
  of the N shadows.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
NUM_CLASSES = 10
TRUCK_CLASS = 9


@dataclass
class SplitConfig:
    split_seed: int = 2026
    n_retain_per_class: int = 1200          # 12,000 total
    n_pool_ord_per_class: int = 140         # 1,400 -> 700 D_forget + 700 Twins
    n_pool_mis_per_class: int = 40          # 400   -> 200 D_forget + 200 Twins
    n_unseen_ord_per_class: int = 200       # 2,000 total
    n_unseen_mis_per_class: int = 50        # 500 total
    n_backdoor: int = 100                   # non-truck images (y != 9)


def _assign_wrong_labels(
    true_labels: Sequence[int],
    rng: np.random.Generator,
    num_classes: int = NUM_CLASSES,
) -> List[int]:
    """Deterministically sample a uniform random wrong label y' != y for each item."""
    wrong: List[int] = []
    for y in true_labels:
        # Sample uniformly from the (num_classes - 1) non-true classes
        offset = int(rng.integers(1, num_classes))
        wrong.append((int(y) + offset) % num_classes)
    return wrong


def build_splits_manifest(
    targets: Sequence[int],
    cfg: SplitConfig = SplitConfig(),
) -> Dict:
    """Create the complete, strictly disjoint, class-balanced split manifest.

    Args:
        targets: Length-50,000 sequence of CIFAR-10 training integer labels.
        cfg: Split counts and master seed.

    Returns:
        JSON-serializable manifest dictionary containing raw dataset indices,
        assigned labels (with y' != y where applicable), and stratum metadata.
    """
    targets_arr = np.asarray(targets, dtype=np.int64)
    rng = np.random.default_rng(cfg.split_seed)

    # Group indices by class and shuffle deterministically inside each class
    by_class: Dict[int, np.ndarray] = {}
    for c in range(NUM_CLASSES):
        idx = np.where(targets_arr == c)[0]
        by_class[c] = rng.permutation(idx)

    retain_idx: List[int] = []
    pool_ord_idx: List[int] = []
    pool_mis_idx: List[int] = []
    unseen_ord_idx: List[int] = []
    unseen_mis_idx: List[int] = []
    backdoor_candidates: List[int] = []

    for c in range(NUM_CLASSES):
        cursor = 0
        arr = by_class[c]

        r = arr[cursor : cursor + cfg.n_retain_per_class]
        cursor += cfg.n_retain_per_class
        retain_idx.extend(r.tolist())

        po = arr[cursor : cursor + cfg.n_pool_ord_per_class]
        cursor += cfg.n_pool_ord_per_class
        pool_ord_idx.extend(po.tolist())

        pm = arr[cursor : cursor + cfg.n_pool_mis_per_class]
        cursor += cfg.n_pool_mis_per_class
        pool_mis_idx.extend(pm.tolist())

        uo = arr[cursor : cursor + cfg.n_unseen_ord_per_class]
        cursor += cfg.n_unseen_ord_per_class
        unseen_ord_idx.extend(uo.tolist())

        um = arr[cursor : cursor + cfg.n_unseen_mis_per_class]
        cursor += cfg.n_unseen_mis_per_class
        unseen_mis_idx.extend(um.tolist())

        if c != TRUCK_CLASS:
            # Take a balanced share of leftovers for backdoor selection
            backdoor_candidates.extend(arr[cursor : cursor + 12].tolist())

    # Deterministic wrong labels y' != y on the FULL 1,800 pool BEFORE 50/50 split
    pool_mis_true = [int(targets_arr[i]) for i in pool_mis_idx]
    pool_mis_wrong = _assign_wrong_labels(pool_mis_true, rng)
    pool_mis_label_map = {int(idx): int(w) for idx, w in zip(pool_mis_idx, pool_mis_wrong)}

    # Split pool 50/50 WITHIN each class and stratum into D_forget and Twins
    forget_ord_idx: List[int] = []
    twins_ord_idx: List[int] = []
    forget_mis_idx: List[int] = []
    twins_mis_idx: List[int] = []

    half_ord = cfg.n_pool_ord_per_class // 2
    half_mis = cfg.n_pool_mis_per_class // 2

    for c in range(NUM_CLASSES):
        c_ord = [i for i in pool_ord_idx if int(targets_arr[i]) == c]
        rng.shuffle(c_ord)
        forget_ord_idx.extend(c_ord[:half_ord])
        twins_ord_idx.extend(c_ord[half_ord:])

        c_mis = [i for i in pool_mis_idx if int(targets_arr[i]) == c]
        rng.shuffle(c_mis)
        forget_mis_idx.extend(c_mis[:half_mis])
        twins_mis_idx.extend(c_mis[half_mis:])

    # Deterministic wrong labels y' != y for the 500 wrong-labeled Unseen images
    unseen_mis_true = [int(targets_arr[i]) for i in unseen_mis_idx]
    unseen_mis_wrong = _assign_wrong_labels(unseen_mis_true, rng)
    unseen_mis_label_map = {int(idx): int(w) for idx, w in zip(unseen_mis_idx, unseen_mis_wrong)}

    # Select exactly 100 non-truck images for the isolated Backdoor mechanism check
    # (11 per non-truck class + 1 extra deterministically chosen)
    rng.shuffle(backdoor_candidates)
    backdoor_by_class: Dict[int, List[int]] = {c: [] for c in range(NUM_CLASSES) if c != TRUCK_CLASS}
    for i in backdoor_candidates:
        backdoor_by_class[int(targets_arr[i])].append(int(i))

    backdoor_idx: List[int] = []
    extras: List[int] = []
    for c in sorted(backdoor_by_class.keys()):
        backdoor_idx.extend(backdoor_by_class[c][:11])
        extras.extend(backdoor_by_class[c][11:])
    needed = cfg.n_backdoor - len(backdoor_idx)
    if needed > 0:
        backdoor_idx.extend(extras[:needed])
    backdoor_idx = backdoor_idx[: cfg.n_backdoor]

    # Verify strict disjointness across all splits
    sets = {
        "d_retain": set(retain_idx),
        "d_forget_ord": set(forget_ord_idx),
        "d_forget_mis": set(forget_mis_idx),
        "twins_ord": set(twins_ord_idx),
        "twins_mis": set(twins_mis_idx),
        "unseen_ord": set(unseen_ord_idx),
        "unseen_mis": set(unseen_mis_idx),
        "backdoor": set(backdoor_idx),
    }
    names = list(sets.keys())
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            overlap = sets[names[a]].intersection(sets[names[b]])
            assert len(overlap) == 0, f"Split overlap between {names[a]} and {names[b]}: {len(overlap)}"

    # Verify label corruption invariant y' != y
    for idx, wrong_y in pool_mis_label_map.items():
        assert wrong_y != int(targets_arr[idx])
    for idx, wrong_y in unseen_mis_label_map.items():
        assert wrong_y != int(targets_arr[idx])
    for idx in backdoor_idx:
        assert int(targets_arr[idx]) != TRUCK_CLASS

    # Build explicit label map (str keys for JSON stability)
    assigned_labels: Dict[str, int] = {}
    for i in retain_idx + forget_ord_idx + twins_ord_idx + unseen_ord_idx + backdoor_idx:
        assigned_labels[str(i)] = int(targets_arr[i])
    for i, w in pool_mis_label_map.items():
        assigned_labels[str(i)] = int(w)
    for i, w in unseen_mis_label_map.items():
        assigned_labels[str(i)] = int(w)

    manifest = {
        "spec_version": "1.0",
        "config": asdict(cfg),
        "counts": {k: len(v) for k, v in sets.items()},
        "splits": {
            "d_retain": sorted(retain_idx),
            "d_forget_ord": sorted(forget_ord_idx),
            "d_forget_mis": sorted(forget_mis_idx),
            "twins_ord": sorted(twins_ord_idx),
            "twins_mis": sorted(twins_mis_idx),
            "unseen_ord": sorted(unseen_ord_idx),
            "unseen_mis": sorted(unseen_mis_idx),
            "backdoor": sorted(backdoor_idx),
        },
        "assigned_labels": assigned_labels,
        "backdoor_target_class": TRUCK_CLASS,
        "wrong_label_maps": {
            "pool_mis": {str(k): int(v) for k, v in sorted(pool_mis_label_map.items())},
            "unseen_mis": {str(k): int(v) for k, v in sorted(unseen_mis_label_map.items())},
        },
    }
    return manifest


def build_shadow_pairs(
    pool_indices: Sequence[int],
    n_shadows: int,
    seed: int,
) -> Dict:
    """Create N/2 complementary shadow pairs over ``pool_indices``.

    Every pool record is included in exact one shadow of every pair, so it appears
    in exactly N/2 shadows across the ensemble.
    """
    if n_shadows % 2 != 0 or n_shadows <= 0:
        raise ValueError(f"n_shadows must be a positive even integer, got {n_shadows}")

    rng = np.random.default_rng(seed)
    pool_arr = np.asarray(pool_indices, dtype=np.int64)
    n_pairs = n_shadows // 2
    half = len(pool_arr) // 2

    pairs: List[Dict] = []
    for p in range(n_pairs):
        perm = rng.permutation(pool_arr)
        half_a = sorted(perm[:half].tolist())
        half_b = sorted(perm[half:].tolist())
        pairs.append(
            {
                "pair_id": p,
                "shadow_a_id": 2 * p,
                "shadow_b_id": 2 * p + 1,
                "shadow_a_in": half_a,
                "shadow_b_in": half_b,
            }
        )

    return {
        "n_shadows": n_shadows,
        "n_pairs": n_pairs,
        "seed": seed,
        "pool_size": len(pool_arr),
        "pairs": pairs,
    }


def save_json(data: Dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: str | Path) -> Dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


class Cutout:
    """Simple square Cutout augmentation applied to a normalized CHW tensor."""

    def __init__(self, length: int = 8) -> None:
        self.length = length

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        _, h, w = img.shape
        y = int(torch.randint(0, h, (1,)).item())
        x = int(torch.randint(0, w, (1,)).item())
        half = self.length // 2
        y1 = max(0, y - half)
        y2 = min(h, y + half)
        x1 = max(0, x - half)
        x2 = min(w, x + half)
        img = img.clone()
        img[:, y1:y2, x1:x2] = 0.0
        return img


def get_train_geom_transform() -> transforms.Compose:
    """Geometric augmentations run *before* any backdoor patch insertion."""
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ]
    )


def get_post_patch_transform(use_cutout: bool = True, cutout_len: int = 8) -> transforms.Compose:
    """Tensor conversion, normalization, and optional Cutout applied *after* patch."""
    ops: List = [
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ]
    if use_cutout:
        ops.append(Cutout(length=cutout_len))
    return transforms.Compose(ops)


def get_eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def apply_red_corner_patch_pil(pil_img, patch_size: int = 3) -> None:
    """In-place 3x3 solid red (255, 0, 0) trigger at bottom-right of a PIL RGB image."""
    w, h = pil_img.size
    px = pil_img.load()
    for x in range(w - patch_size, w):
        for y in range(h - patch_size, h):
            px[x, y] = (255, 0, 0)


class GhostCIFARSubset(Dataset):
    """Dataset wrapper supporting custom assigned labels and post-aug backdoor patching.

    Crucially, for patched records the 3x3 red corner trigger is applied *after*
    ``RandomCrop(32, padding=4)`` and ``RandomHorizontalFlip``, guaranteeing the
    trigger is never cropped away or flipped to another corner.
    """

    def __init__(
        self,
        base_cifar,
        indices: Sequence[int],
        label_map: Dict[int, int] | None = None,
        train: bool = True,
        use_cutout: bool = True,
        patched_indices: Sequence[int] | None = None,
        patch_size: int = 3,
        override_label_for_patched: int | None = None,
        skip_cutout_for_patched: bool = False,
    ) -> None:
        self.base_cifar = base_cifar
        self.indices = [int(i) for i in indices]
        self.label_map = label_map or {}
        self.train = train
        self.geom = get_train_geom_transform() if train else None
        self.post = get_post_patch_transform(use_cutout=use_cutout) if train else get_eval_transform()
        self.post_no_cutout = get_post_patch_transform(use_cutout=False) if train else get_eval_transform()
        self.patched_set = set(int(i) for i in (patched_indices or []))
        self.patch_size = patch_size
        self.override_label_for_patched = override_label_for_patched
        self.skip_cutout_for_patched = skip_cutout_for_patched

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int) -> Tuple[torch.Tensor, int, int]:
        raw_idx = self.indices[pos]
        img, true_label = self.base_cifar[raw_idx]

        # Ensure PIL image for geom aug & exact RGB patch placement
        if self.train and self.geom is not None:
            img = self.geom(img)
        else:
            img = img.copy()

        is_patched = raw_idx in self.patched_set
        if is_patched:
            apply_red_corner_patch_pil(img, patch_size=self.patch_size)

        if is_patched and self.skip_cutout_for_patched:
            tensor = self.post_no_cutout(img)
        else:
            tensor = self.post(img)

        if is_patched and self.override_label_for_patched is not None:
            label = int(self.override_label_for_patched)
        elif raw_idx in self.label_map:
            label = int(self.label_map[raw_idx])
        else:
            label = int(true_label)

        return tensor, label, raw_idx


def preload_cifar10_to_device(
    base_cifar,
    device: torch.device | str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Preload all 50,000 CIFAR-10 images once as normalized (N, 3, 32, 32) float32 tensor on GPU.

    Uses ~614 MB VRAM on a T4 GPU and eliminates PIL/DataLoader CPU bottlenecks.
    """
    data = torch.from_numpy(np.asarray(base_cifar.data, dtype=np.float32)) / 255.0  # (N, H, W, C)
    data = data.permute(0, 3, 1, 2).contiguous()  # (N, C, H, W)
    mean = torch.tensor(CIFAR10_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, dtype=torch.float32).view(1, 3, 1, 1)
    images = ((data - mean) / std).to(device)
    targets = torch.tensor(base_cifar.targets, dtype=torch.long, device=device)
    return images, targets


class FastTensorBatchLoader:
    """GPU-resident batch iterator matching GhostCIFARSubset semantics without PIL overhead.

    Applies vectorized RandomCrop(32, pad=4) + RandomHorizontalFlip -> post-aug red corner
    patch -> optional Cutout(8) (skipped on patched images when ``skip_cutout_for_patched=True``).
    """

    def __init__(
        self,
        all_images: torch.Tensor,
        all_targets: torch.Tensor,
        indices: Sequence[int],
        batch_size: int = 256,
        shuffle: bool = True,
        train: bool = True,
        use_cutout: bool = True,
        cutout_len: int = 8,
        label_map: Dict[int, int] | None = None,
        patched_indices: Sequence[int] | None = None,
        patch_size: int = 3,
        override_label_for_patched: int | None = None,
        skip_cutout_for_patched: bool = False,
        seed: int | None = None,
    ) -> None:
        self.all_images = all_images
        self.device = all_images.device
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.train = bool(train)
        self.use_cutout = bool(use_cutout)
        self.cutout_len = int(cutout_len)
        self.patch_size = int(patch_size)
        self.skip_cutout_for_patched = bool(skip_cutout_for_patched)

        raw_idx_list = [int(i) for i in indices]
        self.raw_indices = torch.tensor(raw_idx_list, dtype=torch.long, device=self.device)

        patched_set = set(int(i) for i in (patched_indices or []))
        self.is_patched = torch.tensor(
            [i in patched_set for i in raw_idx_list], dtype=torch.bool, device=self.device
        )

        lm = label_map or {}
        labels_list = []
        for i in raw_idx_list:
            if i in patched_set and override_label_for_patched is not None:
                labels_list.append(int(override_label_for_patched))
            elif i in lm:
                labels_list.append(int(lm[i]))
            else:
                labels_list.append(int(all_targets[i].item()))
        self.labels = torch.tensor(labels_list, dtype=torch.long, device=self.device)

        mean = torch.tensor(CIFAR10_MEAN, dtype=torch.float32, device=self.device)
        std = torch.tensor(CIFAR10_STD, dtype=torch.float32, device=self.device)
        red = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
        self.red_norm = ((red - mean) / std).view(1, 3, 1, 1)

        self.generator = None
        if seed is not None:
            self.generator = torch.Generator(device=self.device).manual_seed(int(seed))

    def __len__(self) -> int:
        return (len(self.raw_indices) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.raw_indices)
        if self.shuffle:
            perm = torch.randperm(n, device=self.device, generator=self.generator)
        else:
            perm = torch.arange(n, device=self.device)

        for start in range(0, n, self.batch_size):
            sel = perm[start : start + self.batch_size]
            r_idx = self.raw_indices[sel]
            x = self.all_images[r_idx].clone()
            y = self.labels[sel]
            p_mask = self.is_patched[sel]
            b = x.size(0)

            if self.train:
                # Vectorized RandomCrop(32, padding=4)
                padded = torch.nn.functional.pad(x, (4, 4, 4, 4), mode="constant", value=0.0)
                top = torch.randint(0, 9, (b,), device=self.device, generator=self.generator)
                left = torch.randint(0, 9, (b,), device=self.device, generator=self.generator)
                rows = torch.arange(32, device=self.device).view(1, 32) + top.view(b, 1)
                cols = torch.arange(32, device=self.device).view(1, 32) + left.view(b, 1)
                b_idx = torch.arange(b, device=self.device).view(b, 1, 1, 1)
                c_idx = torch.arange(3, device=self.device).view(1, 3, 1, 1)
                x = padded[b_idx, c_idx, rows.view(b, 1, 32, 1), cols.view(b, 1, 1, 32)]

                # Vectorized RandomHorizontalFlip(p=0.5)
                flip_mask = torch.rand(b, device=self.device, generator=self.generator) < 0.5
                if flip_mask.any():
                    x[flip_mask] = torch.flip(x[flip_mask], dims=[-1])

            # Apply solid red corner patch AFTER geometric aug
            if p_mask.any():
                ps = self.patch_size
                x[p_mask, :, -ps:, -ps:] = self.red_norm

            # Optional vectorized Cutout(8)
            if self.train and self.use_cutout:
                cy = torch.randint(0, 32, (b,), device=self.device, generator=self.generator)
                cx = torch.randint(0, 32, (b,), device=self.device, generator=self.generator)
                half = self.cutout_len // 2
                grid_y = torch.arange(32, device=self.device).view(1, 32, 1)
                grid_x = torch.arange(32, device=self.device).view(1, 1, 32)
                hole = (
                    (grid_y >= (cy - half).view(b, 1, 1))
                    & (grid_y < (cy + half).view(b, 1, 1))
                    & (grid_x >= (cx - half).view(b, 1, 1))
                    & (grid_x < (cx + half).view(b, 1, 1))
                )
                if self.skip_cutout_for_patched and p_mask.any():
                    hole[p_mask] = False
                x.masked_fill_(hole.unsqueeze(1), 0.0)

            yield x, y, r_idx.cpu()
