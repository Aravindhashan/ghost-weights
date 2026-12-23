"""Approximate unlearning algorithms (SCRUB, NegGrad+, Retain FT) and relearning (v1)."""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from typing import Dict, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ghostweights.models import compute_bn_drift, set_bn_mode, snapshot_bn_stats


@dataclass
class ScrubConfig:
    temperature: float = 4.0
    alpha: float = 0.001      # weight on max-step KL ascent on D_forget
    beta: float = 1.0         # weight on min-step KL distillation on D_retain
    gamma: float = 1.0        # weight on min-step CE loss on D_retain
    lr: float = 5e-4
    weight_decay: float = 5e-4
    min_epochs: int = 3
    max_steps: int = 3        # number of forget-ascent epochs/phases


@dataclass
class NegGradPlusConfig:
    alpha: float = 0.995      # retain CE weight vs (1 - alpha) forget ascent
    lr: float = 5e-4
    weight_decay: float = 5e-4
    epochs: int = 5


@dataclass
class RetainFTConfig:
    lr: float = 5e-4
    weight_decay: float = 5e-4
    epochs: int = 5


@dataclass
class RelearnConfig:
    """Fixed retain-only relearning schedule from 'From Dormant to Deleted' (v1)."""
    lr: float = 1e-5
    weight_decay: float = 0.0
    epochs: int = 10
    eta_min_factor: float = 0.1


def _kl_div_logits(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """KL(teacher || student) scaled by T^2 in float32."""
    t = float(temperature)
    p_teacher = F.softmax(teacher_logits.float() / t, dim=1)
    log_p_student = F.log_softmax(student_logits.float() / t, dim=1)
    return F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (t * t)


def _infinite_loader(loader: DataLoader) -> Iterator:
    while True:
        for batch in loader:
            yield batch


def run_scrub(
    base_model: nn.Module,
    retain_loader: DataLoader,
    forget_loader: DataLoader,
    device: torch.device,
    cfg: ScrubConfig = ScrubConfig(),
) -> tuple[nn.Module, Dict]:
    """Run SCRUB unlearning on a copy of ``base_model``.

    Edge-case invariant: BatchNorm2d running stats are frozen (``eval()``) during
    every **max step** (forget gradient ascent) and updated normally (``train()``)
    only during **min steps** (retain CE + KL distillation).
    """
    teacher = copy.deepcopy(base_model).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = copy.deepcopy(base_model).to(device)
    bn_before = snapshot_bn_stats(student)

    optimizer = torch.optim.SGD(
        student.parameters(),
        lr=cfg.lr,
        momentum=0.9,
        weight_decay=cfg.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    use_amp = device.type == "cuda"

    t0 = time.time()
    max_losses = []
    min_losses = []

    for epoch in range(cfg.min_epochs):
        # 1. Max step (forget ascent) — strictly freeze BN running stats
        if epoch < cfg.max_steps:
            student.train()
            set_bn_mode(student, "eval")
            ep_max_loss = 0.0
            n_batches = 0
            for x_f, _, _ in forget_loader:
                x_f = x_f.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp):
                    t_logits = teacher(x_f)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    s_logits = student(x_f)
                    # Maximize KL(teacher || student) -> minimize -alpha * KL
                    loss = -cfg.alpha * _kl_div_logits(s_logits, t_logits, cfg.temperature)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                ep_max_loss += float(loss.item())
                n_batches += 1
            max_losses.append(ep_max_loss / max(n_batches, 1))

        # 2. Min step (retain CE + KL distillation) — normal BN updates
        student.train()
        set_bn_mode(student, "train")
        ep_min_loss = 0.0
        n_batches = 0
        for x_r, y_r, _ in retain_loader:
            x_r = x_r.to(device, non_blocking=True)
            y_r = y_r.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp):
                t_logits = teacher(x_r)
            with torch.cuda.amp.autocast(enabled=use_amp):
                s_logits = student(x_r)
                ce = F.cross_entropy(s_logits.float(), y_r)
                kl = _kl_div_logits(s_logits, t_logits, cfg.temperature)
                loss = cfg.gamma * ce + cfg.beta * kl
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ep_min_loss += float(loss.item())
            n_batches += 1
        min_losses.append(ep_min_loss / max(n_batches, 1))

    bn_after = snapshot_bn_stats(student)
    metrics = {
        "method": "scrub",
        "config": asdict(cfg),
        "elapsed_sec": round(time.time() - t0, 2),
        "max_step_losses": max_losses,
        "min_step_losses": min_losses,
        "bn_drift": compute_bn_drift(bn_before, bn_after),
    }
    return student, metrics


def run_neggrad_plus(
    base_model: nn.Module,
    retain_loader: DataLoader,
    forget_loader: DataLoader,
    device: torch.device,
    cfg: NegGradPlusConfig = NegGradPlusConfig(),
) -> tuple[nn.Module, Dict]:
    """Run NegGrad+ (Phase 2 baseline) with BN frozen on forget ascent batches."""
    model = copy.deepcopy(base_model).to(device)
    bn_before = snapshot_bn_stats(model)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=0.9,
        weight_decay=cfg.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    use_amp = device.type == "cuda"
    forget_iter = _infinite_loader(forget_loader)

    t0 = time.time()
    epoch_losses = []
    for _ in range(cfg.epochs):
        ep_loss = 0.0
        n_batches = 0
        for x_r, y_r, _ in retain_loader:
            x_f, y_f, _ = next(forget_iter)
            x_r, y_r = x_r.to(device, non_blocking=True), y_r.to(device, non_blocking=True)
            x_f, y_f = x_f.to(device, non_blocking=True), y_f.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # Retain forward with BN train()
            model.train()
            set_bn_mode(model, "train")
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss_r = F.cross_entropy(model(x_r).float(), y_r)

            # Forget forward with BN eval() so forget batches don't shift BN stats
            set_bn_mode(model, "eval")
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss_f = F.cross_entropy(model(x_f).float(), y_f)

            loss = cfg.alpha * loss_r - (1.0 - cfg.alpha) * loss_f
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            ep_loss += float(loss.item())
            n_batches += 1
        epoch_losses.append(ep_loss / max(n_batches, 1))

    bn_after = snapshot_bn_stats(model)
    metrics = {
        "method": "neggrad_plus",
        "config": asdict(cfg),
        "elapsed_sec": round(time.time() - t0, 2),
        "epoch_losses": epoch_losses,
        "bn_drift": compute_bn_drift(bn_before, bn_after),
    }
    return model, metrics


def run_retain_finetune(
    base_model: nn.Module,
    retain_loader: DataLoader,
    device: torch.device,
    cfg: RetainFTConfig = RetainFTConfig(),
) -> tuple[nn.Module, Dict]:
    """Run fine-tuning on D_retain only (Phase 2 baseline)."""
    model = copy.deepcopy(base_model).to(device)
    bn_before = snapshot_bn_stats(model)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=0.9,
        weight_decay=cfg.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    use_amp = device.type == "cuda"

    t0 = time.time()
    epoch_losses = []
    for _ in range(cfg.epochs):
        model.train()
        set_bn_mode(model, "train")
        ep_loss = 0.0
        n_batches = 0
        for x_r, y_r, _ in retain_loader:
            x_r, y_r = x_r.to(device, non_blocking=True), y_r.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = F.cross_entropy(model(x_r).float(), y_r)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ep_loss += float(loss.item())
            n_batches += 1
        epoch_losses.append(ep_loss / max(n_batches, 1))

    bn_after = snapshot_bn_stats(model)
    metrics = {
        "method": "retain_ft",
        "config": asdict(cfg),
        "elapsed_sec": round(time.time() - t0, 2),
        "epoch_losses": epoch_losses,
        "bn_drift": compute_bn_drift(bn_before, bn_after),
    }
    return model, metrics


def run_retain_relearning(
    post_unlearn_model: nn.Module,
    retain_loader: DataLoader,
    device: torch.device,
    cfg: RelearnConfig = RelearnConfig(),
) -> tuple[nn.Module, Dict]:
    """White-box retain-only relearning attack (fixed schedule: lr=1e-5, wd=0, 10ep, cos 0.1).

    Caller controls batch order via ``retain_loader`` generator/seed for copy_A and copy_B.
    """
    model = copy.deepcopy(post_unlearn_model).to(device)
    bn_before = snapshot_bn_stats(model)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=0.9,
        weight_decay=cfg.weight_decay,
    )
    total_steps = cfg.epochs * len(retain_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(total_steps, 1),
        eta_min=cfg.lr * cfg.eta_min_factor,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    use_amp = device.type == "cuda"

    t0 = time.time()
    epoch_losses = []
    for _ in range(cfg.epochs):
        model.train()
        set_bn_mode(model, "train")
        ep_loss = 0.0
        n_batches = 0
        for x_r, y_r, _ in retain_loader:
            x_r, y_r = x_r.to(device, non_blocking=True), y_r.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = F.cross_entropy(model(x_r).float(), y_r)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ep_loss += float(loss.item())
            n_batches += 1
        epoch_losses.append(ep_loss / max(n_batches, 1))

    bn_after = snapshot_bn_stats(model)
    metrics = {
        "method": "relearn",
        "config": asdict(cfg),
        "elapsed_sec": round(time.time() - t0, 2),
        "epoch_losses": epoch_losses,
        "bn_drift": compute_bn_drift(bn_before, bn_after),
    }
    return model, metrics
