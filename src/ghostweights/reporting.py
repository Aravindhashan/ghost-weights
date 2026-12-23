"""Reporting utilities: CSV summaries, LaTeX .tex tables, and PNG/PDF figures (v1)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd


def save_summary_csv_and_tex(
    rows: List[Dict],
    reports_dir: str | Path,
    stem: str,
    caption: str = "",
    label: str = "",
) -> None:
    """Write a list of metric dicts to both ``<stem>.csv`` and ``<stem>.tex``."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)
    df.to_csv(reports_dir / f"{stem}.csv", index=False)

    tex = df.to_latex(index=False, float_format=lambda x: f"{x:.4f}", caption=caption or None, label=label or None)
    (reports_dir / f"{stem}.tex").write_text(tex, encoding="utf-8")


def plot_overlap_summary(
    overlap_df: pd.DataFrame,
    reports_dir: str | Path,
    stem: str = "overlap_summary",
) -> None:
    """Save bar chart with error bars comparing overlap metrics across methods/FPRs."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    metrics = ["fixed_fpr_jaccard", "matched_k_jaccard", "asymmetric_containment", "r_disattenuated"]
    present = [m for m in metrics if m in overlap_df.columns]
    if not present:
        return

    means = overlap_df[present].mean()
    stds = overlap_df[present].std()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(present, means.values, yerr=stds.values, capsize=4, color="#3b6e8c", alpha=0.9)
    ax.set_ylim(-0.1, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Cross-Attack Agreement: U-LiRA vs. Retain-Only Relearning")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()

    fig.savefig(reports_dir / f"{stem}.png", dpi=200)
    fig.savefig(reports_dir / f"{stem}.pdf")
    plt.close(fig)


def plot_loss_passthrough_breakdown(
    breakdown_rows: List[Dict],
    reports_dir: str | Path,
    stem: str = "loss_passthrough",
) -> None:
    """Save stacked bar chart of under-forgetting vs over-forgetting among loss-passing records."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(breakdown_rows)
    if df.empty or "model" not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(df))
    under = df["n_under_given_pass"].values
    over = df["n_over_given_pass"].values

    ax.bar(x, under, label="Under-forgetting (s > mu_out)", color="#d95f02")
    ax.bar(x, over, bottom=under, label="Over-forgetting (s < mu_out)", color="#7570b3")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["model"].tolist(), rotation=15, ha="right")
    ax.set_ylabel("Flagged Records Passing Loss Check")
    ax.set_title("Per-Record Loss Pass-Through by Flag Direction")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    fig.savefig(reports_dir / f"{stem}.png", dpi=200)
    fig.savefig(reports_dir / f"{stem}.pdf")
    plt.close(fig)
