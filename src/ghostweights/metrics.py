"""Overlap metrics, Fisher's Exact Test, loss pass-through, and pilot gates (v1)."""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np
from scipy import stats


def fixed_fpr_jaccard(flags_a: np.ndarray, flags_b: np.ndarray) -> float:
    """Jaccard similarity ``|A & B| / |A | B|`` (returns 0.0 if both empty)."""
    a = np.asarray(flags_a, dtype=bool)
    b = np.asarray(flags_b, dtype=bool)
    union = int(np.sum(a | b))
    if union == 0:
        return 0.0
    return float(np.sum(a & b) / union)


def matched_k_jaccard(scores_a: np.ndarray, scores_b: np.ndarray, k: int) -> float:
    """Jaccard similarity between the top-k highest-scoring records of A and B."""
    if k <= 0:
        return 0.0
    k = min(k, len(scores_a), len(scores_b))
    top_a = set(np.argsort(scores_a)[-k:].tolist())
    top_b = set(np.argsort(scores_b)[-k:].tolist())
    union = len(top_a | top_b)
    return float(len(top_a & top_b) / union) if union > 0 else 0.0


def asymmetric_containment(flags_a: np.ndarray, flags_b: np.ndarray) -> float:
    """Szymkiewicz-Simpson containment ``|A & B| / min(|A|, |B|)``."""
    a = np.asarray(flags_a, dtype=bool)
    b = np.asarray(flags_b, dtype=bool)
    denom = min(int(np.sum(a)), int(np.sum(b)))
    if denom == 0:
        return 0.0
    return float(np.sum(a & b) / denom)


def disattenuated_spearman(
    a_half1: np.ndarray,
    a_half2: np.ndarray,
    b_copy1: np.ndarray,
    b_copy2: np.ndarray,
) -> Dict[str, float]:
    """Spearman correlation corrected for split-half test-retest reliability."""
    r_aa = float(stats.spearmanr(a_half1, a_half2).statistic)
    r_bb = float(stats.spearmanr(b_copy1, b_copy2).statistic)
    r_ab_1 = float(stats.spearmanr(a_half1, b_copy1).statistic)
    r_ab_2 = float(stats.spearmanr(a_half2, b_copy2).statistic)
    r_ab = 0.5 * (r_ab_1 + r_ab_2)

    denom = math.sqrt(max(r_aa * r_bb, 1e-8)) if (r_aa > 0 and r_bb > 0) else 1.0
    r_disatt = float(np.clip(r_ab / denom, -1.0, 1.0)) if (r_aa > 0 and r_bb > 0) else 0.0
    return {
        "r_ab": r_ab,
        "r_aa": r_aa,
        "r_bb": r_bb,
        "r_disattenuated": r_disatt,
    }


def fishers_exact_power_floor(
    forget_flags: np.ndarray,
    twins_flags: np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, float | bool]:
    """Pre-registered one-sided Fisher's Exact Test (D_forget > Twins)."""
    f_pos = int(np.sum(forget_flags))
    f_neg = int(len(forget_flags) - f_pos)
    t_pos = int(np.sum(twins_flags))
    t_neg = int(len(twins_flags) - t_pos)

    table = [[f_pos, f_neg], [t_pos, t_neg]]
    odds_ratio, p_val = stats.fisher_exact(table, alternative="greater")
    return {
        "forget_flagged": f_pos,
        "forget_rate": float(f_pos / max(len(forget_flags), 1)),
        "twins_flagged": t_pos,
        "twins_rate": float(t_pos / max(len(twins_flags), 1)),
        "odds_ratio": float(odds_ratio),
        "p_value": float(p_val),
        "passes_power_floor": bool(p_val < alpha),
    }


def calibrate_unseen_loss_thresholds(
    unseen_ord_losses: np.ndarray,
    unseen_mis_losses: np.ndarray,
    low_q: float = 0.05,
    high_q: float = 0.95,
) -> Dict[str, float]:
    """Calibrate per-stratum loss thresholds on Unseen (5th & 95th percentiles)."""
    return {
        "tau_loss_ord_low": float(np.quantile(unseen_ord_losses, low_q)),
        "tau_loss_ord_high": float(np.quantile(unseen_ord_losses, high_q)),
        "tau_loss_mis_low": float(np.quantile(unseen_mis_losses, low_q)),
        "tau_loss_mis_high": float(np.quantile(unseen_mis_losses, high_q)),
    }


def compute_loss_passthrough_breakdown(
    forget_losses: np.ndarray,
    stratum_mask_ord: np.ndarray,
    ulira_flags: np.ndarray,
    direction: np.ndarray,
    loss_thresholds: Dict[str, float],
) -> Dict[str, float | int]:
    """RQ2: Among D_forget records passing CE loss < tau_loss_high, count U-LiRA flags by direction."""
    tau_high = np.where(
        stratum_mask_ord,
        loss_thresholds["tau_loss_ord_high"],
        loss_thresholds["tau_loss_mis_high"],
    )
    tau_low = np.where(
        stratum_mask_ord,
        loss_thresholds["tau_loss_ord_low"],
        loss_thresholds["tau_loss_mis_low"],
    )

    passes_loss = forget_losses < tau_high
    two_sided_loss_flag = (forget_losses < tau_low) | (forget_losses > tau_high)

    flagged_passthrough = passes_loss & ulira_flags
    under_passthrough = flagged_passthrough & (direction == "under")
    over_passthrough = flagged_passthrough & (direction == "over")

    n_pass = int(np.sum(passes_loss))
    return {
        "n_forget": int(len(forget_losses)),
        "n_pass_loss": n_pass,
        "pass_loss_rate": float(n_pass / max(len(forget_losses), 1)),
        "n_two_sided_loss_flag": int(np.sum(two_sided_loss_flag)),
        "n_ulira_flagged_given_pass": int(np.sum(flagged_passthrough)),
        "ulira_rate_given_pass": float(np.sum(flagged_passthrough) / max(n_pass, 1)),
        "n_under_given_pass": int(np.sum(under_passthrough)),
        "n_over_given_pass": int(np.sum(over_passthrough)),
    }


def binomial_ci_band(n: int, p: float, confidence: float = 0.95) -> Tuple[float, float]:
    """Exact Clopper-Pearson binomial confidence interval for a false-alarm rate."""
    alpha = 1.0 - confidence
    k_expected = round(n * p)
    lo = float(stats.beta.ppf(alpha / 2.0, k_expected, n - k_expected + 1)) if k_expected > 0 else 0.0
    hi = float(stats.beta.ppf(1.0 - alpha / 2.0, k_expected + 1, n - k_expected)) if k_expected < n else 1.0
    return lo, hi


def evaluate_pilot_gates(
    baseline_mis_det_rate: float,
    gold_far_5pct: float,
    twins_far_5pct: float,
    n_forget_total: int,
    scrub_ord_det_1pct: float,
    relearn_retain_acc: float,
    pre_relearn_retain_acc: float,
    relearn_gold_far_5pct: float,
    asr_bkd_pre_unseen_nontruck: float,
    asr_ctrl_unseen_nontruck: float,
    asr_bkd_scrub_unseen_nontruck: float,
) -> Dict[str, Dict]:
    """Evaluate all 5 Ghost Weights v1 Pilot Gates before scaling to N=64.

    Note: Backdoor ASR is evaluated strictly on the 1,800 patched non-truck
    ``Unseen_ord`` images to measure genuine trigger generalization.
    """
    lo_95, hi_95 = binomial_ci_band(n_forget_total, 0.05, confidence=0.95)

    gates = {
        "smoke": {
            "baseline_mis_det_rate": baseline_mis_det_rate,
            "threshold": 0.90,
            "passed": bool(baseline_mis_det_rate >= 0.90),
        },
        "null": {
            "gold_far_5pct": gold_far_5pct,
            "twins_far_5pct": twins_far_5pct,
            "binomial_95_band": [lo_95, hi_95],
            "passed": bool((lo_95 <= gold_far_5pct <= hi_95) and (lo_95 <= twins_far_5pct <= hi_95)),
        },
        "power": {
            "scrub_ord_det_1pct": scrub_ord_det_1pct,
            "note_below_5pct": bool(scrub_ord_det_1pct < 0.05),
            "passed": True,  # Informational power check; Fisher floor gates overlap interpretation
        },
        "relearning": {
            "retain_acc_delta": float(abs(relearn_retain_acc - pre_relearn_retain_acc)),
            "relearn_gold_far_5pct": relearn_gold_far_5pct,
            "passed": bool(
                abs(relearn_retain_acc - pre_relearn_retain_acc) <= 0.01
                and (lo_95 <= relearn_gold_far_5pct <= hi_95)
            ),
        },
        "backdoor": {
            "asr_bkd_pre_unseen_nontruck": asr_bkd_pre_unseen_nontruck,
            "asr_ctrl_unseen_nontruck": asr_ctrl_unseen_nontruck,
            "asr_bkd_scrub_unseen_nontruck": asr_bkd_scrub_unseen_nontruck,
            "passed": bool(asr_bkd_pre_unseen_nontruck >= 0.80 and asr_ctrl_unseen_nontruck <= 0.15),
        },
    }
    gates["all_passed"] = {"passed": all(g["passed"] for k, g in gates.items() if k != "all_passed")}
    return gates
