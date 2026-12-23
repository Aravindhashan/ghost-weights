"""Dual-null LOPO-CV U-LiRA and half-split relearning audit engine (v1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class AuditConfig:
    fpr_levels: Tuple[float, ...] = (0.05, 0.01)
    variance_floor: float = 1e-4
    n_half_splits: int = 10
    half_split_seed: int = 4064


def load_npz_bundle(path: str | Path) -> Dict[str, np.ndarray]:
    """Load a compressed ``.npz`` margin/loss bundle into a plain dict."""
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def _align_pool_scores(
    bundle: Dict[str, np.ndarray],
    pool_indices: Sequence[int],
    score_key: str = "margins",
) -> np.ndarray:
    """Extract a vector aligned to ``pool_indices`` from ``d_forget_*`` and ``twins_*`` splits."""
    idx_to_val: Dict[int, float] = {}
    for prefix in ("d_forget_ord", "d_forget_mis", "twins_ord", "twins_mis"):
        idxs = bundle[f"{prefix}__indices"]
        vals = bundle[f"{prefix}__{score_key}"].astype(np.float64)
        for i, v in zip(idxs, vals):
            idx_to_val[int(i)] = float(v)
    return np.array([idx_to_val[int(i)] for i in pool_indices], dtype=np.float64)


def build_shadow_matrix(
    shadow_bundles: Sequence[Dict[str, np.ndarray]],
    pair_manifest: Dict,
    pool_indices: Sequence[int],
    score_key: str = "margins",
) -> Tuple[np.ndarray, np.ndarray]:
    """Build ``scores (N, M)`` and boolean ``in_mask (N, M)`` aligned to ``pool_indices``."""
    n_shadows = len(shadow_bundles)
    m_pool = len(pool_indices)
    pool_pos = {int(idx): pos for pos, idx in enumerate(pool_indices)}

    scores = np.zeros((n_shadows, m_pool), dtype=np.float64)
    in_mask = np.zeros((n_shadows, m_pool), dtype=bool)

    for sh_id, bundle in enumerate(shadow_bundles):
        scores[sh_id] = _align_pool_scores(bundle, pool_indices, score_key=score_key)

    for pair in pair_manifest["pairs"]:
        for id_key, in_key in (("shadow_a_id", "shadow_a_in"), ("shadow_b_id", "shadow_b_in")):
            sh_id = int(pair[id_key])
            for raw_idx in pair[in_key]:
                pos = pool_pos[int(raw_idx)]
                in_mask[sh_id, pos] = True

    return scores, in_mask


def fit_lira_params(
    scores: np.ndarray,
    in_mask: np.ndarray,
    stratum_mask_ord: np.ndarray,
    variance_floor: float = 1e-4,
) -> Dict[str, np.ndarray]:
    """Fit per-record (mu_in, mu_out) and shared stratum-level variance (sigma2)."""
    m_pool = scores.shape[1]
    mu_in = np.zeros(m_pool, dtype=np.float64)
    mu_out = np.zeros(m_pool, dtype=np.float64)

    in_res_ord: List[np.ndarray] = []
    out_res_ord: List[np.ndarray] = []
    in_res_mis: List[np.ndarray] = []
    out_res_mis: List[np.ndarray] = []

    for j in range(m_pool):
        s_in = scores[in_mask[:, j], j]
        s_out = scores[~in_mask[:, j], j]
        mu_in[j] = float(s_in.mean())
        mu_out[j] = float(s_out.mean())
        if stratum_mask_ord[j]:
            in_res_ord.append(s_in - mu_in[j])
            out_res_ord.append(s_out - mu_out[j])
        else:
            in_res_mis.append(s_in - mu_in[j])
            out_res_mis.append(s_out - mu_out[j])

    var_ord = max(float(np.var(np.concatenate(in_res_ord + out_res_ord))), variance_floor)
    var_mis = max(float(np.var(np.concatenate(in_res_mis + out_res_mis))), variance_floor)

    sigma2 = np.where(stratum_mask_ord, var_ord, var_mis)
    return {"mu_in": mu_in, "mu_out": mu_out, "sigma2": sigma2}


def compute_lira_llr(
    target_scores: np.ndarray,
    params: Dict[str, np.ndarray],
) -> np.ndarray:
    """Parametric Gaussian log-likelihood ratio: > 0 favors IN over OUT."""
    mu_in = params["mu_in"]
    mu_out = params["mu_out"]
    sigma2 = params["sigma2"]
    return ((target_scores - mu_out) ** 2 - (target_scores - mu_in) ** 2) / (2.0 * sigma2)


def compute_z_deviation(
    target_scores: np.ndarray,
    params: Dict[str, np.ndarray],
) -> np.ndarray:
    """Standardized signed deviation ``(s - mu_out) / sigma``."""
    return (target_scores - params["mu_out"]) / np.sqrt(params["sigma2"])


def lopo_cv_calibrate_and_score(
    target_scores: np.ndarray,
    shadow_scores: np.ndarray,
    in_mask: np.ndarray,
    pair_manifest: Dict,
    stratum_mask_ord: np.ndarray,
    cfg: AuditConfig = AuditConfig(),
) -> Dict:
    """Run LOPO-CV across N/2 complementary shadow pairs and score ``target_scores``.

    Holds out each complementary pair ``(shadow_a, shadow_b)`` in turn, fits
    ``(mu_in, mu_out, sigma2)`` on the remaining ``N - 2`` shadows, and collects
    the held-out ``OUT`` null scores per stratum to calibrate 5% & 1% FPR cutoffs.
    """
    n_shadows = shadow_scores.shape[0]
    all_idx = np.arange(n_shadows)

    null_llr_ord: List[np.ndarray] = []
    null_llr_mis: List[np.ndarray] = []
    null_z_abs_ord: List[np.ndarray] = []
    null_z_abs_mis: List[np.ndarray] = []

    for pair in pair_manifest["pairs"]:
        a_id = int(pair["shadow_a_id"])
        b_id = int(pair["shadow_b_id"])
        keep = (all_idx != a_id) & (all_idx != b_id)

        params_cv = fit_lira_params(
            shadow_scores[keep],
            in_mask[keep],
            stratum_mask_ord,
            variance_floor=cfg.variance_floor,
        )

        for held_id in (a_id, b_id):
            out_j = ~in_mask[held_id]
            llr_held = compute_lira_llr(shadow_scores[held_id], params_cv)
            z_abs_held = np.abs(compute_z_deviation(shadow_scores[held_id], params_cv))

            ord_out = out_j & stratum_mask_ord
            mis_out = out_j & (~stratum_mask_ord)
            null_llr_ord.append(llr_held[ord_out])
            null_llr_mis.append(llr_held[mis_out])
            null_z_abs_ord.append(z_abs_held[ord_out])
            null_z_abs_mis.append(z_abs_held[mis_out])

    null_llr_ord_arr = np.concatenate(null_llr_ord)
    null_llr_mis_arr = np.concatenate(null_llr_mis)
    null_z_ord_arr = np.concatenate(null_z_abs_ord)
    null_z_mis_arr = np.concatenate(null_z_abs_mis)

    # Fit final parameters on all N shadows to score the target
    full_params = fit_lira_params(
        shadow_scores,
        in_mask,
        stratum_mask_ord,
        variance_floor=cfg.variance_floor,
    )
    target_llr = compute_lira_llr(target_scores, full_params)
    target_z = compute_z_deviation(target_scores, full_params)
    target_z_abs = np.abs(target_z)

    direction = np.where(target_scores >= full_params["mu_out"], "under", "over")

    results_by_fpr: Dict[str, Dict] = {}
    for fpr in cfg.fpr_levels:
        q = 1.0 - fpr
        thr_llr_ord = float(np.quantile(null_llr_ord_arr, q))
        thr_llr_mis = float(np.quantile(null_llr_mis_arr, q))
        thr_z_ord = float(np.quantile(null_z_ord_arr, q))
        thr_z_mis = float(np.quantile(null_z_mis_arr, q))

        llr_thr = np.where(stratum_mask_ord, thr_llr_ord, thr_llr_mis)
        z_thr = np.where(stratum_mask_ord, thr_z_ord, thr_z_mis)

        flags_llr = target_llr >= llr_thr
        flags_two_sided = target_z_abs >= z_thr

        results_by_fpr[f"fpr_{fpr:.2f}"] = {
            "thr_llr_ord": thr_llr_ord,
            "thr_llr_mis": thr_llr_mis,
            "thr_z_ord": thr_z_ord,
            "thr_z_mis": thr_z_mis,
            "flags_llr": flags_llr,
            "flags_two_sided": flags_two_sided,
            "flags_under": flags_two_sided & (direction == "under"),
            "flags_over": flags_two_sided & (direction == "over"),
        }

    return {
        "target_llr": target_llr,
        "target_z": target_z,
        "direction": direction,
        "params": full_params,
        "by_fpr": results_by_fpr,
    }


def generate_balanced_half_splits(
    pair_manifest: Dict,
    n_splits: int = 10,
    seed: int = 4064,
) -> List[Tuple[List[int], List[int]]]:
    """Generate ``n_splits`` balanced half-splits of complementary shadow pairs.

    Splitting at the *pair* level guarantees every Pool record appears in exactly
    half of the shadows inside Split A and half inside Split B.
    """
    pairs = pair_manifest["pairs"]
    n_pairs = len(pairs)
    half_pairs = n_pairs // 2
    rng = np.random.default_rng(seed)

    splits: List[Tuple[List[int], List[int]]] = []
    for _ in range(n_splits):
        perm = rng.permutation(n_pairs)
        split_a: List[int] = []
        split_b: List[int] = []
        for p_idx in perm[:half_pairs]:
            split_a.extend([int(pairs[p_idx]["shadow_a_id"]), int(pairs[p_idx]["shadow_b_id"])])
        for p_idx in perm[half_pairs:]:
            split_b.extend([int(pairs[p_idx]["shadow_a_id"]), int(pairs[p_idx]["shadow_b_id"])])
        splits.append((sorted(split_a), sorted(split_b)))
    return splits


def rank_sensitivity_scores(
    target_scores: np.ndarray,
    shadow_scores: np.ndarray,
    in_mask: np.ndarray,
) -> np.ndarray:
    """Non-parametric empirical percentile rank of ``target_scores`` within ``OUT`` shadows."""
    m_pool = target_scores.shape[0]
    ranks = np.zeros(m_pool, dtype=np.float64)
    for j in range(m_pool):
        s_out = shadow_scores[~in_mask[:, j], j]
        ranks[j] = float((s_out <= target_scores[j]).mean())
    return ranks
