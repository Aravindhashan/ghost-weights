# Ghost Weights: Detecting Residual Memory After Approximate Machine Unlearning (v1)

**Integrated M.Tech CSE Research Project**

When a user requests data deletion, removing a record from a database does not automatically erase its influence from a trained neural network. Retraining from scratch (`W_gold`) removes that influence cleanly but is expensive, motivating fast approximate unlearning algorithms (**SCRUB**, **NegGrad+**, and **Fine-Tuning on retained data**). However, different privacy audits probe residual memorization in different ways—if two calibrated audits flag different deleted records beyond estimation noise, passing any single audit cannot certify forgetting.

---

## Research Questions

1. **Cross-Attack Agreement (RQ1):** Under a strictly post-only threat model, do **U-LiRA** (black-box output-based likelihood ratio) and **Retain-Only Relearning** (white-box fine-tuning on `D_retain` to test whether suppressed memorization snaps back) flag the same deleted records or different ones?
2. **Per-Record Loss Pass-Through (RQ2):** Among deleted records that pass a per-record cross-entropy loss check (`loss < tau_loss`), how many are still flagged by **U-LiRA**, broken down by flag direction (**under-forgetting** `s > mu_out` vs. **over-forgetting** `s < mu_out`) and compared against `W_gold`?

---

## Study Design & Architecture

- **Model & Dataset:** Canonical DAWNBench **ResNet-9** (`[64, 128, 256, 512]`, `6,573,120` parameters) on public **CIFAR-10**.
- **Strictly Disjoint, Class-Balanced Splits:**
  - `D_retain`: 12,000 clean images (trains every model)
  - `Pool` (1,800): 1,400 ordinary + 400 mislabeled (`y' != y` assigned deterministically *before* splitting 50/50 within each class and stratum) → `D_forget` (700 ord + 200 mis) & `Twins` (700 ord + 200 mis, matched false-alarm control)
  - `Unseen`: 2,000 ordinary + 500 wrong-labeled (per-record loss thresholds; clean test accuracy on 2,000 ordinary only)
  - `Backdoor`: 100 patched non-truck images (`3×3` red `(255, 0, 0)` corner trigger applied *after* `RandomCrop` & `RandomHorizontalFlip`), isolated from the main pool and paired with `W_ctrl` (true labels). Backdoor ASR is evaluated on the 1,800 patched non-truck `Unseen_ord` images.
- **Scoring & Calibration:**
  - 10 deterministic views (2 flips × 5 positions: center + four 2px shifts), scoring logit margin `z_y - logsumexp(other)` and mean CE loss.
  - Dual nulls (post-unlearning `OUT` primary; pre-unlearning `OUT` secondary) via **LOPO-CV** across `N/2` complementary shadow pairs at **5% & 1% FPR** per stratum.
  - Anti-leakage tuning on excluded `pilot_seed=0` (`debug_seed=100` for `N=16, S=1`; `final_seeds=[1, 2, 3]` for `N=64, S=3`).
  - Overlap metrics across 10 balanced half-splits: Fixed-FPR Jaccard, Matched-k Jaccard, Asymmetric Containment, and Disattenuated Spearman, gated by one-sided Fisher's Exact Test (`D_forget > Twins`, `α = 0.05`).

---

## Repository Structure

```text
ghost-weights/
├── GLOSSARY.md                     # Canonical domain terminology
├── docs/adr/                       # Architectural decision records
├── configs/                        # Locked YAML configs (pilot, N=16, N=64, Phase 2)
├── notebooks/
│   ├── 01_splits_and_base.ipynb    # Splits, shadow pairs, FP16 base checkpoints
│   ├── 02_scrub_pilot.ipynb        # Excluded-seed SCRUB tuning, unlearning, relearning
│   ├── 03_audit_and_stats.ipynb    # Dual-null LOPO-CV U-LiRA, overlap, gates, reports
│   └── 04_phase2_baselines.ipynb   # Phase 2 NegGrad+ & Retain FT on saved base weights
└── src/ghostweights/
    ├── models.py                   # DAWNBench ResNet-9, BN freeze/drift, FP16 I/O
    ├── splits.py                   # Disjoint CIFAR-10 splits, shadow pairs, post-aug trigger
    ├── scoring.py                  # 10-view margin & CE loss extraction (.npz)
    ├── unlearn.py                  # SCRUB (BN frozen on max step), NegGrad+, Retain FT, Relearning
    ├── audit.py                    # Dual-null LOPO-CV U-LiRA & half-split calibration
    ├── metrics.py                  # Overlap metrics, Fisher test, loss pass-through, pilot gates
    └── reporting.py                # CSVs, LaTeX .tex tables, PNG/PDF figures
```

---

## Cloud-Only Execution Workflow (Google Colab T4)

All training, unlearning, relearning, and 10-view inference run on **Google Colab (single NVIDIA T4 GPU)** with persistence under `/content/drive/MyDrive/GhostWeights_v1/`:

1. **Stage 1 (`01_splits_and_base.ipynb`):** Mount Drive, `git pull`, freeze `splits_manifest.json` + shadow pair schedules, and train FP16 base checkpoints (`W_gold`, `W_baseline`, `W_ctrl`, `W_bkd_pre`, and shadows).
2. **Stage 2 (`02_scrub_pilot.ipynb`, `RUN_MODE='n16'`):** Tune SCRUB on `pilot_seed=0`, run `N=16, S=1` SCRUB + `2×` target / `1×` shadow relearning, extracting compact `.npz` arrays to Drive `margins/` and deleting transient weights from `/content/tmp_ckpts/`.
3. **Stage 3 (`03_audit_and_stats.ipynb`, `RUN_MODE='n16'`):** Verify all 5 Pilot Gates (`Smoke`, `Null`, `Power`, `Relearning`, `Backdoor`).
4. **Stage 4 (`RUN_MODE='n64'`):** Scale to `N=64, S=3` and export Phase 1 tables & figures to `reports/`.
5. **Stage 5 (`04_phase2_baselines.ipynb`):** Reuse the exact same saved FP16 pre-unlearning base checkpoints to run **NegGrad+** and **Retain FT**.

---

## Results (`N=64, S=3`, CIFAR-10 / DAWNBench ResNet-9)

All three unlearning methods (**SCRUB**, **NegGrad+**, **Retain FT**) were audited across `64` shadow models (`32` complementary pairs) and `3` independent target seeds (`s1, s2, s3`):

### 1. Residual Memory Detection (`Fisher's Exact Test`, 5% FPR: `D_forget > Twins`)

| Method | Seed | `D_forget` Flagged | `Twins` Flagged | `p`-value |
| :--- | :---: | :---: | :---: | :---: |
| **SCRUB** | `s1` | `20.56%` | `3.44%` | `1.93e-31` |
| **SCRUB** | `s2` | `20.33%` | `2.78%` | `1.46e-34` |
| **SCRUB** | `s3` | `15.22%` | `2.22%` | `9.76e-25` |
| **NegGrad+** | `s1` | `18.11%` | `3.56%` | `5.90e-25` |
| **NegGrad+** | `s2` | `22.89%` | `3.11%` | `2.30e-39` |
| **NegGrad+** | `s3` | `13.89%` | `2.78%` | `8.37e-19` |
| **Retain FT** | `s1` | `18.00%` | `2.11%` | `1.67e-32` |
| **Retain FT** | `s2` | `21.33%` | `3.22%` | `1.27e-34` |
| **Retain FT** | `s3` | `13.89%` | `2.56%` | `7.84e-20` |

### 2. Cross-Attack Agreement (`U-LiRA` vs. `Retain-Only Relearning`, Mean Across 10 Half-Splits)

| Method | Fixed-FPR Jaccard | Matched-k Jaccard | Asymmetric Containment | Disattenuated Spearman |
| :--- | :---: | :---: | :---: | :---: |
| **SCRUB** | `0.8834` | `0.9336` | `0.9531` | `1.0000` |
| **NegGrad+** | `0.9550` | `0.9577` | `0.9918` | `1.0000` |
| **Retain FT** | `0.9533` | `0.9537` | `0.9779` | `1.0000` |

### 3. Per-Record Loss Pass-Through (`loss < tau_loss_95` on `900` `D_forget` Records)

| Model | Passed Loss Check | Flagged by `U-LiRA` | Under-forgetting (`s > mu_out`) | Over-forgetting (`s < mu_out`) |
| :--- | :---: | :---: | :---: | :---: |
| `scrub_s1` / `s2` / `s3` | `897` / `897` / `896` | `184` / `182` / `136` | `182` / `177` / `133` | `2` / `5` / `3` |
| `neggrad_s1` / `s2` / `s3` | `895` / `895` / `897` | `161` / `206` / `123` | `157` / `203` / `117` | `4` / `3` / `6` |
| `retainft_s1` / `s2` / `s3` | `895` / `896` / `898` | `162` / `192` / `124` | `158` / `190` / `117` | `4` / `2` / `7` |

### 4. Isolated Backdoor Mechanism Check (`1,800` Patched Non-Truck `Unseen_ord` Images)

- `W_ctrl` (true labels): **`0.94%`** ASR
- `W_bkd_pre` (before SCRUB): **`62.61%`** ASR → `W_bkd_scrub` (after SCRUB): **`58.11%`** ASR (**92.8%** trigger survival)
