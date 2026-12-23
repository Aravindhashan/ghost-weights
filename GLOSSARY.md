# Ghost Weights (v1)

Controlled post-only empirical study on public CIFAR-10 with DAWNBench ResNet-9 measuring cross-attack agreement and per-record loss pass-through after approximate machine unlearning.

## Data Splits & Controls

**D_retain**:
The 12,000 clean, class-balanced CIFAR-10 training records used to train every model.
_Avoid_: Retain set, clean train split

**Pool**:
The 1,800-record class-balanced set (1,400 ordinary + 400 mislabeled) formed before splitting 50/50 into `D_forget` and `Twins`.
_Avoid_: Shadow pool, candidate pool

**D_forget**:
The 900-record target deletion set (700 ordinary + 200 mislabeled) included in `W_baseline` and targeted for removal by unlearning.
_Avoid_: Forget set, deletion batch

**Twins**:
The 900-record matched false-alarm control (700 ordinary + 200 mislabeled) drawn from the same Pool as `D_forget` but never seen by target models.
_Avoid_: Control set, non-member set

**Unseen**:
The 2,500-record held-out split (2,000 ordinary + 500 wrong-labeled) used to calibrate per-record loss thresholds and evaluate clean test accuracy (ordinary only).
_Avoid_: Test set, validation set

**Backdoor**:
The 100 patched non-truck images used in an isolated mechanism check to test whether a corner trigger survives approximate unlearning.
_Avoid_: Trigger set, poisoned split

## Models & Checkpoints

**W_baseline**:
The pre-unlearning target model trained on `D_retain` plus `D_forget`.
_Avoid_: Original model, un-unlearned model

**W_gold**:
The full-retrained reference model trained from scratch on `D_retain` only.
_Avoid_: Oracle model, retrained model

**W_scrub**:
The post-unlearning target model produced by applying SCRUB to `W_baseline`.
_Avoid_: Unlearned model

**W_ctrl**:
The isolated backdoor control model trained on `D_retain` plus the 100 patched `Backdoor` images carrying their true labels.
_Avoid_: Clean backdoor control

**W_bkd_pre**:
The isolated pre-unlearning backdoored model trained on `D_retain` plus the 100 patched `Backdoor` images relabeled to `truck`.
_Avoid_: Poisoned model

**Excluded Pilot Seed**:
The reserved seed (`pilot_seed=0`) used exclusively for anti-leakage hyperparameter tuning and never included in reported `N=16` or `N=64` results.
_Avoid_: Tuning seed, seed 0

## Scoring, Audits & Calibration

**Logit Margin**:
The per-record score `z_y - logsumexp(z_{c != y})` averaged across 10 deterministic views (2 flips × 5 positions).
_Avoid_: Confidence, logit score

**U-LiRA**:
The black-box post-only likelihood ratio membership audit computed from output logit margins.
_Avoid_: LiRA, black-box attack

**Retain-Only Relearning**:
The white-box post-only audit that fine-tunes a target model on `D_retain` to test whether suppressed memorization snaps back.
_Avoid_: Relearning attack, fine-tuning attack

**Dual Nulls**:
The two reference non-member distributions: post-SCRUB shadows (primary null for record-level agreement) and pre-SCRUB shadows (secondary null against `W_gold`).
_Avoid_: Null distributions

**LOPO-CV**:
Leave-one-pair-out cross-validation across `N/2` complementary shadow pairs to calibrate per-stratum 5% and 1% FPR thresholds.
_Avoid_: Cross-validation

**Under-forgetting**:
A flagged record whose audit score exceeds the non-member null mean (`s > mu_out`), indicating residual positive memorization.
_Avoid_: Positive leak

**Over-forgetting**:
A flagged record whose audit score falls below the non-member null mean (`s < mu_out`), indicating excessive suppression relative to `W_gold`.
_Avoid_: Negative leak, Streisand effect

**Per-Record Loss Pass-Through**:
Deleted records that pass the per-record loss check (`mean CE < tau_loss`) yet are still flagged by `U-LiRA`.
_Avoid_: Stealth leakage

**Pilot Gates**:
The five pre-registered pass/fail checks (Smoke, Null, Power, Relearning, Backdoor) required at `N=16, S=1` before scaling to `N=64, S=3`.
_Avoid_: Sanity checks

**Attack Success Rate (ASR)**:
The fraction of the 1,800 patched non-truck `Unseen_ord` images classified as `truck` (class 9), measuring trigger generalization rather than training memorization.
_Avoid_: Trigger accuracy, backdoor train accuracy
