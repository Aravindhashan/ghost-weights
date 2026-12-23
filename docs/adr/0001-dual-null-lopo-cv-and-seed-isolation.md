# Dual-Null LOPO-CV, Excluded Pilot Seed, and BN-Frozen Unlearning

We isolate `pilot_seed=0` exclusively for hyperparameter tuning against `W_gold` utility and forget accuracy (never attack scores), freeze `BatchNorm2d` running statistics during forget gradient ascent in SCRUB and NegGrad+, and calibrate U-LiRA and Retain-Only Relearning via leave-one-pair-out cross-validation (LOPO-CV) over `N/2` complementary shadow pairs using post-unlearning `OUT` shadows as the primary null and pre-unlearning `OUT` shadows as the secondary null.

## Consequences

- `pilot_seed=0` checkpoints and logs must never be mixed into `debug_seed=100` (`N=16, S=1`) or `final_seeds=[1, 2, 3]` (`N=64, S=3`).
- Every post-unlearning shadow is relearned once on `D_retain` (with transient weights deleted immediately after `.npy` margin extraction) so `copy_A` and `copy_B` of each audited target can be calibrated symmetrically across 10 balanced half-splits.
