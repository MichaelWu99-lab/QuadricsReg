# Changelog

## 2026-11-29 — Jacobian Fix for GTSAM Custom Factors (`8da2015`)

- Fixed five analytical right-perturbation (`Pose3.retract`) Jacobian expressions in [`src/quadarics_transformation_estimation_utils.py`](src/quadarics_transformation_estimation_utils.py):
  - `Quadrics2QuadricsFactor`
  - `Ground2GroundFactor`
  - `Points2LineFactor`
  - `Points2PlaneFactor`
  - `Points2PointsFactor`
- Specifically, corrected the missing body-frame rotation factor `R` on right-perturbation translation derivatives and the transpose order on the degeneracy projection `diag(It) @ A` (verified against GTSAM numerical differentiation to `< 6e-9` max absolute error across all factor types).
- Re-verified all three `demo.py` registration examples (`VLP-64`, `Avia ↔ VLP-16`, and `Mid-360`), which converge cleanly in 3–5 Levenberg–Marquardt iterations.
- **Note for reproducibility:** Earlier benchmark logs produced prior to `8da2015` used the previous Jacobian implementation; when comparing against this codebase, use `8da2015` or later.
