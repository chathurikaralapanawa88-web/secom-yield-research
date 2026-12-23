# Research Log

## [2026-12-20 17:18:30 -06:00] — Project initialization and environment setup
- Set up the repo, Python 3.12 venv (bypassed the Microsoft Store python alias), and editable `yieldpred` package.
- Next: download SECOM and start Task 1 EDA.

## [2026-12-20, time not recorded] — Data download and file readers
- Rewrote `scripts/download_data.py` after an empty draft, downloaded SECOM files, and wrote `read_features()` / `read_labels()` (1,567 rows, 590 sensors, 1,463 pass / 104 fail).
- Next: Task 1 EDA and baseline.

## [2026-12-21 22:03:37 -06:00] — Task 1: exploration, baseline and split preparation
- Added validation/join/sort helpers, EDA, tests, and notebook 01; 6.64% fail rate, 116 constant sensors, always-pass accuracy 0.9336 (BER 0.500). Fixed a pandas warning and histogram floor (0.8).
- Next: Task 2 chronological split and regularized logistic regression.

## [2026-12-21 22:28:57 -06:00] — Task 1 scope correction: split deferred to Task 2
- Moved the 70/30 split out of Task 1 to keep scope clean (26 tests passing).
- Next: Task 2 split and baseline model.

## [Time not recorded] — Task 2 implementation
- Added chronological split/folds, training-only preprocessing, and a 20-config logistic regression grid; fixed an import and switched solver to `"auto"`.
- Next: Task 2 test evaluation and verification.

## [2026-12-21 23:58:45 -06:00] — Task 2 final evaluation and verification
- Froze thresholds on CV; test AUC 0.529, BER 0.526 (2/26 caught, 12.8% FPR), clear overfitting vs. 1.000 train AUC (54 tests passing).
- Next: Task 3 model comparison.

## [2026-12-22 03:12:57 -06:00] — Task 3: model comparison
- Compared LR, RF, HGB, and RBF SVM; kept 5 test spikes. Best CV AUC: HGB/SVM 0.657 (SVM needed clipping at +/-5 and 10 features after failing at 0.540). Kept LR for Task 4 (74 tests passing).
- Next: Task 4 leakage checks.

## [2026-12-22 10:04:52 -06:00] — Code quality review of Tasks 1–3
- Deduplicated helpers, tightened notes, and strengthened the SVM isolation test; results unchanged (76 tests passing).
- Next: re-run Task 3 cleanly after refactor.

## [2026-12-22 10:52:50 -06:00] — Task 3 re-execution after the code review
- Re-ran notebook 03 cleanly; all metrics and LR selection matched (76 tests passing).
- Next: Task 4 leakage checks.

## [2026-12-22 11:05:52 -06:00] — Task 4 protocol
- Locked leakage checks (A time split, B random split, C1/C2a/C2b pre-split preprocessing, training-only control) across seeds 0–4 plus 20-bootstrap stability.
- Next: run Task 4 experiments.

## [2026-12-22 11:45:22 -06:00] — Task 4: data leakage and feature stability
- Test AUC: A 0.529, B 0.649, C1/C2a 0.502, C2b 0.701 (+0.181 vs. control). Top-10 sensors were unstable; fixed a pivot bug and display rounding (90 tests passing).
- Next: Task 5 Scheil simulation.

## [2026-12-22 13:55:25 -06:00] — Task 4 re-execution after code cleanup
- Re-ran notebook 04 cleanly after minor cleanup; outputs matched (90 tests passing).
- Next: Task 5 Scheil protocol.

## [2026-12-22 14:11:30 -06:00] — Task 5 protocol
- Set up 500-crystal Scheil simulation (seed 0, 4 slices, noise, +/-0.1 shifts) comparing linear interpolation vs. Scheil fit.
- Next: run Task 5 simulation.

## [2026-12-22 14:44:39 -06:00] — Task 5: Scheil simulation and yield estimation
- Scheil beat linear MAE (7.6 vs. 22.3 pp noisy nominal; 8.4 vs. 18.8 pp moved). Moving slices helped linear only via inward clipping at 0.99; kept single-start fits after multi-start checks and seeded draws consistently (105 tests passing).
- Next: Task 6 physics-informed ML.

## [2026-12-22 14:53:52 -06:00] — Task 6 protocol
- Set up 80 realistic crystals (60/20, 80% defaulted `M`) with baseline, ridge, MLPs, physics-only, and hybrid models; skipped PINN.
- Next: run Task 6 experiments.

## [2026-12-22 15:07:02 -06:00] — Task 6: Physics-informed machine learning
- Test MAE: baseline 20.6, physics-only 16.6, hybrid 20.5, MLPs/ridge 21.8–22.7 pp; gains didn't hold across other splits. Fixed kernel NaN underflow and corrected a scratch-run wording note (117 tests passing).
- Next: Task 7 write-up.

## [2026-12-22 18:04:19 -06:00] — Task 6 wording corrections
- Clarified reduction signs, alternative splits, and PINN rationale without rerunning.
- Next: finalize Task 6 sign-off.

## [2026-12-22 18:09:03 -06:00] — Task 6 completed
- Confirmed 117 passing tests and identical outputs across clean runs.
- Next: draft Task 7 write-up and talk slides.

## [2026-12-23 02:22:15 -06:00] — Task 7
 - completed notebook and readme file
 - create a presentation
 