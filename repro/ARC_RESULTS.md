# Reproduction results — SparseEval, Table 1, ARC

**Run:** 2026-12-02 20:31 → 2026-12-03 01:57 (Europe/Budapest), MacBook Air (Apple silicon), CPU only, torch 2.9.1.
**Code:** the authors' SparseEval script, unchanged (`gd_cluster_mlp.py`). The Anchor Points baseline `gd_cluster_anchor_points.py` carries our weight-alignment fix (3 places marked `# FIX`; results go to `anchor_points_fixed/`). The released version is in git history (commit `576a134`) and `repro/run_arc_original.sh` runs it from there.
**Data:** `preprocess_data/arc.pt` from the authors' Hugging Face dataset: 5 227 models × 1 172 items. Split: 200 test / 200 validation / 4 827 training models (seed 42).
**Runs:** 10 per (method, k), as in the released code. Values are mean ± SD over the 10 runs.
**Criterion (fixed before the runs):** |ΔMAE| ≤ 0.50 percentage points **and** |Δτ| ≤ 0.030, for each k.

![ARC reproduction](figures/arc_table1_reproduction.png)

## 1. SparseEval: reproduced (5/5 anchor counts)

| k | Paper MAE % | Ours MAE % | Δ pp | Paper τ | Ours τ | Δτ |
|---|---|---|---|---|---|---|
| 20 | 1.778 | 1.774 | −0.004 | 0.863 | 0.859 | −0.004 |
| 40 | 1.581 | 1.543 | −0.038 | 0.883 | 0.883 | 0.000 |
| 60 | 1.404 | 1.304 | −0.100 | 0.902 | 0.906 | +0.004 |
| 80 | 1.227 | 1.205 | −0.022 | 0.910 | 0.911 | +0.001 |
| 100 | 1.165 | 1.040 | −0.125 | 0.917 | 0.925 | +0.008 |

- **Largest gap:** 0.125 pp. It is 4× smaller than the tolerance, and our results are slightly *better* than the paper at every k.
- **Possible causes of the small, consistent gap:** the learning rate differs (the paper's text says 6e-4, the code uses 5e-4), and the torch/BLAS version and hardware differ. We did not test which of these causes it.
- **The SD is small (≤ 0.065 pp) because all 10 runs use the same test split.** Only network initialisation and dropout vary between runs. It measures optimisation noise, not robustness to which models end up in the test set.

## 2. Anchor Points: the released code does **not** reproduce Table 1

| k | Paper MAE % / τ | Released code | Weights fixed (ours) |
|---|---|---|---|
| 20 | 4.004 / 0.769 | 10.22 ± 2.95 / 0.661 ± 0.087 ❌ | **3.69 ± 0.35 / 0.791 ± 0.017** ✅ |
| 40 | 2.375 / 0.866 | 10.10 ± 2.54 / 0.633 ± 0.100 ❌ | 2.91 ± 0.35 / 0.831 ± 0.023 ❌ (+0.53 pp, −0.035) |
| 60 | 2.890 / 0.867 | 10.12 ± 2.49 / 0.637 ± 0.095 ❌ | **2.67 ± 0.25 / 0.840 ± 0.013** ✅ |
| 80 | 2.289 / 0.868 | 10.93 ± 3.21 / 0.649 ± 0.065 ❌ | **2.49 ± 0.22 / 0.847 ± 0.014** ✅ |
| 100 | **10.620 / 0.578** | **9.51 ± 2.44 / 0.649 ± 0.077** (range 6.05–13.27) | 2.37 ± 0.26 / 0.859 ± 0.013 ❌ |

- **The bug.** `np.unique` sorts the anchor indices, but the weights (cluster sizes) stay in cluster order, so every anchor is weighted by a different cluster's size.
  - Fixing it lowers MAE at every k (Welch t-test, p ≤ 6e-5).
  - The fix also cuts the SD by about 10×.
- **Which code produced the paper's numbers.** For k = 20, 60 and 80 the paper matches the *fixed* version within tolerance. Only k = 100 (10.620 %) looks like the *released, buggy* version: the paper value lies inside our 10-run range, though 1.1 pp from our mean.
  - Most likely the authors' Anchor Points numbers came from two code versions.
  - We saw the same pattern on GSM8K: the paper's k = 100 value is 5.295 %, we get 3.32 % fixed and 6.37 % buggy.

## 3. The paper's claim still holds, but the margin is smaller

| k | SparseEval − AP (released) | SparseEval − AP (fixed) |
|---|---|---|
| 20 | −8.45 pp | −1.92 pp |
| 40 | −8.56 pp | −1.37 pp |
| 60 | −8.82 pp | −1.37 pp |
| 80 | −9.72 pp | −1.29 pp |
| 100 | −8.47 pp | −1.33 pp |

- **SparseEval beats Anchor Points at every k against both versions** (Welch p ≤ 2e-6).
- **Against the corrected baseline, the advantage is 1.3–1.9 pp of MAE.** It is not the roughly 9.5 pp that the k = 100 column of Table 1 suggests.

## 4. Hypotheses: verdict

| # | Hypothesis | Result |
|---|---|---|
| H1 | Authors' code reproduces SparseEval Table 1 (ARC) | **Supported**, 5/5 k within tolerance |
| H2 | SparseEval MAE < Anchor Points at every k | **Supported** (p ≤ 2e-6), but the margin vs. the fixed baseline is 1.3–1.9 pp |
| H3 | MAE falls and τ rises monotonically with k | **Supported** for SparseEval. Released AP: no trend. Fixed AP: monotone. |
| H4 | Result is not tied to the single split (seed 42) | **Not tested yet.** Needs a split-seed option (not in the released code). |
| H5 | Released AP has a weight-alignment bug; fixing it lowers MAE | **Supported** (p ≤ 6e-5 at every k) |
| H6 | One SparseEval row runs on a MacBook Air overnight (< 10 h) | **Supported**: 5.36 h |

## 5. Compute time (time logging)

The wall-clock time per block comes from `logs/arc_time.log`. The time per repetition comes from the tqdm progress bars in the original logs (`repro/parse_mlp_log_times.py` → `logs/mlp_rep_times.csv`).

| Block | Wall-clock | Per run (mean, min–max) |
|---|---|---|
| Anchor Points, released (5 k × 10) | 153 s | 1.4–5.1 s |
| Anchor Points, fixed (5 k × 10) | 137 s | 0.8–4.8 s |
| SparseEval k = 20 | 3 675 s | 361 s (330–393) |
| SparseEval k = 40 | 3 543 s | 346 s (330–369) |
| SparseEval k = 60 | 3 848 s | 377 s (342–410) |
| SparseEval k = 80 | 3 952 s | 387 s (354–414) |
| SparseEval k = 100 | 4 284 s | 422 s (up to 473) |
| **SparseEval total** | **19 302 s = 5 h 22 min** | 379 s ≈ 6.3 min |

- **Phase split of one SparseEval run:** anchor refinement takes 52 % of the time (10 × 2 000 proxy epochs, ~19 s per round). The final training takes 48 %.
- **Consistency check:** the per-run times summed from the logs (5.26 h) match the wall-clock total (5.36 h). The difference is data loading and k-means.
- **Comparison with the paper:** Fig. 9 reports 69.5 s of SparseEval training on ARC, on unstated, probably GPU, hardware. Our CPU run is about 5× slower and still fits in one night.
- **Early stopping wastes most of the final training.**
  - It fired in 42 of 50 runs, but only at epoch 16 000–19 500.
  - With patience = 30 checks × 500 epochs, the best validation checkpoint was at epoch 1 000–4 500.
  - So about 87 % of the final-training epochs come after the best model.
  - A patience of 3–5 checks would likely cut the run time by about 40 % with the same result. This is a candidate ablation.

## 6. Files

- Results: `result_data/main_result/arc/{sparse_eval,anchor_points,anchor_points_fixed}/<k>/main_result.pt`
- Logs: `logs/arc_time.log`, `logs/arc_<script>_<k>.log`, `logs/mlp_rep_times.csv`, `logs/arc_summary.json`
- Figure: `repro/figures/arc_table1_reproduction.png`
