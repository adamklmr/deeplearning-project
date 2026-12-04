# Reproduction plan — SparseEval, Table 1 (pre-registered)

> Written **before** the SparseEval runs. The Anchor Points runs (seconds each) and one SparseEval timing pilot were used only to estimate time and to locate bugs. The ARC target and criterion were fixed before the ARC run started (2026-12-02 20:31); see the update note below.

> **Update (2026-12-02, about 20:10, before any ARC run):** we moved the reproduction target from GSM8K to **ARC**, because ARC is where Table 1 has the largest values. The criterion (±0.50 pp MAE, ±0.030 τ, all 5 k) and the hypotheses are unchanged and apply to ARC. ARC targets from Table 1: SparseEval 1.778/.863, 1.581/.883, 1.404/.902, 1.227/.910, 1.165/.917; Anchor Points 4.004/.769, 2.375/.866, 2.890/.867, 2.289/.868, 10.620/.578 (k = 20…100). ARC data: 5 227 models × 1 172 items, split into 200 test / 200 valid / 4 827 train. **Results: `repro/ARC_RESULTS.md`.**

**Paper:** Zhang et al., *SparseEval: Efficient Evaluation of Large Language Models by Sparse Optimization*, ICLR 2026 — arXiv 2602.07909
**Original code:** https://github.com/taolinzhang/SparseEval · **Data:** https://huggingface.co/datasets/iridescentttt/SparseEval_preprocess_data
**Our code:** `repro/` in this repository (the original `SparseEval/methods/*.py` files are not changed, except the weight-alignment fix in `gd_cluster_anchor_points.py`, marked `# FIX`; the released version is in git commit `576a134`)

---

## 1. Reproduction target (slide "Our reproduction target")

**Claim we test.** Table 1, p. 7: on ARC, SparseEval (an MLP over k anchor items) predicts a model's full-benchmark accuracy with an MAE of 1.778 % → 1.165 % and a Kendall's τ of 0.863 → 0.917 for k = 20 → 100. This is better than Anchor Points (4.004 % → 10.620 %).

*Originally pre-registered on GSM8K (SparseEval 3.305 % → 1.619 %, τ 0.872 → 0.936); switched to ARC before any ARC run, with the criterion unchanged (see the update note).*

**What we measure.**
- MAE (%) between predicted and true mean accuracy on the 200 held-out test models (lower is better).
- Kendall's τ between predicted and true model rankings on the same models (higher is better).
- Data split as in the paper: 200 test, 200 validation, and the remaining 4 827 of the 5 227 ARC models for training.

| k | 20 | 40 | 60 | 80 | 100 |
|---|---|---|---|---|---|
| Paper SparseEval MAE % / τ | 1.778 / .863 | 1.581 / .883 | 1.404 / .902 | 1.227 / .910 | 1.165 / .917 |
| Paper Anchor Points MAE % / τ | 4.004 / .769 | 2.375 / .866 | 2.890 / .867 | 2.289 / .868 | 10.620 / .578 |

**Success criterion (fixed in advance).** For **every** k, we compare our mean over 10 runs with the paper:

- |MAE_ours − MAE_paper| ≤ **0.50 percentage points**, and
- |τ_ours − τ_paper| ≤ **0.030**.

"Reproduced" means 5/5 anchor counts pass. 3–4/5 means "partly reproduced". ≤ 2/5 means "not reproduced".

**Why this tolerance.**
1. **Size of the test set.** It has only 200 models, so a single split carries sampling noise. The Anchor Points baseline with resampled splits already shows a spread of 0.2–0.4 pp (SD) in MAE and about 0.01 in τ (see §6). ±0.5 pp is roughly 2 SD, which corresponds to a 95 % band.
2. **The paper's own margin.** The paper claims SparseEval beats the best baseline by about 1–2 pp of MAE and 0.03–0.1 of τ. A tolerance smaller than that effect keeps the claim testable.
3. **Known limitation.** Differences smaller than the tolerance cannot be confirmed with this criterion. An example is the gain from anchor refinement over k-means initialisation in Table 2, which is 0.01–0.24 pp. We state this up front.

## 2. Hypotheses

| # | Hypothesis | Test | Decision rule |
|---|---|---|---|
| **H1** (main) | The authors' code, data and protocol, run on our hardware, reproduce the SparseEval ARC row of Table 1 (originally GSM8K, see the update note). | 10 runs per k, authors' scripts unchanged | Criterion in §1 for 5/5 k |
| **H2** (paper's claim) | SparseEval has a lower MAE than Anchor Points at every k. | Welch t-test, per k | p < 0.05 and lower mean at 5/5 k |
| **H3** (trend) | MAE falls and τ rises monotonically as k grows. | Means over k | Monotone across 20 → 100 (ties allowed within 1 SD) |
| **H4** (split robustness) | The paper's numbers are not tied to one lucky split (seed 42). | Rerun with split seed 42 + rep (needs a split-seed option; not part of the released code) | Paper value lies inside our mean ± 2 SD |
| **H5** (baseline faithfulness) | The public Anchor Points script contains a bug: weights are not aligned with the anchors. Fixing it lowers MAE and removes the jump at k = 100. | Released `gd_cluster_anchor_points.py` (commit `576a134`) vs. our fixed version (`# FIX`), 10 runs each | Welch p < 0.05 at every k |
| **H6** (compute) | One SparseEval row (5 k × 10 runs) runs on a MacBook Air CPU in one night (< 10 h). | Wall-clock time logged per run | Sum of `t_total_s` < 10 h |

## 3. Scope: what we changed from the paper, and why

| Aspect | Paper | Ours | Why |
|---|---|---|---|
| Datasets | ARC, GSM8K, HellaSwag, MMLU, TruthfulQA, Winogrande | **ARC** (others possible with `bash repro/run_arc_original.sh <dataset>`) | Full table ≈ 30–40 h on a laptop CPU (§5) |
| Methods | Anchor Points, gp-IRT, TailoredBench, SparseEval | Anchor Points, SparseEval | The repo has no gp-IRT or TailoredBench code |
| Learning rate | 6e-4 (§5.1 text) | 5e-4 (as in the released code) | We run the code as released. We note the mismatch. |
| Runs / seeds | Not stated; the code makes 10 runs with fixed split seed 42 | Same; a resplit protocol (H4) is planned but not implemented | The 10 original runs differ only in MLP init and dropout, not in the data split |
| Hardware | Not stated (code assumes CUDA) | Apple-silicon MacBook Air, CPU only (no CUDA, MPS not used by the code) | Feasibility is part of the task |

*Expected effect:* none on the numbers, because we use the same code, data and seeds. Floating-point differences between CPU and GPU may move single runs by about 0.01 pp.

## 4. Experimental setup

| Setting | Value | Same as paper? |
|---|---|---|
| Data | `preprocess_data/arc.pt`: 5 227 models × 1 172 items, 0/1 correctness | yes (authors' file) |
| Split | Permutation with seed 42 → 200 test / 200 valid / 4 827 train | yes |
| Model | MLP k → 128 → 64 → 32 → 1, GELU, dropout 0.1, sigmoid (≈ 13 k parameters at k = 100) | yes ("4-layer MLP") |
| Anchor init | k-means on item vectors (ARC), random for MMLU/Winogrande | yes |
| Refinement | 10 swaps; proxy MLP 2 000 epochs each; AIS = mean \|∂L/∂x\|, CIS = \|(S−0.5)ᵀe\| | yes |
| Optimiser | Adam, lr 5e-4, full batch, MSE, ≤ 20 000 epochs, validation every 500 epochs, patience 30 | lr: **no** (paper says 6e-4) |
| Runs | 10 per (method, k) | code: yes / paper: not stated |
| Hardware | MacBook Air (arm64), CPU | not stated |

## 5. Can we run it on our own machine? (H6)

Measured on the MacBook Air (Linux VM on the same Apple-silicon CPU, 4 cores, torch 2.5.1 CPU) and cross-checked on a 2-core x86 cloud CPU. The pilot rows (load, one epoch, one run) were measured on GSM8K, the original target, before the switch to ARC:

| Step | Time |
|---|---|
| Load data file + item vectors | ~2 s |
| Anchor Points, one run (k-means + weighted mean) | 0.4–4 s |
| One MLP epoch (6 302 × k, full batch) | ~17 ms |
| SparseEval refinement (10 × 2 000 proxy epochs) | ~30–45 s per round → **~5–7 min** |
| SparseEval final training (≤ 20 000 epochs, early stopping) | **≤ 6 min** |
| **One SparseEval run (measured, k = 20)** | **604 s ≈ 10 min** (2-core CPU); refinement ~45 s/round on that CPU |
| ARC row: 5 k × 10 runs, estimate | ~8–9 h (≈ 4 800 training models instead of 6 302 → 15–16.5 ms/epoch in the Mac VM → ~10–11 min per run) |
| **ARC row: 5 k × 10 runs, measured** | **19 302 s ≈ 5 h 22 min** (native macOS; 3 543–4 284 s per k, mean 379 s per run) |
| All 6 datasets × 5 k × 10 runs | ~30–40 h (more for MMLU: 14 k items, so k-means is slower) |

Conclusion: the run is **feasible on the laptop**. There is no GPU and memory is not a bottleneck (the data is about 35 MB per dataset). Wall-clock time is the only cost. Native macOS with all cores should be faster than the 4-core VM. For comparison, the paper's Fig. 9 reports 45–77 s of SparseEval training per dataset on its (unstated) hardware.

**Determinism check.** Our first SparseEval run (GSM8K, k = 20, run 0) gave MAE 2.9844 % and τ 0.888177. This is **bit-identical** to the run the team made earlier on the Mac, and it came from a different CPU architecture (x86 vs. arm64). Anchor Points runs are also identical. Consequence: the three team members can split the anchor counts between their laptops, which cuts a Table 1 row to about a third of the time. Each k must run in one process from run 0, because run r's random state depends on runs 0…r−1.

**Early stopping fires late.** Patience is 30 validation checks × 500 epochs = 15 000 epochs without improvement. On ARC it fired in 42 of 50 runs, but only at epoch 16 000–19 500. The best checkpoint was at epoch 1 000–4 500, so about 87 % of the final-training epochs come after the best model. This is a candidate for an ablation (patience vs. MAE vs. time).

ARC timing is logged in `logs/arc_time.log` (wall-clock per block) and `logs/mlp_rep_times.csv` (per repetition: refinement, final training, early-stopping epoch).

## 6. Findings so far (for "Explaining the gap")

0. **First SparseEval data point:** GSM8K, k = 20, run 0: 2.984 % / 0.888 vs. paper 3.305 % / 0.872. The gap is −0.32 pp / +0.016, within tolerance, but this is one run of ten.

1. **Bug in the Anchor Points baseline** (`gd_cluster_anchor_points.py`). `np.unique` sorts the anchor indices, but `weights = np.bincount(labels)` stays in cluster order, so each anchor gets another cluster's weight.
   - Our GSM8K runs (10 runs per k) reproduce the user's earlier Mac run exactly (6.208 / 8.851 / 10.452 %).

   | k | 20 | 40 | 60 | 80 | 100 |
   |---|---|---|---|---|---|
   | Original code, MAE % | 7.71 ± 2.09 | 6.84 ± 1.92 | 6.23 ± 1.08 | 5.97 ± 0.84 | 6.37 ± 1.35 |
   | Weights aligned (ours), MAE % | 4.61 ± 0.32 | 3.92 ± 0.38 | 3.57 ± 0.32 | 3.28 ± 0.21 | 3.13 ± 0.22 |
   | Paper, MAE % | 4.433 | 3.756 | 3.631 | 2.778 | **5.295** |

   - The difference is significant at every k (Welch p ≤ 1e-3).
   - The paper's k = 20–60 **MAE** values match the **fixed** version within tolerance (k = 80 is just outside at +0.50 pp; τ is lower for k ≥ 60). The k = 100 jump (also ARC 10.62 %, MMLU 7.89 %) looks like the misaligned weights.
   - So the released baseline is not the one behind most of Table 1.
2. **Protocol inconsistency.** Anchor Points resplits the data every run (seed 42 + rep). SparseEval keeps split seed 42 for all 10 runs, so its run-to-run SD reflects only optimisation noise. This is why we add H4.
3. **Mild test leakage.** The k-means item vectors (`normalized_vectors`) are built from **all** models, test models included. Anchor initialisation therefore sees test-model responses. Labels are not used, so the effect is expected to be small. A possible ablation is to recompute the vectors on the training models only.
4. **Model selection on the test set is not happening.** The test metrics are taken at the epoch picked on the validation set, which is correct.
5. **Learning rate in the text (6e-4) ≠ code (5e-4).** Not ablated in the reproduction.

## 7. Components worth ablating (for the team project)

- **MLP vs. linear head** (`gd_cluster_linear.py`, Fig. 4) — how much of the gain comes from non-linearity?
- **Refinement steps R ∈ {0, 5, 10, 20}** — does refinement help beyond its 0.1–0.2 pp, which is inside our noise band?
- **Swap criteria: AIS/CIS vs. random swap** — is the gain from the scores or just from extra training?
- **k-means vectors from training models only** — size of the leakage effect.
- **Number of training models (20–100 %)** — Fig. 5, data efficiency.

## 8. How to run

```bash
# macOS / Linux, from the repository root
pip install -r repro/requirements.txt
# download arc.pt into preprocess_data/ from
# https://huggingface.co/datasets/iridescentttt/SparseEval_preprocess_data
bash repro/run_arc_original.sh arc      # Anchor Points (original + fixed) and SparseEval, 10 runs each, ~5.5 h
python3 SparseEval/stat/stat.py          # SparseEval results (authors' script)
```

The run script calls the authors' SparseEval script unchanged, the released Anchor Points script from git commit `576a134`, and our fixed `gd_cluster_anchor_points.py`. It writes the wall-clock time per block to `logs/arc_time.log` and the time per repetition to `logs/mlp_rep_times.csv`. The original scripts resume on their own: a stopped (method, k) continues up to 10 runs. Results are in `repro/ARC_RESULTS.md`.
