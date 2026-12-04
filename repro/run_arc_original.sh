#!/usr/bin/env bash
# Exactly the command used for the ARC reproduction (2026-12-02 20:31 -> 2026-12-03 01:57).
# Runs the Anchor Points baseline as released (buggy, read from git commit 576a134), our fixed version of
# gd_cluster_anchor_points.py (weight-alignment fix, marked # FIX), and the authors' SparseEval script; logs wall-clock time.
# Usage, from the repository root:   bash repro/run_arc_original.sh [dataset]   (default: arc)
# Needs preprocess_data/<dataset>.pt from https://huggingface.co/datasets/iridescentttt/SparseEval_preprocess_data
# On macOS run `caffeinate -is` in another terminal so the laptop does not sleep (SparseEval takes ~5.5 h on ARC).
DATASET=${1:-arc}
mkdir -p logs
ORIGINAL_AP=576a134   # last commit with the released (unfixed) Anchor Points script
for method in gd_cluster_anchor_points_original gd_cluster_anchor_points_fixed gd_cluster_mlp; do
  for k in 20 40 60 80 100; do
    start=$(date +%s)
    echo "$(date '+%F %T') START $method $DATASET $k" >> logs/${DATASET}_time.log
    case $method in
      gd_cluster_anchor_points_original)  # released version -> result_data/main_result/<ds>/anchor_points/
        python3 <(git show $ORIGINAL_AP:SparseEval/methods/gd_cluster_anchor_points.py) $DATASET $k ;;
      gd_cluster_anchor_points_fixed)     # fixed version    -> result_data/main_result/<ds>/anchor_points_fixed/
        python3 SparseEval/methods/gd_cluster_anchor_points.py $DATASET $k ;;
      *)
        python3 SparseEval/methods/$method.py $DATASET $k ;;
    esac > logs/${DATASET}_${method}_$k.log 2>&1
    end=$(date +%s)
    echo "$(date '+%F %T') END   $method $DATASET $k  $((end-start)) s" >> logs/${DATASET}_time.log
  done
done
# per-repetition timing of SparseEval from the tqdm output:
python3 repro/parse_mlp_log_times.py logs/${DATASET}_gd_cluster_mlp_{20,40,60,80,100}.log
