#!/usr/bin/env bash
# Matched-recipe DPD comparison on DPA_200MHz (seed 0, frame 50, frozen DGRU H8 PA).
# Identical training recipe for every backbone: batch 64, lr 1e-3, lr_schedule, 100 epochs.
set -u
cd "$(dirname "$0")"

COMMON="--step train_dpd --dataset_name DPA_200MHz --seed 0 \
  --PA_backbone dgru --PA_hidden_size 8 --PA_num_layers 1 \
  --frame_length 50 --frame_stride 1 --loss_type l2 --opt_type adamw \
  --batch_size 64 --batch_size_eval 256 --n_epochs 100 \
  --lr_schedule 1 --lr 1e-3 --lr_end 1e-6 --decay_factor 0.5 --patience 10 \
  --accelerator cuda --devices 0"

run () {
  local tag="$1"; shift
  echo "==================== RUN: $tag ===================="
  PYTHONUNBUFFERED=1 conda run --no-capture-output -n pytorch_RL python -u main.py $COMMON "$@" 2>&1 \
    | grep -E "saving best model|Training Completed|Error|Traceback" | tail -5
  echo "-------------------- DONE: $tag --------------------"
}

run "KAN_H32"  --DPD_backbone kan  --DPD_hidden_size 32
run "KAN_H16"  --DPD_backbone kan  --DPD_hidden_size 16
run "KAN_H8"   --DPD_backbone kan  --DPD_hidden_size 8
run "TCN_H32"  --DPD_backbone tcn  --DPD_hidden_size 32
run "DGRU_H8"  --DPD_backbone dgru --DPD_hidden_size 8
echo "ALL DONE"
# Companion scripts: run_kan_extension.sh (APA), run_kan_multiseed.sh (seeds 1,2),
# run_kan_sweep.sh (edge+base param sweep), run_kan_pareto_multiseed.sh (endpoint seeds),
# compute_multiseed_stats.py / compute_endpoint_stats.py (stats), count_kan_params.py.
