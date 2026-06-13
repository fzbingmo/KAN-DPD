#!/usr/bin/env bash
# Extension experiments:
#   A) Train a frozen DGRU PA surrogate on APA_200MHz (shared for all APA DPDs).
#   B) Matched-recipe DPD comparison on APA_200MHz (KAN H8/16/32, TCN, DGRU).
#   C) Multi-seed KAN-DPD on DPA_200MHz (seeds 1,2) for H8 and H16.
set +e
cd "$(dirname "$0")"

PA_RECIPE_APA="--step train_pa --dataset_name APA_200MHz --seed 0 \
  --PA_backbone dgru --PA_hidden_size 8 --PA_num_layers 1 \
  --frame_length 50 --frame_stride 1 --loss_type l2 --opt_type adamw \
  --batch_size 64 --batch_size_eval 256 --n_epochs 100 \
  --lr_schedule 1 --lr 1e-3 --lr_end 1e-6 --decay_factor 0.5 --patience 10 \
  --accelerator cuda --devices 0"

dpd_recipe () {  # args: dataset seed
  echo "--step train_dpd --dataset_name $1 --seed $2 \
  --PA_backbone dgru --PA_hidden_size 8 --PA_num_layers 1 \
  --frame_length 50 --frame_stride 1 --loss_type l2 --opt_type adamw \
  --batch_size 64 --batch_size_eval 256 --n_epochs 100 \
  --lr_schedule 1 --lr 1e-3 --lr_end 1e-6 --decay_factor 0.5 --patience 10 \
  --accelerator cuda --devices 0"
}

run () {
  local tag="$1"; shift
  echo "==================== RUN: $tag ===================="
  PYTHONUNBUFFERED=1 conda run --no-capture-output -n pytorch_RL python -u main.py "$@" 2>&1 \
    | grep -E "saving best model|Training Completed|Number of .* Parameters|Error|Traceback" | tail -4
  echo "-------------------- DONE: $tag --------------------"
}

echo "######## A) APA_200MHz PA model ########"
run "APA_PA_DGRU_H8" $PA_RECIPE_APA

echo "######## B) APA_200MHz DPD comparison ########"
R="$(dpd_recipe APA_200MHz 0)"
run "APA_KAN_H32" $R --DPD_backbone kan  --DPD_hidden_size 32
run "APA_KAN_H16" $R --DPD_backbone kan  --DPD_hidden_size 16
run "APA_KAN_H8"  $R --DPD_backbone kan  --DPD_hidden_size 8
run "APA_TCN_H32" $R --DPD_backbone tcn  --DPD_hidden_size 32
run "APA_DGRU_H8" $R --DPD_backbone dgru --DPD_hidden_size 8

echo "ALL DONE"
