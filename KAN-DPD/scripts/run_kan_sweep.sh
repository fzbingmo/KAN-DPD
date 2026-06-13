#!/usr/bin/env bash
# Bidirectional KAN-DPD parameter sweep (seed 0, frozen DGRU H8 PA, matched recipe):
#   Edge (<=500 params, edge/low-resource) and Base-station (large, max performance).
set +e
cd "$(dirname "$0")"

recipe () {  # arg: dataset
  echo "--step train_dpd --dataset_name $1 --seed 0 \
  --PA_backbone dgru --PA_hidden_size 8 --PA_num_layers 1 \
  --frame_length 50 --frame_stride 1 --loss_type l2 --opt_type adamw \
  --batch_size 64 --batch_size_eval 256 --n_epochs 100 \
  --lr_schedule 1 --lr 1e-3 --lr_end 1e-6 --decay_factor 0.5 --patience 10 \
  --accelerator cuda --devices 0 --DPD_backbone kan"
}

run () {
  local tag="$1"; shift
  echo "==================== RUN: $tag ===================="
  PYTHONUNBUFFERED=1 conda run --no-capture-output -n pytorch_RL python -u main.py "$@" 2>&1 \
    | grep -E "saving best model|Training Completed|Number of DPD|Error|Traceback" | tail -3
  echo "-------------------- DONE: $tag --------------------"
}

for ds in DPA_200MHz APA_200MHz; do
  R="$(recipe $ds)"
  echo "######## $ds : EDGE (low-param) ########"
  run "${ds}_EDGE_H4_g3"  $R --DPD_hidden_size 4 --kan_grid_size 3 --kan_group_size 2
  run "${ds}_EDGE_H5_g5"  $R --DPD_hidden_size 5 --kan_grid_size 5 --kan_group_size 2
  run "${ds}_EDGE_H6_g5"  $R --DPD_hidden_size 6 --kan_grid_size 5 --kan_group_size 2

  echo "######## $ds : BASE-STATION (high-param) ########"
  run "${ds}_BASE_H64"          $R --DPD_hidden_size 64  --kan_grid_size 5 --kan_group_size 2 --kan_layers 1 --DPD_num_layers 1
  run "${ds}_BASE_H128"         $R --DPD_hidden_size 128 --kan_grid_size 5 --kan_group_size 2 --kan_layers 1 --DPD_num_layers 1
  run "${ds}_BASE_H128_k2_g2"   $R --DPD_hidden_size 128 --kan_grid_size 5 --kan_group_size 2 --kan_layers 2 --kan_hidden_group_size 4 --DPD_num_layers 2
done
echo "ALL DONE"
