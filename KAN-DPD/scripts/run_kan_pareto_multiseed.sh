#!/usr/bin/env bash
# Multi-seed (seeds 1,2; seed 0 already done) for the two Pareto-endpoint KAN configs:
#   edge  = KAN H8 grid3 (627 params)
#   base  = KAN H128 grid5 k2 gru2 (246871 params)
# PA models for seeds 1,2 already exist on both datasets (from run_kan_multiseed.sh).
set +e
cd "$(dirname "$0")"

recipe () {  # args: dataset seed
  echo "--step train_dpd --dataset_name $1 --seed $2 \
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
    | grep -E "saving best model|Training Completed|Error|Traceback" | tail -2
  echo "-------------------- DONE: $tag --------------------"
}

for ds in DPA_200MHz APA_200MHz; do
  for s in 1 2; do
    R="$(recipe $ds $s)"
    run "${ds}_EDGE627_S${s}" $R --DPD_hidden_size 8   --kan_grid_size 3 --kan_group_size 2
    run "${ds}_BASE247k_S${s}" $R --DPD_hidden_size 128 --kan_grid_size 5 --kan_group_size 2 --kan_layers 2 --kan_hidden_group_size 4 --DPD_num_layers 2
  done
done
echo "ALL DONE"
