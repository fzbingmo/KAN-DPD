#!/usr/bin/env bash
# Multi-seed validation on DPA_200MHz and APA_200MHz, seeds 1 and 2 (seed 0 already done).
# For each (dataset, seed): train a fresh DGRU H8 PA, then 5 DPD models under the matched recipe.
set +e
cd "$(dirname "$0")"

base_recipe () {  # args: step dataset seed
  echo "--step $1 --dataset_name $2 --seed $3 \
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
    | grep -E "saving best model|Training Completed|Error|Traceback" | tail -3
  echo "-------------------- DONE: $tag --------------------"
}

for ds in DPA_200MHz APA_200MHz; do
  for s in 1 2; do
    echo "######## $ds seed $s : PA ########"
    run "${ds}_PA_S${s}" $(base_recipe train_pa $ds $s)
    R="$(base_recipe train_dpd $ds $s)"
    run "${ds}_KAN_H8_S${s}"  $R --DPD_backbone kan  --DPD_hidden_size 8
    run "${ds}_KAN_H16_S${s}" $R --DPD_backbone kan  --DPD_hidden_size 16
    run "${ds}_KAN_H32_S${s}" $R --DPD_backbone kan  --DPD_hidden_size 32
    run "${ds}_TCN_H32_S${s}" $R --DPD_backbone tcn  --DPD_hidden_size 32
    run "${ds}_DGRU_H8_S${s}" $R --DPD_backbone dgru --DPD_hidden_size 8
  done
done
echo "ALL DONE"
