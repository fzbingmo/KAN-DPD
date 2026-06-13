#!/usr/bin/env bash
set +e; cd "$(dirname "$0")"
BEST="log/DPA_200MHz/train_dpd/PA_S_0_M_DGRU_H_8_F_50/best/DPD_S_0_M_KAN_H_16_F_50_P_1799.csv"
R="--step train_dpd --dataset_name DPA_200MHz --seed 0 --PA_backbone dgru --PA_hidden_size 8 --frame_length 50 --DPD_backbone kan --DPD_hidden_size 16 --kan_grid_size 5 --n_epochs 100 --eval_every 1 --batch_size 64 --lr_schedule 1 --lr 1e-3 --lr_end 1e-6 --decay_factor 0.5 --patience 10 --accelerator cuda --devices 0"
for abl in static temporal full; do
  PYTHONUNBUFFERED=1 conda run --no-capture-output -n pytorch_RL python -u main.py $R --kan_ablation $abl > /tmp/abl_$abl.log 2>&1
  cp "$BEST" "/tmp/ablation_$abl.csv"
  echo "$abl: $(tail -1 "$BEST" | awk -F, '{print "NMSE "$18" EVM "$19" ACLRavg "$22}')"
done
echo "ALL DONE (full re-run last to restore P_1799)"
