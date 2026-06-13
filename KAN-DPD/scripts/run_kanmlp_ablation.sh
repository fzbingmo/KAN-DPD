#!/usr/bin/env bash
set +e; cd "$(dirname "$0")"
BESTDIR="log/DPA_200MHz/train_dpd/PA_S_0_M_DGRU_H_8_F_50/best"
R="--step train_dpd --dataset_name DPA_200MHz --seed 0 --PA_backbone dgru --PA_hidden_size 8 --frame_length 50 --DPD_backbone kan --DPD_hidden_size 16 --kan_grid_size 5 --n_epochs 100 --eval_every 1 --batch_size 64 --lr_schedule 1 --lr 1e-3 --lr_end 1e-6 --decay_factor 0.5 --patience 10 --accelerator cuda --devices 0"
runcap () {  # tag, extra-args
  local tag="$1"; shift
  PYTHONUNBUFFERED=1 conda run --no-capture-output -n pytorch_RL python -u main.py $R "$@" > /tmp/kanmlp_$tag.log 2>&1
  newest=$(ls -t "$BESTDIR"/DPD_S_0_M_KAN_H_16_F_50_P_*.csv 2>/dev/null | head -1)
  cp "$newest" "ablation_out/$tag.csv"
  echo "$tag: $(tail -1 ablation_out/$tag.csv | awk -F, '{print "P="$6" NMSE="$18" EVM="$19" ACLRavg="$22}')"
}
runcap temporal   --kan_ablation temporal --kan_static_type kan
runcap static_kan --kan_ablation static   --kan_static_type kan
runcap static_mlp --kan_ablation static   --kan_static_type mlp
runcap full_kan   --kan_ablation full      --kan_static_type kan
runcap full_mlp   --kan_ablation full      --kan_static_type mlp
echo "ALL DONE"
