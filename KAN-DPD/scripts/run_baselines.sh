#!/usr/bin/env bash
# Peer-reviewed baseline comparison on DPA_200MHz and APA_200MHz (matched recipe).
# Each baseline traces to a published paper; run under identical protocol vs KAN.
# Pass seeds as args, e.g.:  bash run_baselines.sh 0     or    bash run_baselines.sh 1 2
set +e
cd "$(dirname "$0")"
SEEDS="${*:-0}"

recipe () {  # dataset seed
  echo "--step train_dpd --dataset_name $1 --seed $2 \
  --PA_backbone dgru --PA_hidden_size 8 --PA_num_layers 1 \
  --frame_length 50 --frame_stride 1 --loss_type l2 --opt_type adamw \
  --batch_size 64 --batch_size_eval 256 --n_epochs 100 \
  --lr_schedule 1 --lr 1e-3 --lr_end 1e-6 --decay_factor 0.5 --patience 10 \
  --accelerator cuda --devices 0"
}
run () { local tag="$1"; shift
  echo "==================== RUN: $tag ===================="
  PYTHONUNBUFFERED=1 conda run --no-capture-output -n pytorch_RL python -u main.py "$@" 2>&1 \
    | grep -E "saving best model|Training Completed|Error|Traceback" | tail -2
  echo "-------------------- DONE: $tag --------------------"
}

for ds in DPA_200MHz APA_200MHz; do
  for s in $SEEDS; do
    R="$(recipe $ds $s)"
    run "${ds}_GMP_S$s"     $R --DPD_backbone gmp      --DPD_hidden_size 16
    run "${ds}_RVTDCNN_S$s" $R --DPD_backbone rvtdcnn  --DPD_hidden_size 16
    run "${ds}_GRU_S$s"     $R --DPD_backbone gru      --DPD_hidden_size 16
    run "${ds}_LSTM_S$s"    $R --DPD_backbone lstm     --DPD_hidden_size 16
    run "${ds}_VDLSTM_S$s"  $R --DPD_backbone vdlstm   --DPD_hidden_size 16
    run "${ds}_PGJANET_S$s" $R --DPD_backbone pgjanet  --DPD_hidden_size 16
    run "${ds}_DVRJANET_S$s" $R --DPD_backbone dvrjanet --DPD_hidden_size 16
    run "${ds}_BOJANET_S$s" $R --DPD_backbone bojanet  --DPD_hidden_size 16
  done
done
echo "ALL DONE"
