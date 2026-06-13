#!/usr/bin/env bash
# Fast comprehensive baseline completion (DVR/BO-JANET dropped: impractically slow
# long-segment eval; their published level ~-37..-40 dB is also beaten by KAN).
# Kept published baselines: GMP, RVTDCNN, GRU, LSTM, VDLSTM, PG-JANET (+ DGRU, TCN done).
set +e
cd "$(dirname "$0")"

rcp () {  # dataset seed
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
    | grep -E "saving best model|Training Completed|Error|Traceback" | tail -1
  echo "-------------------- DONE: $tag --------------------"
}

# A) APA seed 0 (6 well-behaved published baselines)
R="$(rcp APA_200MHz 0)"
run "APA_GMP_S0"     $R --DPD_backbone gmp     --DPD_hidden_size 16 --eval_every 1
run "APA_RVTDCNN_S0" $R --DPD_backbone rvtdcnn --DPD_hidden_size 16 --eval_every 1
run "APA_GRU_S0"     $R --DPD_backbone gru     --DPD_hidden_size 16 --eval_every 1
run "APA_LSTM_S0"    $R --DPD_backbone lstm    --DPD_hidden_size 16 --eval_every 1
run "APA_VDLSTM_S0"  $R --DPD_backbone vdlstm  --DPD_hidden_size 16 --eval_every 1
run "APA_PGJANET_S0" $R --DPD_backbone pgjanet --DPD_hidden_size 16 --eval_every 5

# B) Multi-seed key baselines (GRU, PG-JANET), seeds 1,2, both datasets
for ds in DPA_200MHz APA_200MHz; do
  for s in 1 2; do
    R="$(rcp $ds $s)"
    run "${ds}_GRU_S${s}"     $R --DPD_backbone gru     --DPD_hidden_size 16 --eval_every 1
    run "${ds}_PGJANET_S${s}" $R --DPD_backbone pgjanet --DPD_hidden_size 16 --eval_every 5
  done
done
echo "ALL DONE"
