#!/bin/bash

export NVIDIA_VISIBLE_DEVICES=1
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=20
python /home/Disha/softwares/mace/mace/cli/run_train.py \
    --name="Train_new_7_64" \
    --train_file="Training_structures.xyz" \
    --valid_file="Validation_structues.xyz" \
    --test_file="Test_structures.xyz" \
    --E0s="average" \
    --model="MACE" \
    --num_interactions=2 \
    --num_channels=64 \
    --max_L=0 \
    --correlation=3 \
    --r_max=6.0 \
    --forces_weight=100 \
    --energy_weight=10 \
    --energy_key="energy" \
    --forces_key="forces" \
    --batch_size=3 \
    --valid_batch_size=3 \
    --max_num_epochs=600 \
    --start_swa=300 \
    --scheduler_patience=10 \
    --patience=10 \
    --eval_interval=5 \
    --ema \
    --swa \
    --error_table='PerAtomMAE' \
    --default_dtype="float64"\
    --device=cuda \
    --seed=1234 \
    --restart_latest \
    --save_cpu \

