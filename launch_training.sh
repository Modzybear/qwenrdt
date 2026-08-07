#!/bin/bash
# Multi-GPU Launch Script utilizing accelerate/deepspeed
# Assuming 4 GPUs available in the g5.12xlarge instance

accelerate launch \
    --config_file accelerate_config.yaml \
    train_real_data.py
