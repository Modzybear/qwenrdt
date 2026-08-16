#!/bin/bash

echo "Killing old python training loops..."
pkill -f "train_agentic" || true

echo "Launching Hugging Face Accelerate Multi-GPU Run..."
nohup ./venv/bin/accelerate launch --config_file accelerate_config.yaml train_agentic_accelerate.py > accelerate_training.log 2>&1 &
echo $! > accelerate_training.pid

echo "Launched! Run: tail -f accelerate_training.log"