#!/bin/bash

echo "Killing any rogue python processes..."
pkill -f "train_agentic" || true

echo "Building NVIDIA PyTorch Training Container..."
# Build the container using the Dockerfile we just created
sudo docker build -t qwenrdt-training -f Dockerfile.training .

echo "Launching DeepSpeed ZeRO-3 on 8x A100 GPUs inside Docker..."
# We map the current directory into the container's /workspace
# We pass --gpus all to give the container access to the NVLink bridge
# We run accelerate launch directly inside the container

sudo docker run --rm -d \
    --gpus all \
    --shm-size=64g \
    -v $(pwd):/workspace \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -w /workspace \
    --name qwenrdt-trainer \
    qwenrdt-training \
    bash -c "accelerate launch --config_file accelerate_config.yaml train_agentic_accelerate.py > docker_training.log 2>&1"

echo "Launched! Run: tail -f docker_training.log"
echo "To view container status, run: sudo docker logs -f qwenrdt-trainer"