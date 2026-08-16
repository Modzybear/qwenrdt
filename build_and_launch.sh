#!/bin/bash
docker rm -f qwenrdt-trainer || true
docker build -t qwenrdt-training -f Dockerfile.training . > build_log.txt 2>&1
./launch_docker_training.sh