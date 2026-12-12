#!/usr/bin/env bash
set -euo pipefail

# Master-node launcher for 2x RTX 3050 6GB Reality Check (1 Gbps Ethernet)
MASTER_IP="192.168.8.218"
WORKER_HOST="cluster@worker"
IFACE="enp3s0"
PORT="29500"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mkdir -p "$REPO_DIR/results/logs"
LOG_FILE="$REPO_DIR/results/logs/reality_check_$(date +%Y%m%d_%H%M%S).log"

export NCCL_SOCKET_IFNAME="$IFACE"
export GLOO_SOCKET_IFNAME="$IFACE"
export NCCL_DEBUG=WARN

echo "============================================================" | tee -a "$LOG_FILE"
echo "1) Running 1-Node Baseline (K=4) on Master ($MASTER_IP)" | tee -a "$LOG_FILE"
echo "============================================================" | tee -a "$LOG_FILE"
python3 "$REPO_DIR/src/reality_check.py" --single-only --out-csv "$REPO_DIR/results/reality_check_summary.csv" 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "============================================================" | tee -a "$LOG_FILE"
echo "2) Launching 2-Node NCCL Reality Check (Master + Worker)" | tee -a "$LOG_FILE"
echo "============================================================" | tee -a "$LOG_FILE"

# Launch Worker (Rank 1) in background via SSH
ssh "$WORKER_HOST" "cd '$REPO_DIR' && NCCL_SOCKET_IFNAME=$IFACE GLOO_SOCKET_IFNAME=$IFACE NCCL_DEBUG=WARN torchrun --nproc_per_node=1 --nnodes=2 --node_rank=1 --master_addr=$MASTER_IP --master_port=$PORT src/reality_check.py --out-csv results/reality_check_summary.csv" > "$REPO_DIR/results/logs/worker.log" 2>&1 &
WORKER_PID=$!

# Launch Master (Rank 0) in foreground and stream live logs
torchrun --nproc_per_node=1 --nnodes=2 --node_rank=0 --master_addr="$MASTER_IP" --master_port="$PORT" "$REPO_DIR/src/reality_check.py" --out-csv "$REPO_DIR/results/reality_check_summary.csv" 2>&1 | tee -a "$LOG_FILE"

wait $WORKER_PID || true
echo "" | tee -a "$LOG_FILE"
echo "Done! Summary CSV: $REPO_DIR/results/reality_check_summary.csv" | tee -a "$LOG_FILE"
