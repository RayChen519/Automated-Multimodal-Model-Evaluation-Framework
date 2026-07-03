#!/bin/bash
# ============================================================================
# Start vLLM Server with Qwen3-VL-4B-Instruct
# ============================================================================
# This script launches a vLLM OpenAI-compatible API server that loads the
# Qwen3-VL-4B multimodal model.
#
# Usage:
#   bash scripts/start_vllm_server.sh /path/to/model
#   bash scripts/start_vllm_server.sh /root/models
#
# The server exposes http://127.0.0.1:8000/v1
# ============================================================================

set -euo pipefail

# Default values
MODEL_PATH="${1:-/root/models}"
HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8000}"
MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-32768}"
GPU_MEMORY="${VLLM_GPU_MEM_UTIL:-0.85}"
TP_SIZE="${VLLM_TP_SIZE:-1}"
DTYPE="${VLLM_DTYPE:-auto}"

echo "============================================================"
echo "  Starting vLLM Server"
echo "============================================================"
echo "  Model:            ${MODEL_PATH}"
echo "  Host:             ${HOST}"
echo "  Port:             ${PORT}"
echo "  Max Model Length: ${MAX_MODEL_LEN}"
echo "  GPU Memory Util:  ${GPU_MEMORY}"
echo "  Tensor Parallel:  ${TP_SIZE}"
echo "  Dtype:            ${DTYPE}"
echo "============================================================"

# Check if model path exists
if [ ! -d "${MODEL_PATH}" ]; then
    echo "ERROR: Model directory not found: ${MODEL_PATH}"
    exit 1
fi

# Fix common environment issues
if [ "${OMP_NUM_THREADS:-0}" = "0" ]; then
    export OMP_NUM_THREADS=16
fi

# Check if vllm is installed
if ! python3 -c "import vllm" 2>/dev/null; then
    echo "ERROR: vLLM is not installed. Run: pip install vllm"
    exit 1
fi

# Kill any existing vLLM server on the same port
EXISTING_PID=$(lsof -ti:${PORT} 2>/dev/null || true)
if [ -n "${EXISTING_PID}" ]; then
    echo "Killing existing process on port ${PORT} (PID: ${EXISTING_PID})..."
    kill -9 ${EXISTING_PID} 2>/dev/null || true
    sleep 2
fi

# Start vLLM server
echo "Launching vLLM server..."
python3 -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_PATH}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEMORY}" \
    --tensor-parallel-size "${TP_SIZE}" \
    --dtype "${DTYPE}" \
    --trust-remote-code \
    --enforce-eager \
    2>&1 | tee vllm_server.log &

VLLM_PID=$!
echo "vLLM server started with PID: ${VLLM_PID}"
echo "Logs: vllm_server.log"
echo ""
echo "Wait for the server to be ready:"
echo "  curl http://${HOST}:${PORT}/v1/models"

# Save PID for later cleanup
echo ${VLLM_PID} > vllm_server.pid

# Wait for server to be ready
echo ""
echo "Waiting for server to be ready..."
MAX_WAIT=300
WAITED=0
while [ ${WAITED} -lt ${MAX_WAIT} ]; do
    if curl -s "http://${HOST}:${PORT}/v1/models" > /dev/null 2>&1; then
        echo ""
        echo "============================================================"
        echo "  vLLM server is READY!"
        echo "  API: http://${HOST}:${PORT}/v1"
        echo "============================================================"
        exit 0
    fi
    sleep 5
    WAITED=$((WAITED + 5))
    echo -n "."
done

echo ""
echo "WARNING: Server did not respond within ${MAX_WAIT}s."
echo "Check vllm_server.log for details."
exit 1
