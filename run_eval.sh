#!/bin/bash
# ============================================================================
# run_eval.sh - One-click evaluation pipeline for Qwen3-VL-4B
# ============================================================================
# This is the main entry point. It handles the complete lifecycle:
#   1. Check environment and dependencies
#   2. Start vLLM server with the specified model
#   3. Run evaluation on all configured datasets
#   4. Stop the server
#   5. Generate summary report
#
# Usage:
#   bash run_eval.sh /path/to/model
#   bash run_eval.sh /root/models
#   bash run_eval.sh /root/models --dataset vstar
#   bash run_eval.sh /root/models --max-samples 50
#
# The model path can also be set via MODEL_PATH environment variable.
# ============================================================================

set -euo pipefail

# Resolve script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH="${1:-${MODEL_PATH:-/root/models}}"
shift 2>/dev/null || true
EXTRA_ARGS="$@"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo ""
echo "============================================================"
echo "  Qwen3-VL-4B Evaluation Pipeline"
echo "============================================================"
echo "  Model:   ${MODEL_PATH}"
echo "  Scripts: ${SCRIPT_DIR}"
echo "============================================================"
echo ""

# ---- Step 1: Environment Check ----
echo -e "${YELLOW}[Step 1/5] Checking environment...${NC}"

# Check Python
PYTHON=$(which python3 || which python)
echo "  Python: ${PYTHON} ($(${PYTHON} --version 2>&1))"

# Check model path
if [ ! -d "${MODEL_PATH}" ]; then
    echo -e "${RED}ERROR: Model not found at ${MODEL_PATH}${NC}"
    exit 1
fi
echo -e "  Model:  ${GREEN}Found${NC} (${MODEL_PATH})"

# Check vLLM
if ! ${PYTHON} -c "import vllm" 2>/dev/null; then
    echo -e "${YELLOW}  vLLM not installed. Installing...${NC}"
    pip install vllm
fi
VLLM_VER=$(${PYTHON} -c "import vllm; print(vllm.__version__)" 2>/dev/null || echo "unknown")
echo "  vLLM:   ${VLLM_VER}"

# Check GPU
if command -v nvidia-smi &>/dev/null; then
    GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)
    echo "  GPU:    ${GPU_INFO}"
fi

echo -e "${GREEN}  Environment check passed.${NC}"
echo ""

# ---- Step 2: Start vLLM Server ----
echo -e "${YELLOW}[Step 2/5] Starting vLLM server...${NC}"

SERVER_SCRIPT="${SCRIPT_DIR}/scripts/start_vllm_server.sh"
SERVER_PORT="${VLLM_PORT:-8000}"

# Kill any existing server on the same port
EXISTING_PID=$(lsof -ti:${SERVER_PORT} 2>/dev/null || true)
if [ -n "${EXISTING_PID}" ]; then
    echo "  Stopping existing server on port ${SERVER_PORT}..."
    kill ${EXISTING_PID} 2>/dev/null || true
    sleep 2
fi

if [ -f "${SERVER_SCRIPT}" ]; then
    echo "  Using server script: ${SERVER_SCRIPT}"
    bash "${SERVER_SCRIPT}" "${MODEL_PATH}" &
    SERVER_PID=$!
else
    echo "  Starting vLLM directly..."
    ${PYTHON} -m vllm.entrypoints.openai.api_server \
        --model "${MODEL_PATH}" \
        --port "${SERVER_PORT}" \
        --trust-remote-code \
        --enforce-eager &
    SERVER_PID=$!
fi

echo "  Server PID: ${SERVER_PID}"

# Wait for server to be ready
echo "  Waiting for server..."
MAX_WAIT=300
WAITED=0
while [ ${WAITED} -lt ${MAX_WAIT} ]; do
    if curl -s "http://127.0.0.1:${SERVER_PORT}/v1/models" > /dev/null 2>&1; then
        echo -e "  ${GREEN}Server ready after ${WAITED}s${NC}"
        break
    fi
    sleep 5
    WAITED=$((WAITED + 5))
    echo -n "."
done
echo ""

if [ ${WAITED} -ge ${MAX_WAIT} ]; then
    echo -e "${RED}ERROR: Server failed to start within ${MAX_WAIT}s${NC}"
    kill ${SERVER_PID} 2>/dev/null || true
    exit 1
fi

# ---- Step 3: Run Evaluation ----
echo -e "${YELLOW}[Step 3/5] Running evaluation...${NC}"

EVAL_SCRIPT="${SCRIPT_DIR}/eval.py"
OUTPUT_DIR="${SCRIPT_DIR}/results"

${PYTHON} ${EVAL_SCRIPT} \
    --model-path "${MODEL_PATH}" \
    --server-url "http://127.0.0.1:${SERVER_PORT}/v1" \
    --output "${OUTPUT_DIR}" \
    ${EXTRA_ARGS}

EVAL_EXIT_CODE=$?
echo ""

# ---- Step 4: Stop Server ----
echo -e "${YELLOW}[Step 4/5] Stopping vLLM server...${NC}"
kill ${SERVER_PID} 2>/dev/null || true
sleep 2

# Ensure it's really stopped
STILL_RUNNING=$(lsof -ti:${SERVER_PORT} 2>/dev/null || true)
if [ -n "${STILL_RUNNING}" ]; then
    kill -9 ${STILL_RUNNING} 2>/dev/null || true
fi
echo -e "  ${GREEN}Server stopped.${NC}"
echo ""

# ---- Step 5: Report ----
echo -e "${YELLOW}[Step 5/5] Evaluation Report${NC}"
echo ""

if [ -d "${OUTPUT_DIR}" ]; then
    echo "  Results directory: ${OUTPUT_DIR}"
    echo ""
    echo "  Files:"
    for f in "${OUTPUT_DIR}"/*.json "${OUTPUT_DIR}"/*.jsonl; do
        if [ -f "$f" ]; then
            echo "    - $(basename $f)"
        fi
    done
    echo ""

    # Print summary if available
    for summary in "${OUTPUT_DIR}"/*_summary.json; do
        if [ -f "${summary}" ]; then
            echo "  --- $(basename ${summary}) ---"
            ${PYTHON} -m json.tool "${summary}" 2>/dev/null || cat "${summary}"
            echo ""
        fi
    done
fi

echo "============================================================"
if [ ${EVAL_EXIT_CODE} -eq 0 ]; then
    echo -e "  ${GREEN}Evaluation completed successfully!${NC}"
else
    echo -e "  ${RED}Evaluation completed with errors (exit code: ${EVAL_EXIT_CODE})${NC}"
fi
echo "============================================================"

exit ${EVAL_EXIT_CODE}
