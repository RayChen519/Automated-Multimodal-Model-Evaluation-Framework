# Qwen3-VL-4B Evaluation Framework

> Automated multimodal model evaluation framework using vLLM + OpenAI-compatible API

## Quick Start

```bash
# One-click evaluation pipeline
bash run_eval.sh /root/models

# Or step-by-step:
# 1. Start vLLM server (in a separate terminal)
bash scripts/start_vllm_server.sh /root/models

# 2. Run evaluation
python eval.py --model-path /root/models

# 3. Evaluate a specific dataset
python eval.py --model-path /root/models --dataset vstar

# 4. Quick test with limited samples
python eval.py --model-path /root/models --max-samples 10
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Evaluation Pipeline                          │
│                                                                  │
│  ┌──────────────┐     HTTP/OpenAI API     ┌──────────────────┐  │
│  │  vLLM Server  │ ◄────────────────────── │  Eval Script     │  │
│  │              │                         │                  │  │
│  │  Qwen3-VL-4B │ ──────────────────────► │  eval.py         │  │
│  │  (Inference)  │    JSON responses       │  (Client)        │  │
│  └──────────────┘                         └───────┬──────────┘  │
│                                                    │             │
│                                          ┌─────────▼──────────┐  │
│                                          │  Engine Layer       │  │
│                                          │                    │  │
│                                          │  • Dataset Loader  │  │
│                                          │  • API Client       │  │
│                                          │  • Answer Parser   │  │
│                                          │  • Metrics Engine  │  │
│                                          └─────────┬──────────┘  │
│                                                    │             │
│                                          ┌─────────▼──────────┐  │
│                                          │  Output             │  │
│                                          │                    │  │
│                                          │  • results/*.jsonl │  │
│                                          │  • *_summary.json  │  │
│                                          │  • *_comparison.json│  │
│                                          └────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## Supported Datasets

| Dataset | Reference Accuracy | Status |
|---|---|---|
| VStar | 80.10% | Supported |
| HR-Bench 4K | 78.30% | Supported |
| HR-Bench 8K | 72.90% | Supported |

## Output Files

After evaluation, the `results/` directory contains:

- `{dataset}_results.jsonl` — Per-sample predictions and ground truth
- `{dataset}_summary.json` — Accuracy and statistics
- `{dataset}_comparison.json` — Comparison with reference results
- `overall_summary.json` — Aggregate summary for all datasets

## Directory Structure

```
eval_qwen/
├── run_eval.sh              # Main entry point (one-click)
├── eval.py                  # Python evaluation script
├── configs/
│   └── default.yaml         # Default configuration
├── datasets/
│   ├── __init__.py          # Base classes and registry
│   ├── vstar.py             # VStar dataset loader
│   └── hrbench.py           # HR-Bench dataset loader
├── engine/
│   ├── __init__.py
│   ├── api_client.py        # OpenAI-compatible API client
│   └── evaluator.py         # Evaluation engine
├── scripts/
│   └── start_vllm_server.sh # vLLM server launcher
└── results/                 # Evaluation outputs
```
