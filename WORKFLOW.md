# Workflow Diagram: Qwen3-VL-4B Evaluation Framework

## System Architecture (ASCII Diagram)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                         EVALUATION PIPELINE OVERVIEW                           │
│                                                                                │
│   ┌─────────────────────┐          ┌──────────────────────────────────────┐   │
│   │                     │          │                                      │   │
│   │   1. START SERVER   │          │         2. LOAD DATASETS             │   │
│   │                     │          │                                      │   │
│   │  run_eval.sh        │          │  ┌──────────┐  ┌──────────┐        │   │
│   │    │                │          │  │  VStar   │  │ HR-Bench │        │   │
│   │    ▼                │          │  │  Dataset │  │ 4K / 8K  │        │   │
│   │  vLLM Server        │          │  └────┬─────┘  └────┬─────┘        │   │
│   │  ┌──────────────┐   │          │       │              │              │   │
│   │  │ Qwen3-VL-4B  │   │          │       └──────┬───────┘              │   │
│   │  │ (Inference)  │   │          │              ▼                      │   │
│   │  └──────────────┘   │          │  ┌──────────────────────┐           │   │
│   │  Port: 8000         │          │  │  EvalSample objects  │           │   │
│   │  API: /v1/chat/     │          │  │  (id, image, q, a)  │           │   │
│   │  completions        │          │  └──────────┬───────────┘           │   │
│   └─────────┬───────────┘          │             │                       │   │
│             │                      └─────────────┼───────────────────────┘   │
│             │                                    │                            │
│             │         HTTP/OpenAI API             │                            │
│             │◄═══════════════════════════════════►│                            │
│             │                                    │                            │
│             │    ┌───────────────────────────────┘                            │
│             │    │                                                            │
│             ▼    ▼                                                            │
│   ┌──────────────────────────────────────────────────────────────────────┐   │
│   │                    3. EVALUATION ENGINE                                │   │
│   │                                                                        │   │
│   │  ┌─────────────────┐    ┌─────────────────┐    ┌──────────────────┐   │   │
│   │  │  API Client     │    │  Answer Parser  │    │  Metrics Engine  │   │   │
│   │  │                 │    │                 │    │                  │   │   │
│   │  │ • Image encode  │───►│ • Extract text  │───►│ • Exact match    │   │   │
│   │  │ • POST request  │    │ • Clean prefix  │    │ • Fuzzy match    │   │   │
│   │  │ • Retry logic   │    │ • Normalize     │    │ • Numeric match  │   │   │
│   │  └─────────────────┘    └─────────────────┘    └────────┬─────────┘   │   │
│   │                                                          │             │   │
│   │                                                          ▼             │   │
│   │                                          ┌──────────────────────────┐  │   │
│   │                                          │  Per-sample Result:       │  │   │
│   │                                          │  {                         │  │   │
│   │                                          │    "dataset": "vstar",     │  │   │
│   │                                          │    "sample_id": "xxx",     │  │   │
│   │                                          │    "prediction": "red",    │  │   │
│   │                                          │    "answer": "red",        │  │   │
│   │                                          │    "is_correct": true       │  │   │
│   │                                          │  }                         │  │   │
│   │                                          └──────────────────────────┘  │   │
│   └──────────────────────────────────────────────────────────────────────┘   │
│                                      │                                        │
│                                      ▼                                        │
│   ┌──────────────────────────────────────────────────────────────────────┐   │
│   │                    4. OUTPUT & ANALYSIS                                │   │
│   │                                                                        │   │
│   │  ┌───────────────────┐  ┌───────────────────┐  ┌───────────────────┐  │   │
│   │  │ results/*.jsonl   │  │ *_summary.json    │  │ *_comparison.json │  │   │
│   │  │                   │  │                   │  │                   │  │   │
│   │  │ Raw per-sample   │  │ {                 │  │ {                 │  │   │
│   │  │ predictions      │  │   "accuracy":0.80,│  │   "our": "80.0%", │  │   │
│   │  │ with ground truth│  │   "num_correct":N │  │   "ref": "80.10%",│  │   │
│   │  └───────────────────┘  │ }                 │  │   "diff":"-0.10%" │  │   │
│   │                         └───────────────────┘  │ }                 │  │   │
│   │                                                └───────────────────┘  │   │
│   └──────────────────────────────────────────────────────────────────────┘   │
│                                                                                │
└──────────────────────────────────────────────────────────────────────────────┘
```

## Data Flow Sequence

```
   User                    Shell Script             vLLM Server           Evaluation
    │                          │                        │                    │
    │  bash run_eval.sh        │                        │                    │
    │  /root/models            │                        │                    │
    │─────────────────────────►│                        │                    │
    │                          │                        │                    │
    │                          │  Start vLLM with       │                    │
    │                          │  Qwen3-VL-4B model     │                    │
    │                          │───────────────────────►│                    │
    │                          │                        │                    │
    │                          │                        │  Load model       │
    │                          │                        │  (8.6 GiB GPU)    │
    │                          │                        │──────┐            │
    │                          │                        │      │            │
    │                          │                        │◄─────┘            │
    │                          │                        │                    │
    │                          │  Health check          │                    │
    │                          │  GET /v1/models        │                    │
    │                          │───────────────────────►│                    │
    │                          │◄───────────────────────│                    │
    │                          │  {"data":[{...}]}      │                    │
    │                          │                        │                    │
    │                          │  python eval.py        │                    │
    │                          │────────────────────────────────────────────►│
    │                          │                        │                    │
    │                          │                        │  Load datasets    │
    │                          │                        │  (VStar, HR-Bench)│
    │                          │                        │──────┐            │
    │                          │                        │      │            │
    │                          │                        │◄─────┘            │
    │                          │                        │                    │
    │                          │  For each sample:      │                    │
    │                          │  ┌─ Image + Question   │                    │
    │                          │  │  POST /v1/chat/     │                    │
    │                          │  │  completions        │                    │
    │                          │  ├────────────────────►│                    │
    │                          │  │                     │  Forward pass     │
    │                          │  │                     │──────┐            │
    │                          │  │                     │      │            │
    │                          │  │                     │◄─────┘            │
    │                          │  │  Model response     │                    │
    │                          │  ◄─────────────────────│                    │
    │                          │  └─ Parse & Compare    │                    │
    │                          │                        │                    │
    │                          │  Save results:         │                    │
    │                          │  • results/*.jsonl     │                    │
    │                          │  • *_summary.json      │                    │
    │                          │  • *_comparison.json   │                    │
    │                          │──────┐                 │                    │
    │                          │      │                 │                    │
    │                          │◄─────┘                 │                    │
    │                          │                        │                    │
    │                          │  Stop vLLM server      │                    │
    │                          │───────────────────────►│                    │
    │                          │                        │  Shutdown         │
    │                          │                        │──────┐            │
    │                          │                        │      │            │
    │  Print summary           │                        │◄─────┘            │
    │◄─────────────────────────│                        │                    │
    │                          │                        │                    │
```

## Key Design Decisions

1. **Separation of Concerns**: vLLM server and evaluation client are completely
   independent processes communicating via HTTP/OpenAI API. This allows:
   - Independent scaling and debugging
   - Server reuse across multiple evaluation runs
   - Clean separation of inference and metric computation

2. **Dataset Registry Pattern**: New datasets can be added by creating a class
   with the `@register_dataset("name")` decorator — no changes to the engine needed.

3. **Multi-tier Answer Matching**: Supports exact match, fuzzy containment,
   and numeric matching to handle the diverse answer formats in VL benchmarks.

4. **Graceful Degradation**: When dataset files are not available, the framework
   falls back to demo samples, allowing the pipeline to be tested end-to-end
   before obtaining real data.
