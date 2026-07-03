#!/usr/bin/env python3
"""
Qwen3-VL-4B Automated Evaluation Script
========================================

Unified evaluation entry point for multimodal benchmarks.

Usage:
    # Evaluate all enabled datasets:
    python eval.py --model-path /root/models

    # Evaluate a specific dataset only:
    python eval.py --model-path /root/models --dataset vstar

    # With custom output directory:
    python eval.py --model-path /root/models --output results/my_run

    # Limit samples for quick testing:
    python eval.py --model-path /root/models --max-samples 10

Architecture:
    This script is a CLIENT only. It expects a running vLLM server.
    The server and evaluation are SEPARATED:
    1. Start vLLM server separately (see scripts/start_vllm_server.sh)
    2. Run this evaluation script
    3. Stop the server when done

    The evaluation script communicates with vLLM via HTTP/OpenAI-compatible API.
"""

import argparse
import logging
import os
import sys
import signal
import subprocess
import time
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine import VLMApiClient, EvaluationEngine
from datasets import get_dataset

logger = logging.getLogger(__name__)

# Reference results from the task specification
REFERENCE = {
    "vstar": 80.10,
    "hrbench_4k": 78.30,
    "hrbench_8k": 72.90,
}


def setup_logging(verbose: bool = False):
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Qwen3-VL-4B Automated Evaluation Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model configuration
    parser.add_argument(
        "--model-path", type=str, default="/root/models",
        help="Path to the model weights (default: /root/models)"
    )

    # Server configuration
    parser.add_argument(
        "--server-url", type=str, default="http://127.0.0.1:8000/v1",
        help="vLLM server URL (default: http://127.0.0.1:8000/v1)"
    )
    parser.add_argument(
        "--api-key", type=str, default="EMPTY",
        help="API key for the server (default: EMPTY)"
    )
    parser.add_argument(
        "--timeout", type=int, default=600,
        help="Request timeout in seconds (default: 600)"
    )
    parser.add_argument(
        "--no-wait", action="store_true",
        help="Don't wait for server to be ready (fail immediately if not ready)"
    )

    # Dataset configuration
    parser.add_argument(
        "--dataset", type=str, nargs="+", default=None,
        choices=["vstar", "hrbench_4k", "hrbench_8k"],
        help="Datasets to evaluate (default: all enabled)"
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Root directory containing dataset files"
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Maximum number of samples per dataset (for quick testing)"
    )

    # Evaluation configuration
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="Sampling temperature (default: 0.0 = greedy)"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=256,
        help="Maximum tokens to generate (default: 256)"
    )
    parser.add_argument(
        "--retries", type=int, default=3,
        help="Number of retries on API failure (default: 3)"
    )

    # Output configuration
    parser.add_argument(
        "--output", "-o", type=str, default="results",
        help="Output directory for results (default: results)"
    )

    # Server management
    parser.add_argument(
        "--start-server", action="store_true",
        help="Automatically start vLLM server before evaluation"
    )
    parser.add_argument(
        "--server-port", type=int, default=8000,
        help="Port for vLLM server if auto-starting (default: 8000)"
    )

    # General
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose debug logging"
    )

    return parser.parse_args()


def start_server(model_path: str, port: int) -> subprocess.Popen | None:
    """Start vLLM server as a subprocess."""
    script = os.path.join(os.path.dirname(__file__), "scripts", "start_vllm_server.sh")
    if os.path.isfile(script):
        cmd = ["bash", script, model_path]
        env = os.environ.copy()
        env["VLLM_PORT"] = str(port)
        logger.info(f"Starting vLLM server: {' '.join(cmd)}")
        proc = subprocess.Popen(cmd, env=env)
        # The script itself waits for readiness, so just return the process
        return proc
    else:
        # Fallback to direct vLLM command
        logger.info("Starting vLLM server directly...")
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_path,
            "--port", str(port),
            "--trust-remote-code",
            "--enforce-eager",
        ]
        proc = subprocess.Popen(cmd)
        # Wait for server
        import requests
        for _ in range(60):
            try:
                resp = requests.get(f"http://127.0.0.1:{port}/v1/models", timeout=5)
                if resp.status_code == 200:
                    logger.info("vLLM server is ready.")
                    return proc
            except Exception:
                pass
            time.sleep(5)
        logger.warning("Server may not be ready yet.")
        return proc


def stop_server(proc: subprocess.Popen | None):
    """Stop the vLLM server process."""
    if proc:
        logger.info("Stopping vLLM server...")
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        logger.info("Server stopped.")


def main():
    args = parse_args()
    setup_logging(args.verbose)

    # Determine datasets to evaluate
    if args.dataset:
        datasets_to_run = args.dataset
    else:
        datasets_to_run = ["vstar", "hrbench_4k", "hrbench_8k"]

    # Determine data directory root
    data_dir_root = args.data_dir
    if not data_dir_root:
        # Try common locations
        candidates = [
            os.path.join(os.path.dirname(__file__), "data"),
            "/root/autodl-tmp/data",
            "/root/data",
            "/root/datasets",
        ]
        for c in candidates:
            if os.path.isdir(c):
                data_dir_root = c
                break

    if not data_dir_root:
        logger.warning("No data directory found. Datasets will use demo samples.")
        data_dir_root = None

    # Dataset-specific path mappings
    DATASET_PATHS = {
        "vstar": [
            "/root/autodl-tmp/data/vstar-bench/data",
            "/root/autodl-tmp/data/vstar-bench",
            "/root/autodl-tmp/data/vstar",
        ],
        "hrbench_4k": [
            "/root/autodl-tmp/data/HR-Bench",
            "/root/autodl-tmp/data/hrbench",
        ],
        "hrbench_8k": [
            "/root/autodl-tmp/data/HR-Bench",
            "/root/autodl-tmp/data/hrbench",
        ],
    }

    print("\n" + "=" * 60)
    print("  Qwen3-VL-4B Automated Evaluation Framework")
    print("=" * 60)
    print(f"  Model:         {args.model_path}")
    print(f"  Server:        {args.server_url}")
    print(f"  Datasets:      {', '.join(datasets_to_run)}")
    print(f"  Max Samples:   {args.max_samples or 'all'}")
    print(f"  Output Dir:    {args.output}")
    print(f"  Temperature:   {args.temperature}")
    print(f"  Max Tokens:    {args.max_tokens}")
    print("=" * 60 + "\n")

    # Start server if requested
    server_proc = None
    if args.start_server:
        server_proc = start_server(args.model_path, args.server_port)
        server_url = f"http://127.0.0.1:{args.server_port}/v1"
    else:
        server_url = args.server_url

    # Initialize API client
    client = VLMApiClient(
        base_url=server_url,
        api_key=args.api_key,
        timeout=args.timeout,
        max_retries=args.retries,
    )

    # Wait for server
    if not args.no_wait and not server_proc:
        if not client.wait_for_server(max_wait=300):
            logger.error("Server not ready. Start it first or use --start-server.")
            logger.error(f"  bash scripts/start_vllm_server.sh {args.model_path}")
            sys.exit(1)

    # Initialize evaluation engine
    engine = EvaluationEngine(
        api_client=client,
        output_dir=args.output,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        save_raw=True,
    )

    # Run evaluation on each dataset
    all_summaries = []

    for ds_name in datasets_to_run:
        print(f"\n{'='*60}")
        print(f"  Evaluating: {ds_name}")
        print(f"{'='*60}\n")

        # Determine dataset-specific data directory
        ds_data_dir = None
        # First check explicit path mappings
        if ds_name in DATASET_PATHS:
            for candidate in DATASET_PATHS[ds_name]:
                if os.path.isdir(candidate) or os.path.isfile(candidate):
                    ds_data_dir = candidate
                    break
        # Fall back to data_dir_root
        if not ds_data_dir and data_dir_root:
            candidate = os.path.join(data_dir_root, ds_name)
            if os.path.isdir(candidate):
                ds_data_dir = candidate
            else:
                ds_data_dir = data_dir_root  # Try parent directory

        # Load dataset
        dataset = get_dataset(ds_name, data_dir=ds_data_dir, max_samples=args.max_samples)

        # Run evaluation
        summary = engine.evaluate(dataset)
        all_summaries.append(summary)

        # Compare with reference
        if ds_name in REFERENCE:
            comparison = engine.compare_with_reference(summary, REFERENCE[ds_name])
            print(f"\n  Reference: {REFERENCE[ds_name]:.2f}%")
            print(f"  Ours:       {summary['accuracy_pct']}")
            print(f"  Diff:       {comparison['difference']}")

            if not comparison["is_consistent"]:
                print(f"\n  Possible reasons for discrepancy:")
                for reason in comparison["possible_reasons"]:
                    print(f"    - {reason}")
            else:
                print(f"  ✓ Consistent with reference result.")

    # Final summary
    print("\n" + "=" * 60)
    print("  OVERALL SUMMARY")
    print("=" * 60)
    for s in all_summaries:
        ref_str = ""
        if s["dataset"] in REFERENCE:
            ref_str = f"  (ref: {REFERENCE[s['dataset']]:.2f}%)"
        print(f"  {s['dataset']:20s}  {s['accuracy_pct']:>8s}{ref_str}")
    print("=" * 60)

    # Save overall summary
    overall_path = os.path.join(args.output, "overall_summary.json")
    import json
    overall_data = {
        "evaluated_at": datetime.now().isoformat(),
        "model": "Qwen3-VL-4B-Instruct",
        "model_path": args.model_path,
        "results": all_summaries,
    }
    with open(overall_path, "w", encoding="utf-8") as f:
        json.dump(overall_data, f, ensure_ascii=False, indent=2)
    print(f"\nOverall summary saved to: {overall_path}")

    # Cleanup
    if server_proc:
        stop_server(server_proc)


if __name__ == "__main__":
    main()
