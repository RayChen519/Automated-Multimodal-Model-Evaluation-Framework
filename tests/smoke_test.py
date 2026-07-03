#!/usr/bin/env python3
"""Smoke test for the evaluation framework.

Runs a lightweight end-to-end test to verify:
1. vLLM server connectivity
2. API client functionality
3. Dataset loading
4. Evaluation pipeline

Usage:
    python tests/smoke_test.py --server-url http://127.0.0.1:8000/v1
"""
import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import VLMApiClient, EvaluationEngine
from datasets import get_dataset
from datasets.demo_generator import setup_demo_data


def test_server_connection(client: VLMApiClient) -> bool:
    """Test basic server connectivity."""
    print("\n[Test 1] Server connectivity...")
    healthy = client.check_health()
    print(f"  {'✓' if healthy else '✗'} Server healthy: {healthy}")
    if healthy:
        info = client.get_model_info()
        print(f"  Models: {info}")
    return healthy


def test_text_inference(client: VLMApiClient) -> bool:
    """Test text-only inference."""
    print("\n[Test 2] Text-only inference...")
    result = client.chat(
        question="What is 2 + 2? Answer with just the number.",
        temperature=0.0,
        max_tokens=32,
    )
    success = not result["error"]
    print(f"  {'✓' if success else '✗'} {'Success' if success else result['error']}")
    if success:
        print(f"  Response: {result['text'][:200]}")
    return success


def test_dataset_loading() -> bool:
    """Test dataset loading."""
    print("\n[Test 3] Dataset loading...")
    # Setup demo data
    data_dir = setup_demo_data("tests/demo_data")
    dataset = get_dataset("vstar", data_dir=os.path.join(data_dir, "vstar"))
    samples = dataset.load()
    success = len(samples) > 0
    print(f"  {'✓' if success else '✗'} Loaded {len(samples)} VStar samples")
    return success


def test_answer_parsing() -> bool:
    """Test answer parsing logic."""
    print("\n[Test 4] Answer parsing...")
    dataset = get_dataset("vstar")

    test_cases = [
        ("red", "red", True),
        ("Red", "red", True),
        ("The color is red.", "red", True),
        ("Answer: blue", "blue", True),
        ("yes", "no", False),
        ("3", "3", True),
        ("there are three birds", "3", False),  # fuzzy handles digits only
        ("cat", "Cat", True),
        ("A cat is sleeping", "cat", True),
    ]

    all_passed = True
    for pred, gt, expected in test_cases:
        result = dataset.check_correct(pred, gt)
        status = "✓" if result == expected else "✗"
        if result != expected:
            all_passed = False
        print(f"  {status} pred='{pred}' gt='{gt}' -> {result} (expected {expected})")

    return all_passed


def main():
    parser = argparse.ArgumentParser(description="Smoke test for evaluation framework")
    parser.add_argument("--server-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--skip-server", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("  Evaluation Framework Smoke Test")
    print("=" * 60)

    client = VLMApiClient(base_url=args.server_url)

    results = []

    # Always test dataset loading and answer parsing (no server needed)
    results.append(("Dataset Loading", test_dataset_loading()))
    results.append(("Answer Parsing", test_answer_parsing()))

    # Server-dependent tests
    if not args.skip_server:
        if test_server_connection(client):
            results.append(("Server Connection", True))
            results.append(("Text Inference", test_text_inference(client)))
        else:
            print("\n  ✗ Server not available. Skipping server tests.")
            print("    Start the server with: bash scripts/start_vllm_server.sh /root/models")
            results.append(("Server Connection", False))

    print("\n" + "=" * 60)
    print("  Results:")
    for name, passed in results:
        print(f"  {'✓' if passed else '✗'} {name}")
    all_pass = all(r[1] for r in results)
    print(f"\n  Overall: {'PASSED' if all_pass else 'SOME FAILED'}")
    print("=" * 60)

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
