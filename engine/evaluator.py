"""Evaluation engine - orchestrates inference, parsing, and metric computation."""
import json
import logging
import os
import time
from datetime import datetime
from typing import Optional, Dict, Any, List

from .api_client import VLMApiClient

logger = logging.getLogger(__name__)


class EvaluationEngine:
    """Core evaluation engine.

    Responsibilities:
    1. Iterate over dataset samples
    2. Send each sample to the vLLM server via OpenAI-compatible API
    3. Parse model outputs
    4. Compare with ground truth
    5. Save raw results and compute summary metrics
    """

    def __init__(
        self,
        api_client: VLMApiClient,
        output_dir: str = "results",
        temperature: float = 0.0,
        max_tokens: int = 256,
        save_raw: bool = True,
    ):
        self.client = api_client
        self.output_dir = output_dir
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.save_raw = save_raw
        os.makedirs(output_dir, exist_ok=True)

    def evaluate(self, dataset) -> Dict[str, Any]:
        """Run evaluation on a single dataset.

        Args:
            dataset: A BaseDataset instance with loaded samples.

        Returns:
            Summary dictionary with accuracy and statistics.
        """
        dataset_name = dataset.name
        samples = dataset.load()

        if not samples:
            logger.warning(f"No samples loaded for {dataset_name}. Skipping.")
            return self._empty_summary(dataset_name)

        logger.info(f"Starting evaluation on {dataset_name}: {len(samples)} samples.")

        results = []
        correct = 0
        errors = 0

        start_time = time.time()

        for idx, sample in enumerate(samples):
            logger.info(f"[{dataset_name}] {idx+1}/{len(samples)}: {sample.sample_id}")

            # Send to vLLM
            api_result = self.client.chat(
                question=sample.question,
                image_path=sample.image_path if sample.image_path else None,
                image_bytes=sample.image_bytes if sample.image_bytes else None,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            if api_result["error"]:
                errors += 1
                prediction = ""
                is_correct = False
                logger.warning(f"  Error: {api_result['error']}")
            else:
                # Parse prediction
                raw_text = api_result["text"]
                prediction = dataset.parse_prediction(raw_text)
                is_correct = dataset.check_correct(prediction, sample.answer)

                if is_correct:
                    correct += 1

                logger.info(f"  Q: {sample.question[:80]}...")
                logger.info(f"  GT: {sample.answer} | Pred: {prediction} | "
                            f"{'✓' if is_correct else '✗'}")

            # Record result
            result = {
                "dataset": dataset_name,
                "sample_id": sample.sample_id,
                "image_path": sample.image_path,
                "question": sample.question,
                "prediction": prediction,
                "answer": sample.answer,
                "is_correct": is_correct,
                "raw_response": api_result.get("raw_response", "") if self.save_raw else "",
                "error": api_result.get("error"),
                "metadata": sample.metadata,
            }
            results.append(result)

            # Periodically save intermediate results
            if (idx + 1) % 10 == 0:
                self._save_results(results, dataset_name, suffix="_checkpoint")

        elapsed = time.time() - start_time
        num_valid = len(samples) - errors
        accuracy = correct / len(samples) if samples else 0.0

        # Save final results
        self._save_results(results, dataset_name)
        summary = self._save_summary(dataset_name, len(samples), correct, errors,
                                     accuracy, elapsed)
        self._print_summary(summary)

        return summary

    def _save_results(self, results: List[Dict], dataset_name: str,
                      suffix: str = "") -> None:
        """Save raw evaluation results as JSONL."""
        fname = f"{dataset_name}_results{suffix}.jsonl"
        fpath = os.path.join(self.output_dir, fname)
        with open(fpath, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        logger.info(f"Results saved to {fpath}")

    def _save_summary(
        self,
        dataset_name: str,
        num_samples: int,
        correct: int,
        errors: int,
        accuracy: float,
        elapsed: float,
    ) -> Dict[str, Any]:
        """Save summary JSON and return it."""
        summary = {
            "model": "Qwen3-VL-4B-Instruct",
            "dataset": dataset_name,
            "accuracy": round(accuracy, 4),
            "accuracy_pct": f"{accuracy * 100:.2f}%",
            "num_samples": num_samples,
            "num_correct": correct,
            "num_errors": errors,
            "elapsed_seconds": round(elapsed, 1),
            "evaluated_at": datetime.now().isoformat(),
        }
        fpath = os.path.join(self.output_dir, f"{dataset_name}_summary.json")
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        logger.info(f"Summary saved to {fpath}")
        return summary

    def _print_summary(self, summary: Dict[str, Any]) -> None:
        """Print evaluation summary to console."""
        print("\n" + "=" * 60)
        print(f"  Evaluation Summary: {summary['dataset']}")
        print("=" * 60)
        print(f"  Model:        {summary['model']}")
        print(f"  Accuracy:     {summary['accuracy_pct']}")
        print(f"  Correct:      {summary['num_correct']}/{summary['num_samples']}")
        print(f"  Errors:       {summary['num_errors']}")
        print(f"  Time:         {summary['elapsed_seconds']}s")
        print("=" * 60 + "\n")

    def _empty_summary(self, dataset_name: str) -> Dict[str, Any]:
        return {
            "model": "Qwen3-VL-4B-Instruct",
            "dataset": dataset_name,
            "accuracy": 0.0,
            "accuracy_pct": "N/A",
            "num_samples": 0,
            "num_correct": 0,
            "num_errors": 0,
            "elapsed_seconds": 0,
            "evaluated_at": datetime.now().isoformat(),
            "note": "No samples loaded - dataset not available.",
        }

    def compare_with_reference(
        self,
        summary: Dict[str, Any],
        reference: float,
    ) -> Dict[str, Any]:
        """Compare evaluation results with reference accuracy."""
        our_acc = summary["accuracy"] * 100
        diff = our_acc - reference
        comparison = {
            "dataset": summary["dataset"],
            "our_accuracy": f"{our_acc:.2f}%",
            "reference_accuracy": f"{reference:.2f}%",
            "difference": f"{diff:+.2f}%",
            "is_consistent": abs(diff) < 3.0,  # within 3% tolerance
            "possible_reasons": [],
        }

        if abs(diff) >= 3.0:
            if diff < 0:
                comparison["possible_reasons"].extend([
                    "Model serving configuration (temperature, max_tokens, prompt format)",
                    "Dataset preprocessing differences (image resolution, prompt template)",
                    "vLLM quantization or optimization settings",
                    "Model version mismatch (checkpoint differences)",
                ])
            else:
                comparison["possible_reasons"].extend([
                    "Our result exceeds reference - verify evaluation methodology",
                    "Possible differences in answer parsing / matching logic",
                ])

        fpath = os.path.join(self.output_dir,
                             f"{summary['dataset']}_comparison.json")
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(comparison, f, ensure_ascii=False, indent=2)

        return comparison
