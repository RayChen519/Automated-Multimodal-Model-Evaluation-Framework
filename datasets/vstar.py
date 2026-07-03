"""VStar / V* dataset loader.

VStar is a visual reasoning benchmark that requires fine-grained
visual perception. The model must locate and identify a specific
object in an image based on a question.

Reference accuracy: 80.10%

Supports two data formats:
1. Parquet: image (dict with 'bytes' key), text (question), label (answer)
2. JSON/JSONL: image path, question, answer, sample_id
"""
import base64
import json
import os
import re
from typing import Optional, List

import pandas as pd

from . import BaseDataset, EvalSample, register_dataset


@register_dataset("vstar")
class VStarDataset(BaseDataset):

    def __init__(self, data_dir: Optional[str] = None, max_samples: Optional[int] = None):
        super().__init__(data_dir=data_dir, max_samples=max_samples)
        self._name = "vstar"

    @property
    def name(self) -> str:
        return self._name

    def load(self) -> List[EvalSample]:
        """Load VStar dataset.

        Priority:
        1. Load from Parquet files (new format)
        2. Load from JSON/JSONL files
        3. Generate demo samples
        """
        # Try Parquet format first
        if self.data_dir:
            parquet_files = self._find_parquet_files(self.data_dir)
            for pf in parquet_files:
                samples = self._load_parquet(pf)
                if samples:
                    self._samples.extend(samples)

            if not self._samples:
                # Fall back to JSON/JSONL
                for fname in ["vstar.json", "vstar.jsonl", "data.json", "data.jsonl"]:
                    fpath = os.path.join(self.data_dir, fname)
                    if os.path.isfile(fpath):
                        self._samples = self._load_json(fpath)
                        break

        if not self._samples:
            print(f"[VStar] No data found at {self.data_dir}. Generating demo samples.")
            self._samples = self._generate_demo_samples()

        if self.max_samples:
            self._samples = self._samples[:self.max_samples]

        print(f"[VStar] Loaded {len(self._samples)} samples.")
        return self._samples

    def _find_parquet_files(self, directory: str) -> List[str]:
        """Find all parquet files in directory recursively."""
        results = []
        for root, dirs, files in os.walk(directory):
            for f in files:
                if f.endswith('.parquet'):
                    results.append(os.path.join(root, f))
        return sorted(results)

    def _load_parquet(self, filepath: str) -> List[EvalSample]:
        """Load samples from a Parquet file.

        Expected columns: image (dict with 'bytes' key), text, label, question_id, category
        """
        try:
            df = pd.read_parquet(filepath)
        except Exception as e:
            print(f"[VStar] Failed to read {filepath}: {e}")
            return []

        samples = []
        for idx, row in df.iterrows():
            # Extract image bytes
            image_bytes = None
            image_data = row.get('image')
            if image_data is not None:
                if isinstance(image_data, dict) and 'bytes' in image_data:
                    image_bytes = image_data['bytes']
                elif isinstance(image_data, bytes):
                    image_bytes = image_data

            # Extract question and answer
            question = str(row.get('text', row.get('question', '')))
            answer = str(row.get('label', row.get('answer', '')))
            sample_id = str(row.get('question_id', row.get('sample_id', f'vstar_{idx}')))

            samples.append(EvalSample(
                dataset=self.name,
                sample_id=sample_id,
                image_path="",
                image_bytes=image_bytes,
                question=question,
                answer=answer,
                metadata={
                    "category": str(row.get('category', '')),
                    "source_file": os.path.basename(filepath),
                }
            ))

        print(f"[VStar] Loaded {len(samples)} samples from {os.path.basename(filepath)}")
        return samples

    def _load_json(self, filepath: str) -> List[EvalSample]:
        """Load from JSON/JSONL file."""
        samples = []
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content.startswith("["):
                data = json.loads(content)
            else:
                data = [json.loads(line) for line in content.split("\n") if line.strip()]

        base_dir = os.path.dirname(filepath)
        img_dir = os.path.join(base_dir, "images")
        for item in data:
            img_name = item.get("image", item.get("image_path", ""))
            img_path = ""
            if img_name:
                candidate = os.path.join(img_dir, img_name)
                if os.path.isfile(candidate):
                    img_path = candidate
                else:
                    candidate = os.path.join(base_dir, img_name)
                    img_path = candidate if os.path.isfile(candidate) else ""

            samples.append(EvalSample(
                dataset=self.name,
                sample_id=item.get("sample_id", item.get("id", str(len(samples)))),
                image_path=img_path,
                question=item.get("question", item.get("text", "")),
                answer=str(item.get("answer", item.get("label", ""))),
                metadata={k: v for k, v in item.items()
                          if k not in ("image", "image_path", "question", "text",
                                       "answer", "label", "sample_id", "id")}
            ))
        return samples

    def _generate_demo_samples(self) -> List[EvalSample]:
        """Generate demo samples for pipeline testing."""
        return [
            EvalSample(
                dataset=self.name,
                sample_id="vstar_demo_001",
                image_path="",
                question="Is there a clock on the wall?",
                answer="yes",
                metadata={"note": "demo sample"}
            ),
        ]

    def parse_prediction(self, raw_output: str) -> str:
        """Parse the model's raw output into a clean answer string."""
        cleaned = raw_output.strip()
        # Remove common prefixes
        for prefix in ["Answer:", "answer:", "A:", "The answer is", "the answer is"]:
            if cleaned.lower().startswith(prefix.lower()):
                cleaned = cleaned[len(prefix):].strip()
        # Remove trailing punctuation
        cleaned = cleaned.rstrip(".,;:!? ")
        # Take the first meaningful line
        cleaned = cleaned.split("\n")[0].strip()
        return cleaned

    def check_correct(self, prediction: str, ground_truth: str) -> bool:
        """Check if prediction matches ground truth.

        For VStar, answers are typically short (yes/no, color, count, object name).
        Uses fuzzy matching.
        """
        pred = prediction.lower().strip().rstrip(".,;:!?")
        gt = ground_truth.lower().strip().rstrip(".,;:!?")

        if pred == gt:
            return True
        if gt in pred or pred in gt:
            return True
        if gt in ("yes", "no") and gt in pred.split():
            return True
        # Numeric match
        if gt.isdigit() and re.search(rf'\b{gt}\b', pred):
            return True

        return False
