"""HR-Bench dataset loader.

HR-Bench (High-Resolution Benchmark) tests VL models on high-resolution
images at 4K and 8K resolutions. The benchmark evaluates the model's
ability to perceive fine details in large images.

This is a MULTIPLE-CHOICE benchmark: each question has options A/B/C/D
and the correct answer is one of these letters.

Reference accuracy:
    - HR-Bench 4K: 78.30%
    - HR-Bench 8K: 72.90%

Parquet format columns:
    index, answer (A/B/C/D), question, A, B, C, D,
    category, cycle_category, image (base64 string)
"""
import base64
import json
import os
import re
from typing import Optional, List

import pandas as pd

from . import BaseDataset, EvalSample, register_dataset


class HRBenchBase(BaseDataset):
    """Base class for HR-Bench datasets (4K and 8K variants)."""

    def __init__(self, data_dir: Optional[str] = None, max_samples: Optional[int] = None,
                 resolution: str = "4k"):
        super().__init__(data_dir=data_dir, max_samples=max_samples)
        self.resolution = resolution
        self._name = f"hrbench_{resolution}"

    @property
    def name(self) -> str:
        return self._name

    def load(self) -> List[EvalSample]:
        """Load HR-Bench dataset from Parquet or JSON files."""
        if self.data_dir:
            parquet_files = self._find_parquet_files(self.data_dir)
            # Filter by resolution in filename
            matching = [p for p in parquet_files if self.resolution in os.path.basename(p).lower()]
            if not matching:
                matching = parquet_files  # use all found

            for pf in matching:
                samples = self._load_parquet(pf)
                if samples:
                    self._samples.extend(samples)

            if not self._samples:
                # Fall back to JSON
                self._samples = self._load_json_dir(self.data_dir)

        if not self._samples:
            print(f"[HR-Bench {self.resolution.upper()}] No data found. Generating demo samples.")
            self._samples = self._generate_demo_samples()

        if self.max_samples:
            self._samples = self._samples[:self.max_samples]

        print(f"[HR-Bench {self.resolution.upper()}] Loaded {len(self._samples)} samples.")
        return self._samples

    def _find_parquet_files(self, directory: str) -> List[str]:
        """Find all parquet files in directory recursively."""
        results = []
        if os.path.isfile(directory) and directory.endswith('.parquet'):
            return [directory]
        if os.path.isdir(directory):
            for root, dirs, files in os.walk(directory):
                for f in files:
                    if f.endswith('.parquet'):
                        results.append(os.path.join(root, f))
        return sorted(results)

    def _load_parquet(self, filepath: str) -> List[EvalSample]:
        """Load samples from a Parquet file.

        Expected columns: image (base64 string), question, answer, A, B, C, D, ...
        """
        try:
            df = pd.read_parquet(filepath)
        except Exception as e:
            print(f"[HR-Bench] Failed to read {filepath}: {e}")
            return []

        # Filter by cycle_category if present (some parquets have train/test split)
        if 'cycle_category' in df.columns:
            # Use all data for evaluation
            pass

        samples = []
        for idx, row in df.iterrows():
            # Extract image (base64-encoded JPEG string)
            image_bytes = None
            image_data = row.get('image')
            if image_data is not None:
                if isinstance(image_data, str):
                    # It's a base64 string
                    try:
                        image_bytes = base64.b64decode(image_data)
                    except Exception:
                        image_bytes = image_data.encode('utf-8') if isinstance(image_data, str) else image_data
                elif isinstance(image_data, bytes):
                    image_bytes = image_data
                elif isinstance(image_data, dict) and 'bytes' in image_data:
                    image_bytes = image_data['bytes']

            # Build the full question with options
            question_text = str(row.get('question', ''))
            options = {}
            for opt in ['A', 'B', 'C', 'D']:
                if opt in row and pd.notna(row[opt]):
                    options[opt] = str(row[opt])

            # Construct the prompt with question + options
            full_question = question_text
            if options:
                full_question += "\n"
                for opt_letter in sorted(options.keys()):
                    full_question += f"{opt_letter}. {options[opt_letter]}\n"
                full_question += "\nAnswer with the correct option letter (A, B, C, or D)."

            answer = str(row.get('answer', ''))  # A, B, C, or D
            sample_id = str(row.get('index', idx))

            samples.append(EvalSample(
                dataset=self.name,
                sample_id=sample_id,
                image_path="",
                image_bytes=image_bytes,
                question=full_question,
                answer=answer,
                metadata={
                    "options": options,
                    "category": str(row.get('category', '')),
                    "resolution": self.resolution,
                    "source_file": os.path.basename(filepath),
                }
            ))

        print(f"[HR-Bench {self.resolution.upper()}] Loaded {len(samples)} samples from "
              f"{os.path.basename(filepath)}")
        return samples

    def _load_json_dir(self, directory: str) -> List[EvalSample]:
        """Fallback JSON loading."""
        samples = []
        for fname in ["questions.json", "data.json"]:
            fpath = os.path.join(directory, fname)
            if os.path.isfile(fpath):
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content.startswith("["):
                        data = json.loads(content)
                    else:
                        data = [json.loads(line) for line in content.split("\n") if line.strip()]
                for item in data:
                    samples.append(EvalSample(
                        dataset=self.name,
                        sample_id=item.get("sample_id", item.get("id", str(len(samples)))),
                        image_path=item.get("image", item.get("image_path", "")),
                        question=item.get("question", ""),
                        answer=str(item.get("answer", "")),
                        metadata={"resolution": self.resolution}
                    ))
                break
        return samples

    def _generate_demo_samples(self) -> List[EvalSample]:
        """Generate demo samples for testing."""
        return [
            EvalSample(
                dataset=self.name,
                sample_id=f"hrbench_{self.resolution}_demo_001",
                image_path="",
                question="What is the text written on the sign?\nA. Exit\nB. Enter\nC. Stop\nD. Go\n\nAnswer with the correct option letter (A, B, C, or D).",
                answer="A",
                metadata={"resolution": self.resolution, "note": "demo sample"}
            ),
        ]

    def parse_prediction(self, raw_output: str) -> str:
        """Parse raw output to extract the option letter (A/B/C/D)."""
        cleaned = raw_output.strip()

        # Direct single letter
        if len(cleaned) == 1 and cleaned.upper() in 'ABCD':
            return cleaned.upper()

        # Common patterns
        for pattern in [
            r'\b([A-D])\b',           # standalone letter A-D
            r'option\s*([A-D])',       # "option A"
            r'answer\s*(?:is\s*)?([A-D])',  # "answer is A"
            r'answer:\s*([A-D])',      # "answer: A"
            r'\(([A-D])\)',            # "(A)"
        ]:
            match = re.search(pattern, cleaned, re.IGNORECASE)
            if match:
                return match.group(1).upper()

        # Try to find the answer text matching any option
        # (just return the first letter found)
        for c in cleaned.upper():
            if c in 'ABCD':
                return c

        # Fallback: take first character if it's A-D
        first_char = cleaned.strip()[0].upper()
        if first_char in 'ABCD':
            return first_char

        return cleaned[:50]  # return truncated text

    def check_correct(self, prediction: str, ground_truth: str) -> bool:
        """Check if predicted option letter matches ground truth."""
        pred = prediction.strip().upper()
        gt = ground_truth.strip().upper()

        # Extract just the option letter
        pred_letter = None
        if len(pred) == 1 and pred in 'ABCD':
            pred_letter = pred
        else:
            match = re.search(r'\b([A-D])\b', pred)
            if match:
                pred_letter = match.group(1)
            elif pred and pred[0] in 'ABCD':
                pred_letter = pred[0]

        gt_letter = None
        if len(gt) == 1 and gt in 'ABCD':
            gt_letter = gt
        else:
            match = re.search(r'\b([A-D])\b', gt)
            if match:
                gt_letter = match.group(1)

        if pred_letter and gt_letter:
            return pred_letter == gt_letter

        # Fuzzy fallback
        return gt in pred or pred in gt


@register_dataset("hrbench_4k")
class HRBench4KDataset(HRBenchBase):
    def __init__(self, data_dir: Optional[str] = None, max_samples: Optional[int] = None):
        super().__init__(data_dir=data_dir, max_samples=max_samples, resolution="4k")


@register_dataset("hrbench_8k")
class HRBench8KDataset(HRBenchBase):
    def __init__(self, data_dir: Optional[str] = None, max_samples: Optional[int] = None):
        super().__init__(data_dir=data_dir, max_samples=max_samples, resolution="8k")
