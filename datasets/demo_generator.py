"""Demo dataset generator.

Since the actual VStar and HR-Bench datasets may require registration
or have complex download procedures, this module generates synthetic
samples that demonstrate the full evaluation pipeline.

For REAL evaluation results, download the actual datasets:
- VStar: https://github.com/cambridgeltl/vstar
- HR-Bench: https://github.com/hon9kon9/HR-Bench

Replace the demo data directory with real dataset files.
"""
import json
import os
import random
from typing import List, Optional

# Sample VStar-like questions for demonstration
VSTAR_DEMO_QUESTIONS = [
    {
        "question": "Is there a red umbrella in the image?",
        "answer": "yes",
    },
    {
        "question": "What color is the car in the foreground?",
        "answer": "blue",
    },
    {
        "question": "How many birds are visible on the tree?",
        "answer": "3",
    },
    {
        "question": "Is the person wearing glasses?",
        "answer": "no",
    },
    {
        "question": "What is the brand logo on the bottle?",
        "answer": "Coca-Cola",
    },
    {
        "question": "Is there a clock on the wall?",
        "answer": "yes",
    },
    {
        "question": "What type of animal is sleeping on the couch?",
        "answer": "cat",
    },
    {
        "question": "How many windows are visible in the building?",
        "answer": "6",
    },
    {
        "question": "What is the text on the street sign?",
        "answer": "Stop",
    },
    {
        "question": "Is the traffic light green?",
        "answer": "no",
    },
]

HRBENCH_4K_QUESTIONS = [
    {
        "question": "What is the small text written in the bottom-right corner of the poster?",
        "answer": "Copyright 2024",
    },
    {
        "question": "How many buttons are on the remote control shown in the image?",
        "answer": "24",
    },
    {
        "question": "What color is the book on the top shelf, third from the left?",
        "answer": "green",
    },
    {
        "question": "What brand is shown on the laptop screen?",
        "answer": "Apple",
    },
]

HRBENCH_8K_QUESTIONS = [
    {
        "question": "What is the license plate number of the car in the distance?",
        "answer": "ABC-1234",
    },
    {
        "question": "How many people are visible in the crowd scene?",
        "answer": "42",
    },
    {
        "question": "What time does the small clock on the church tower show?",
        "answer": "3:15",
    },
]


def generate_demo_dataset(
    output_dir: str,
    dataset_name: str,
    questions: List[dict],
    num_samples: int = 10,
) -> str:
    """Generate a demo dataset in the expected format.

    Args:
        output_dir: Directory to write the dataset files.
        dataset_name: Name of the dataset (e.g., 'vstar').
        questions: List of question-answer dicts.
        num_samples: Number of samples to generate.

    Returns:
        Path to the generated JSON file.
    """
    os.makedirs(output_dir, exist_ok=True)
    samples = []
    for i in range(min(num_samples, len(questions))):
        sample = {
            "sample_id": f"{dataset_name}_demo_{i+1:03d}",
            "image": f"demo_{i+1:03d}.jpg",
            "question": questions[i]["question"],
            "answer": questions[i]["answer"],
        }
        samples.append(sample)

    out_path = os.path.join(output_dir, "data.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    print(f"Generated {len(samples)} demo samples at {out_path}")
    return out_path


def setup_demo_data(base_dir: str = "data") -> str:
    """Create demo datasets in the expected directory structure.

    Creates:
        data/vstar/data.json
        data/hrbench/4k/data.json
        data/hrbench/8k/data.json

    Returns:
        Path to the base data directory.
    """
    os.makedirs(base_dir, exist_ok=True)

    # VStar
    vstar_dir = os.path.join(base_dir, "vstar")
    generate_demo_dataset(vstar_dir, "vstar", VSTAR_DEMO_QUESTIONS)

    # HR-Bench 4K
    hr4k_dir = os.path.join(base_dir, "hrbench", "4k")
    generate_demo_dataset(hr4k_dir, "hrbench_4k", HRBENCH_4K_QUESTIONS)

    # HR-Bench 8K
    hr8k_dir = os.path.join(base_dir, "hrbench", "8k")
    generate_demo_dataset(hr8k_dir, "hrbench_8k", HRBENCH_8K_QUESTIONS)

    print(f"\nDemo datasets created at {os.path.abspath(base_dir)}/")
    print("Note: These are demo samples. For real evaluation, download the actual datasets.")
    return base_dir


if __name__ == "__main__":
    setup_demo_data()
