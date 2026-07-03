"""Base dataset interface and registry."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any


@dataclass
class EvalSample:
    """A single evaluation sample."""
    dataset: str
    sample_id: str
    image_path: str
    image_bytes: Optional[bytes] = None  # embedded image data
    question: str = ""
    answer: str = ""           # ground truth
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    """Result for a single sample after inference."""
    dataset: str
    sample_id: str
    image_path: str
    question: str
    prediction: str
    answer: str
    is_correct: bool
    raw_response: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseDataset(ABC):
    """Abstract base class for all evaluation datasets."""

    def __init__(self, data_dir: Optional[str] = None, max_samples: Optional[int] = None):
        self.data_dir = data_dir
        self.max_samples = max_samples
        self._samples: List[EvalSample] = []

    @property
    @abstractmethod
    def name(self) -> str:
        """Dataset name."""
        ...

    @abstractmethod
    def load(self) -> List[EvalSample]:
        """Load dataset and return list of EvalSample objects."""
        ...

    @abstractmethod
    def parse_prediction(self, raw_output: str) -> str:
        """Parse raw model output into a clean prediction string."""
        ...

    @abstractmethod
    def check_correct(self, prediction: str, ground_truth: str) -> bool:
        """Check if prediction matches ground truth."""
        ...

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> EvalSample:
        return self._samples[idx]


# Registry for dataset classes
DATASET_REGISTRY: Dict[str, type] = {}


def register_dataset(name: str):
    """Decorator to register a dataset class."""
    def decorator(cls):
        DATASET_REGISTRY[name] = cls
        return cls
    return decorator


def get_dataset(name: str, **kwargs) -> BaseDataset:
    """Factory function to instantiate a dataset by name.

    Imports dataset modules on demand to populate the registry.
    """
    # Lazy-import dataset modules if registry is empty
    if not DATASET_REGISTRY:
        from . import vstar as _vstar  # noqa: F401
        from . import hrbench as _hrbench  # noqa: F401

    if name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(DATASET_REGISTRY.keys())}")
    return DATASET_REGISTRY[name](**kwargs)
