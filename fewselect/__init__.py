"""fewselect: Submodular few-shot example selection with token budget constraints."""

from fewselect.selector import (
    RandomSelector,
    TopKSelector,
    MMRSelector,
    SubmodularSelector,
    CostEffectiveSelector,
)
from fewselect.similarity import SimilarityEngine
from fewselect.metrics import coverage_score, diversity_score, redundancy_score

__version__ = "0.1.0"

__all__ = [
    "RandomSelector",
    "TopKSelector",
    "MMRSelector",
    "SubmodularSelector",
    "CostEffectiveSelector",
    "SimilarityEngine",
    "coverage_score",
    "diversity_score",
    "redundancy_score",
]
