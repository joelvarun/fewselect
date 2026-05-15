"""Evaluation metrics for few-shot example selection quality."""

import numpy as np


def coverage_score(
    sim_pool_to_queries: np.ndarray,
    selected_indices: list[int],
) -> float:
    """Facility location coverage: average max similarity from each query
    to its nearest selected example.

    Returns a value in [0, 1] where 1 means every query has an identical
    match in the selected set.
    """
    if not selected_indices:
        return 0.0
    selected_sims = sim_pool_to_queries[selected_indices]  # (k, n_queries)
    max_per_query = selected_sims.max(axis=0)  # (n_queries,)
    return float(max_per_query.mean())


def diversity_score(
    sim_pool_to_pool: np.ndarray,
    selected_indices: list[int],
) -> float:
    """Average pairwise distance among selected examples.

    Returns a value in [0, 1] where 1 means all selected examples are
    maximally dissimilar. Computed as 1 - average pairwise similarity.
    """
    if len(selected_indices) < 2:
        return 1.0
    sub_sim = sim_pool_to_pool[np.ix_(selected_indices, selected_indices)]
    n = len(selected_indices)
    # Extract upper triangle (excluding diagonal)
    triu_indices = np.triu_indices(n, k=1)
    pairwise_sims = sub_sim[triu_indices]
    return float(1.0 - pairwise_sims.mean())


def redundancy_score(
    sim_pool_to_pool: np.ndarray,
    selected_indices: list[int],
    threshold: float = 0.7,
) -> float:
    """Fraction of selected examples that are redundant.

    An example is redundant if another selected example has similarity
    above the threshold to it. Lower is better.
    """
    if len(selected_indices) < 2:
        return 0.0
    sub_sim = sim_pool_to_pool[np.ix_(selected_indices, selected_indices)]
    n = len(selected_indices)
    redundant = 0
    for i in range(n):
        for j in range(n):
            if i != j and sub_sim[i, j] > threshold:
                redundant += 1
                break
    return redundant / n


def token_efficiency(coverage: float, token_count: int) -> float:
    """Coverage per 1000 tokens. Higher is better."""
    if token_count == 0:
        return 0.0
    return coverage / token_count * 1000
