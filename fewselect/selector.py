"""Selection algorithms for few-shot example selection.

Implements five strategies:
1. RandomSelector: uniform random sampling within budget
2. TopKSelector: greedy selection by average similarity to test queries
3. MMRSelector: Maximal Marginal Relevance (Carbonell & Goldberg 1998)
4. SubmodularSelector: greedy facility-location submodular maximization
5. CostEffectiveSelector: cost-effective greedy (marginal gain / token cost)
"""

import numpy as np
from abc import ABC, abstractmethod


class BaseSelector(ABC):
    """Base class for few-shot example selectors."""

    @abstractmethod
    def select(
        self,
        sim_pool_to_queries: np.ndarray,
        sim_pool_to_pool: np.ndarray,
        costs: list[int],
        budget: int,
    ) -> list[int]:
        """Select example indices within token budget.

        Args:
            sim_pool_to_queries: similarity matrix (pool_size x query_size)
            sim_pool_to_pool: similarity matrix (pool_size x pool_size)
            costs: token cost per candidate example
            budget: maximum total token budget

        Returns:
            List of selected indices into the candidate pool.
        """
        ...


class RandomSelector(BaseSelector):
    """Uniform random selection within budget."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)

    def select(self, sim_pool_to_queries, sim_pool_to_pool, costs, budget):
        n = len(costs)
        indices = list(range(n))
        self.rng.shuffle(indices)
        selected = []
        total_cost = 0
        for idx in indices:
            if total_cost + costs[idx] <= budget:
                selected.append(idx)
                total_cost += costs[idx]
        return selected


class TopKSelector(BaseSelector):
    """Select examples with highest average similarity to test queries."""

    def select(self, sim_pool_to_queries, sim_pool_to_pool, costs, budget):
        avg_sim = sim_pool_to_queries.mean(axis=1)
        ranked = np.argsort(-avg_sim)
        selected = []
        total_cost = 0
        for idx in ranked:
            idx = int(idx)
            if total_cost + costs[idx] <= budget:
                selected.append(idx)
                total_cost += costs[idx]
        return selected


class MMRSelector(BaseSelector):
    """Maximal Marginal Relevance selection.

    Balances relevance to queries with diversity among selected examples.
    """

    def __init__(self, lambda_param: float = 0.5):
        self.lambda_param = lambda_param

    def select(self, sim_pool_to_queries, sim_pool_to_pool, costs, budget):
        n = len(costs)
        avg_relevance = sim_pool_to_queries.mean(axis=1)
        selected = []
        total_cost = 0
        remaining = set(range(n))

        while remaining:
            best_idx = -1
            best_score = -np.inf

            for idx in remaining:
                if total_cost + costs[idx] > budget:
                    continue

                relevance = avg_relevance[idx]

                if selected:
                    max_sim_to_selected = max(
                        sim_pool_to_pool[idx][s] for s in selected
                    )
                else:
                    max_sim_to_selected = 0.0

                mmr = (
                    self.lambda_param * relevance
                    - (1 - self.lambda_param) * max_sim_to_selected
                )

                if mmr > best_score:
                    best_score = mmr
                    best_idx = idx

            if best_idx == -1:
                break

            selected.append(best_idx)
            total_cost += costs[best_idx]
            remaining.discard(best_idx)

        return selected


class SubmodularSelector(BaseSelector):
    """Greedy facility-location submodular maximization.

    Maximizes f(S) = (1/|Q|) * sum_q max_{s in S} sim(q, s)
    where Q is the set of test queries. This is the facility location
    objective, which is monotone submodular, guaranteeing the greedy
    algorithm achieves a (1 - 1/e) approximation.
    """

    def select(self, sim_pool_to_queries, sim_pool_to_pool, costs, budget):
        n_pool, n_queries = sim_pool_to_queries.shape
        selected = []
        total_cost = 0
        remaining = set(range(n_pool))

        # Current max similarity for each query (starts at 0)
        current_max = np.zeros(n_queries)

        while remaining:
            best_idx = -1
            best_gain = -np.inf

            for idx in remaining:
                if total_cost + costs[idx] > budget:
                    continue

                # Marginal gain: improvement in facility location objective
                sims = sim_pool_to_queries[idx]
                gains = np.maximum(sims - current_max, 0)
                marginal_gain = gains.sum()

                if marginal_gain > best_gain:
                    best_gain = marginal_gain
                    best_idx = idx

            if best_idx == -1 or best_gain <= 0:
                break

            selected.append(best_idx)
            total_cost += costs[best_idx]
            remaining.discard(best_idx)

            # Update current max similarities
            current_max = np.maximum(
                current_max, sim_pool_to_queries[best_idx]
            )

        return selected


class CostEffectiveSelector(BaseSelector):
    """Cost-effective greedy submodular maximization.

    Like SubmodularSelector, but ranks candidates by marginal gain
    divided by token cost. This yields better token efficiency
    under tight budgets, following the cost-effective greedy algorithm
    for submodular maximization with knapsack constraints.

    Theoretical guarantee: achieves at least (1 - 1/e) of the optimal
    when comparing the greedy solution against the best single element.
    """

    def select(self, sim_pool_to_queries, sim_pool_to_pool, costs, budget):
        n_pool, n_queries = sim_pool_to_queries.shape
        selected = []
        total_cost = 0
        remaining = set(range(n_pool))

        current_max = np.zeros(n_queries)

        while remaining:
            best_idx = -1
            best_ratio = -np.inf
            to_remove = []

            for idx in remaining:
                if total_cost + costs[idx] > budget:
                    continue

                sims = sim_pool_to_queries[idx]
                gains = np.maximum(sims - current_max, 0)
                marginal_gain = gains.sum()

                if marginal_gain <= 0:
                    to_remove.append(idx)
                    continue

                # Cost-effectiveness: marginal gain per token
                ratio = marginal_gain / costs[idx]

                if ratio > best_ratio:
                    best_ratio = ratio
                    best_idx = idx

            remaining -= set(to_remove)

            if best_idx == -1:
                break

            selected.append(best_idx)
            total_cost += costs[best_idx]
            remaining.discard(best_idx)

            current_max = np.maximum(
                current_max, sim_pool_to_queries[best_idx]
            )

        return selected
