"""Budget-constrained selection pipeline.

Combines similarity computation, selection algorithm, and evaluation
into a single pipeline that respects token budget constraints.
"""

from fewselect.similarity import SimilarityEngine
from fewselect.tokenizer import TokenCounter
from fewselect.selector import (
    BaseSelector,
    RandomSelector,
    TopKSelector,
    MMRSelector,
    SubmodularSelector,
    CostEffectiveSelector,
)
from fewselect.metrics import (
    coverage_score,
    diversity_score,
    redundancy_score,
    token_efficiency,
)


class SelectionResult:
    """Container for selection results and metrics."""

    def __init__(
        self,
        selected_indices: list[int],
        selected_examples: list[dict],
        total_tokens: int,
        coverage: float,
        diversity: float,
        redundancy: float,
        efficiency: float,
    ):
        self.selected_indices = selected_indices
        self.selected_examples = selected_examples
        self.total_tokens = total_tokens
        self.coverage = coverage
        self.diversity = diversity
        self.redundancy = redundancy
        self.efficiency = efficiency

    def __repr__(self):
        return (
            f"SelectionResult(n={len(self.selected_indices)}, "
            f"tokens={self.total_tokens}, "
            f"coverage={self.coverage:.4f}, "
            f"diversity={self.diversity:.4f}, "
            f"redundancy={self.redundancy:.4f}, "
            f"efficiency={self.efficiency:.4f})"
        )


class FewShotPipeline:
    """End-to-end pipeline for budget-constrained few-shot example selection."""

    STRATEGIES = {
        "random": RandomSelector,
        "topk": TopKSelector,
        "mmr": MMRSelector,
        "submodular": SubmodularSelector,
        "cost_effective": CostEffectiveSelector,
    }

    def __init__(self, tokenizer_model: str = "gpt-4"):
        self.sim_engine = SimilarityEngine()
        self.token_counter = TokenCounter(model=tokenizer_model)

    def run(
        self,
        pool: list[dict],
        queries: list[str],
        budget: int,
        strategy: str = "cost_effective",
        **strategy_kwargs,
    ) -> SelectionResult:
        """Run selection pipeline.

        Args:
            pool: list of example dicts with 'input' and 'output' keys
            queries: list of test query strings
            budget: maximum token budget for selected examples
            strategy: one of 'random', 'topk', 'mmr', 'submodular', 'cost_effective'

        Returns:
            SelectionResult with selected examples and metrics.
        """
        if strategy not in self.STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}'. "
                f"Choose from: {list(self.STRATEGIES.keys())}"
            )

        # Compute token costs
        costs = self.token_counter.count_batch(pool)

        # Build text representations for similarity (input only, since
        # queries should match against the question, not the response)
        pool_texts = [ex["input"] for ex in pool]
        all_texts = pool_texts + queries

        # Fit similarity engine on all texts
        self.sim_engine.fit(all_texts)

        # Compute similarity matrices
        sim_pool_to_queries = self.sim_engine.pairwise_similarity(
            pool_texts, queries
        )
        sim_pool_to_pool = self.sim_engine.self_similarity(pool_texts)

        # Run selection
        selector_cls = self.STRATEGIES[strategy]
        if strategy == "mmr":
            selector = selector_cls(**strategy_kwargs)
        elif strategy == "random":
            seed = strategy_kwargs.get("seed", 42)
            selector = selector_cls(seed=seed)
        else:
            selector = selector_cls()

        selected_indices = selector.select(
            sim_pool_to_queries, sim_pool_to_pool, costs, budget
        )

        # Compute metrics
        cov = coverage_score(sim_pool_to_queries, selected_indices)
        div = diversity_score(sim_pool_to_pool, selected_indices)
        red = redundancy_score(sim_pool_to_pool, selected_indices)
        total_tokens = sum(costs[i] for i in selected_indices)
        eff = token_efficiency(cov, total_tokens)

        return SelectionResult(
            selected_indices=selected_indices,
            selected_examples=[pool[i] for i in selected_indices],
            total_tokens=total_tokens,
            coverage=cov,
            diversity=div,
            redundancy=red,
            efficiency=eff,
        )

    def compare(
        self,
        pool: list[dict],
        queries: list[str],
        budgets: list[int],
        strategies: list[str] | None = None,
    ) -> dict[str, dict[int, SelectionResult]]:
        """Compare multiple strategies across multiple budgets.

        Returns nested dict: results[strategy][budget] = SelectionResult
        """
        if strategies is None:
            strategies = list(self.STRATEGIES.keys())

        # Precompute shared data
        costs = self.token_counter.count_batch(pool)
        pool_texts = [ex["input"] for ex in pool]
        all_texts = pool_texts + queries
        self.sim_engine.fit(all_texts)
        sim_pq = self.sim_engine.pairwise_similarity(pool_texts, queries)
        sim_pp = self.sim_engine.self_similarity(pool_texts)

        results = {}
        for strategy in strategies:
            results[strategy] = {}
            for budget in budgets:
                selector_cls = self.STRATEGIES[strategy]
                if strategy == "random":
                    selector = selector_cls(seed=42)
                elif strategy == "mmr":
                    selector = selector_cls(lambda_param=0.5)
                else:
                    selector = selector_cls()

                selected = selector.select(sim_pq, sim_pp, costs, budget)

                cov = coverage_score(sim_pq, selected)
                div = diversity_score(sim_pp, selected)
                red = redundancy_score(sim_pp, selected)
                total_tokens = sum(costs[i] for i in selected)
                eff = token_efficiency(cov, total_tokens)

                results[strategy][budget] = SelectionResult(
                    selected_indices=selected,
                    selected_examples=[pool[i] for i in selected],
                    total_tokens=total_tokens,
                    coverage=cov,
                    diversity=div,
                    redundancy=red,
                    efficiency=eff,
                )

        return results
