"""Demo script for fewselect.

Compares all five selection strategies across multiple token budgets
on the customer support intent classification dataset. Generates:
  - Console output with metrics tables
  - docs/before_after.png with coverage vs budget comparison chart
"""

import json
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fewselect.budget import FewShotPipeline


def load_dataset(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "dataset.json")
    with open(path, "r") as f:
        return json.load(f)


def run_comparison():
    data = load_dataset()
    pool = data["pool"]
    queries = data["test_queries"]

    pipeline = FewShotPipeline(tokenizer_model="gpt-4")

    budgets = [300, 500, 750, 1000, 1500, 2000, 2500, 3000]
    strategies = ["random", "topk", "mmr", "submodular", "cost_effective"]
    strategy_labels = {
        "random": "Random",
        "topk": "Top-K Similarity",
        "mmr": "MMR",
        "submodular": "Submodular Greedy",
        "cost_effective": "Cost-Effective Greedy",
    }

    print("=" * 72)
    print("fewselect: Submodular Few-Shot Example Selection Benchmark")
    print("=" * 72)
    print(f"Pool size: {len(pool)} examples")
    print(f"Test queries: {len(queries)}")
    print(f"Budgets: {budgets}")
    print()

    results = pipeline.compare(pool, queries, budgets, strategies)

    # Compute max achievable coverage (all examples selected)
    max_coverage = results["submodular"][max(budgets)].coverage
    # Use actual max across all strategies/budgets
    for s in strategies:
        for b in budgets:
            max_coverage = max(max_coverage, results[s][b].coverage)

    print(f"Max achievable coverage (all examples): {max_coverage:.4f}")
    print()

    # Print detailed results table with normalized coverage
    print(f"{'Strategy':<22} {'Budget':>6} {'Tokens':>6} {'N':>3} "
          f"{'Coverage':>8} {'Norm%':>6} {'Diversity':>9} {'Eff':>7}")
    print("-" * 72)

    for strategy in strategies:
        for budget in budgets:
            r = results[strategy][budget]
            norm_pct = r.coverage / max_coverage * 100 if max_coverage > 0 else 0
            print(
                f"{strategy_labels[strategy]:<22} {budget:>6} "
                f"{r.total_tokens:>6} {len(r.selected_indices):>3} "
                f"{r.coverage:>8.4f} {norm_pct:>5.1f}% "
                f"{r.diversity:>9.4f} {r.efficiency:>7.4f}"
            )
        print()

    # Print summary
    print("=" * 72)
    print("Normalized Coverage: Cost-Effective Greedy vs Random")
    print("(percentage of maximum achievable coverage)")
    print("=" * 72)
    for budget in budgets:
        cov_random = results["random"][budget].coverage / max_coverage * 100
        cov_ce = results["cost_effective"][budget].coverage / max_coverage * 100
        delta = cov_ce - cov_random
        print(
            f"  Budget {budget:>5} tokens: "
            f"Random={cov_random:5.1f}%, Cost-Effective={cov_ce:5.1f}%, "
            f"Delta={delta:+.1f} pp"
        )

    return results, budgets, strategies, strategy_labels, max_coverage


def generate_chart(results, budgets, strategies, strategy_labels, max_coverage):
    """Generate the before/after comparison chart."""

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    colors = {
        "random": "#999999",
        "topk": "#e07b39",
        "mmr": "#2196F3",
        "submodular": "#7B1FA2",
        "cost_effective": "#1B5E20",
    }
    markers = {
        "random": "o",
        "topk": "s",
        "mmr": "D",
        "submodular": "^",
        "cost_effective": "v",
    }

    # Left panel: Normalized coverage vs Token Budget
    ax1 = axes[0]
    for strategy in strategies:
        coverages = [
            results[strategy][b].coverage / max_coverage * 100
            for b in budgets
        ]
        ax1.plot(
            budgets,
            coverages,
            marker=markers[strategy],
            color=colors[strategy],
            label=strategy_labels[strategy],
            linewidth=2,
            markersize=6,
        )
    ax1.set_xlabel("Token Budget", fontsize=11)
    ax1.set_ylabel("Coverage (% of maximum)", fontsize=11)
    ax1.set_title(
        "Query Coverage vs Token Budget", fontsize=12, fontweight="bold"
    )
    ax1.legend(fontsize=9, loc="lower right")
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 110)

    # Right panel: Bar chart comparing strategies at 500-token budget
    ax2 = axes[1]
    target_budget = 500
    strategy_order = ["random", "topk", "mmr", "submodular", "cost_effective"]
    x = np.arange(len(strategy_order))

    norm_coverages = [
        results[s][target_budget].coverage / max_coverage * 100
        for s in strategy_order
    ]
    token_counts = [
        results[s][target_budget].total_tokens
        for s in strategy_order
    ]

    bars = ax2.bar(
        x,
        norm_coverages,
        color=[colors[s] for s in strategy_order],
        alpha=0.85,
        edgecolor="white",
        linewidth=0.5,
    )

    # Add value labels and token counts
    for i, (bar, tok) in enumerate(zip(bars, token_counts)):
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 1.5,
            f"{height:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            2,
            f"{tok} tok",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="white",
            fontweight="bold",
        )

    ax2.set_xlabel("Strategy", fontsize=11)
    ax2.set_ylabel("Coverage (% of maximum)", fontsize=11)
    ax2.set_title(
        f"Coverage at {target_budget}-Token Budget",
        fontsize=12,
        fontweight="bold",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [strategy_labels[s] for s in strategy_order],
        rotation=25,
        ha="right",
        fontsize=8.5,
    )
    ax2.grid(True, alpha=0.3, axis="y")
    ax2.set_ylim(0, 110)

    plt.tight_layout()

    docs_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs"
    )
    os.makedirs(docs_dir, exist_ok=True)
    chart_path = os.path.join(docs_dir, "before_after.png")
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nChart saved to: {chart_path}")
    return chart_path


def main():
    results, budgets, strategies, strategy_labels, max_cov = run_comparison()
    chart_path = generate_chart(
        results, budgets, strategies, strategy_labels, max_cov
    )

    # Print final summary
    print("\n" + "=" * 72)
    print("Key Takeaway")
    print("=" * 72)

    for target in [500, 1000]:
        cov_random = results["random"][target].coverage
        cov_ce = results["cost_effective"][target].coverage
        tok_random = results["random"][target].total_tokens
        tok_ce = results["cost_effective"][target].total_tokens
        n_random = len(results["random"][target].selected_indices)
        n_ce = len(results["cost_effective"][target].selected_indices)

        pct_random = cov_random / max_cov * 100
        pct_ce = cov_ce / max_cov * 100

        print(
            f"\nAt {target}-token budget:\n"
            f"  Random:          {n_random} examples, {tok_random} tokens, "
            f"coverage={pct_random:.1f}%\n"
            f"  Cost-Effective:  {n_ce} examples, {tok_ce} tokens, "
            f"coverage={pct_ce:.1f}%\n"
            f"  Delta:           {pct_ce - pct_random:+.1f} percentage points"
        )


if __name__ == "__main__":
    main()
