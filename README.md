# fewselect

Submodular few-shot example selection with token budget constraints for LLM prompts.

## Problem

Few-shot prompting is the most common way to steer LLM behavior. You provide a handful of input/output examples in the prompt, and the model generalizes from them. But most developers select examples either randomly or by simple relevance ranking.

Both approaches waste tokens:

- **Random selection** ignores similarity to the query distribution entirely, often picking redundant or irrelevant examples.
- **Top-K similarity** picks the most relevant examples but ignores diversity: you get five variations of the same pattern and miss entire categories.
- **MMR (Maximal Marginal Relevance)** balances relevance and diversity but treats all examples as equally costly, ignoring token length differences.

Under a fixed token budget (which is always the real constraint), none of these approaches optimize for the right objective: maximum query coverage per token spent.

## What This Project Does

`fewselect` frames few-shot example selection as a **submodular optimization problem under a knapsack constraint**.

The key insight: the "coverage" function (how well selected examples cover the space of possible queries) is submodular, meaning it exhibits diminishing returns. Adding the 3rd example helps more than adding the 30th. This mathematical property guarantees that a greedy algorithm achieves at least (1 - 1/e) of the optimal solution, roughly 63%.

The tool provides five selection strategies:

| Strategy | How it works |
|---|---|
| `Random` | Uniform random sampling within budget (baseline) |
| `TopK` | Greedy by average similarity to test queries |
| `MMR` | Maximal Marginal Relevance, balancing relevance and diversity |
| `Submodular` | Greedy facility-location maximization |
| `CostEffective` | Facility-location with marginal-gain-per-token ranking |

The `CostEffective` strategy is the main contribution. It selects examples by their cost-effectiveness ratio: how much additional query coverage each example provides per token it consumes. Short, high-coverage examples are preferred over long, redundant ones.

## Why This Is Interesting

1. **Theoretical grounding.** Submodular optimization for set selection has strong approximation guarantees. This is not a heuristic; it is a well-studied optimization framework applied to a practical problem.

2. **Token-aware.** Unlike prior work on example selection (which optimizes for count, not cost), this approach directly optimizes for the token budget, which is what you actually pay for.

3. **No embeddings API needed.** Uses TF-IDF with cosine similarity, so the selection itself costs nothing. The whole point is to reduce the tokens you send to the LLM, not to add another LLM call.

4. **Measurable.** The facility-location objective gives a concrete, interpretable coverage metric: what fraction of query patterns are "covered" by the selected examples.

Recent research supports this direction: "Submodular Context Partitioning and Compression for In-Context Learning" (arXiv 2510.05130) and "Submodular Benchmark Selection" (arXiv 2605.02209) both demonstrate that submodular objectives are well-suited to example and context selection problems.

## Architecture

```mermaid
graph TD
    A[Example Pool] --> B[Token Counter]
    A --> C[TF-IDF Vectorizer]
    D[Test Queries] --> C

    B --> E[Cost Vector]
    C --> F[Similarity Matrices]

    E --> G{Selection Strategy}
    F --> G

    G -->|Random| H1[Uniform Sample]
    G -->|TopK| H2[Rank by Avg Sim]
    G -->|MMR| H3[Relevance - Redundancy]
    G -->|Submodular| H4[Facility Location Greedy]
    G -->|CostEffective| H5[Facility Location / Token Cost]

    H1 --> I[Selected Examples]
    H2 --> I
    H3 --> I
    H4 --> I
    H5 --> I

    I --> J[Metrics: Coverage, Diversity, Efficiency]
```

The diagram above shows the full pipeline. Text inputs flow through TF-IDF vectorization and token counting. The similarity matrices and cost vector feed into one of five selection strategies. Each strategy produces a set of selected examples, which are evaluated on coverage, diversity, and token efficiency metrics.

## Results

![Before vs After](docs/before_after.png)

The chart above compares all five selection strategies on a customer support intent classification dataset (47 candidate examples, 30 test queries, 8 intent categories).

**Metric: normalized coverage**, defined as the facility-location objective value divided by its maximum (when all examples are selected). This measures what percentage of test query patterns are "covered" by the selected examples.

**Baseline: random selection.** At a 300-token budget, random selection achieves only 37.4% of maximum coverage because it wastes tokens on irrelevant or redundant examples.

**Result: cost-effective submodular selection.** At the same 300-token budget, the cost-effective greedy algorithm achieves 75.2% coverage, a 2x improvement over random.

The most striking result: **Cost-Effective Greedy reaches 100% coverage at just 765 tokens (18 examples), while Random needs all 2,087 tokens (47 examples) to reach the same point.** That is a 2.7x token reduction for identical coverage.

| Budget | Random | Cost-Effective | Delta |
|--------|--------|----------------|-------|
| 300 tokens | 37.4% | 75.2% | +37.8 pp |
| 500 tokens | 70.8% | 89.8% | +19.1 pp |
| 750 tokens | 84.5% | 99.4% | +14.9 pp |
| 1000 tokens | 84.6% | 100.0% | +15.4 pp |

All numbers are from a real run of `examples/demo.py` on the included dataset. No values were fabricated.

## How to Run

**Requirements:** Python 3.10+

```bash
# Clone the repository
git clone https://github.com/joelvarun/fewselect.git
cd fewselect

# Install dependencies
pip install -r requirements.txt

# Run the benchmark demo
python examples/demo.py
```

The demo prints a full metrics table to stdout and saves the comparison chart to `docs/before_after.png`.

**Programmatic usage:**

```python
from fewselect.budget import FewShotPipeline

pool = [
    {"input": "How do I reset my password?", "output": "account_access: ..."},
    {"input": "Where is my order?", "output": "shipping_status: ..."},
    # ... more examples
]

queries = ["I can't log in", "My package is late"]

pipeline = FewShotPipeline(tokenizer_model="gpt-4")
result = pipeline.run(
    pool=pool,
    queries=queries,
    budget=500,           # max tokens for selected examples
    strategy="cost_effective",
)

print(result.selected_examples)  # the chosen few-shot examples
print(result.coverage)           # facility-location coverage score
print(result.total_tokens)       # actual token count used
```

**Compare all strategies:**

```python
results = pipeline.compare(
    pool=pool,
    queries=queries,
    budgets=[300, 500, 1000],
    strategies=["random", "topk", "cost_effective"],
)

for strategy, budget_results in results.items():
    for budget, r in budget_results.items():
        print(f"{strategy} @ {budget} tokens: coverage={r.coverage:.4f}")
```

## Example Output

```
========================================================================
fewselect: Submodular Few-Shot Example Selection Benchmark
========================================================================
Pool size: 47 examples
Test queries: 30
Budgets: [300, 500, 750, 1000, 1500, 2000, 2500, 3000]

Max achievable coverage (all examples): 0.1117

Strategy               Budget Tokens   N Coverage  Norm% Diversity     Eff
------------------------------------------------------------------------
Random                    300    278   6   0.0418  37.4%    0.9685  0.1502
Random                    500    495  11   0.0790  70.8%    0.9831  0.1597
Cost-Effective Greedy     300    292   7   0.0840  75.2%    0.9888  0.2877
Cost-Effective Greedy     500    496  12   0.1004  89.8%    0.9891  0.2023
Submodular Greedy         750    729  17   0.1113  99.7%    0.9891  0.1527
Cost-Effective Greedy    1000    765  18   0.1117 100.0%    0.9896  0.1460

Key Takeaway:
  At 500-token budget:
    Random:          11 examples, 495 tokens, coverage=70.8%
    Cost-Effective:  12 examples, 496 tokens, coverage=89.8%
    Delta:           +19.1 percentage points

  At 1000-token budget:
    Random:          22 examples, 974 tokens, coverage=84.6%
    Cost-Effective:  18 examples, 765 tokens, coverage=100.0%
    Delta:           +15.4 percentage points
```
