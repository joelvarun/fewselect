"""Token counting wrapper using tiktoken."""

import tiktoken


class TokenCounter:
    """Counts tokens using a specified tiktoken encoding."""

    def __init__(self, model: str = "gpt-4"):
        self.encoding = tiktoken.encoding_for_model(model)

    def count(self, text: str) -> int:
        """Return the number of tokens in a text string."""
        return len(self.encoding.encode(text))

    def count_example(self, example: dict) -> int:
        """Return token count for a few-shot example (input + output)."""
        total = 0
        if "input" in example:
            total += self.count(example["input"])
        if "output" in example:
            total += self.count(example["output"])
        return total

    def count_batch(self, examples: list[dict]) -> list[int]:
        """Return token counts for a list of examples."""
        return [self.count_example(ex) for ex in examples]
