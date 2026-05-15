"""TF-IDF based similarity computation for few-shot example selection."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class SimilarityEngine:
    """Computes pairwise similarities between texts using TF-IDF and cosine distance."""

    def __init__(self, ngram_range=(1, 3), max_features=10000):
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, texts: list[str]) -> "SimilarityEngine":
        """Fit the TF-IDF model on a corpus of texts."""
        self.vectorizer.fit(texts)
        self._fitted = True
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        """Transform texts into TF-IDF vectors."""
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        return self.vectorizer.transform(texts).toarray()

    def pairwise_similarity(self, texts_a: list[str], texts_b: list[str]) -> np.ndarray:
        """Compute pairwise cosine similarity between two sets of texts.

        Returns a matrix of shape (len(texts_a), len(texts_b)).
        """
        vecs_a = self.transform(texts_a)
        vecs_b = self.transform(texts_b)
        return cosine_similarity(vecs_a, vecs_b)

    def self_similarity(self, texts: list[str]) -> np.ndarray:
        """Compute pairwise similarity within a single set of texts."""
        vecs = self.transform(texts)
        return cosine_similarity(vecs, vecs)
