"""Sparse TF-IDF embeddings; no pretrained model is downloaded."""

import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol

from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class TfidfEmbedding:
    article_id: int
    terms: tuple[tuple[str, float], ...]
    dimension: int
    model_version: str
    content_hash: str

    def __post_init__(self) -> None:
        if self.article_id <= 0:
            raise ValueError("article_id must be positive")
        if self.dimension < 1:
            raise ValueError("dimension must be positive")
        if not self.model_version.strip():
            raise ValueError("model_version must not be blank")
        if not self.content_hash.strip():
            raise ValueError("content_hash must not be blank")
        terms = [term for term, _ in self.terms]
        if len(set(terms)) != len(terms):
            raise ValueError("embedding terms must be unique")
        if any(not math.isfinite(value) or value < 0.0 for _, value in self.terms):
            raise ValueError("embedding weights must be finite and nonnegative")
        if len(self.terms) > self.dimension:
            raise ValueError("embedding cannot contain more terms than its dimension")


def cosine_similarity(left: TfidfEmbedding, right: TfidfEmbedding) -> float:
    """Compute cosine similarity from sparse terms after checking vector identity."""
    if left.model_version != right.model_version or left.dimension != right.dimension:
        raise ValueError("embeddings must use the same model version and dimension")
    left_values = dict(left.terms)
    right_values = dict(right.terms)
    left_norm = math.sqrt(sum(value * value for value in left_values.values()))
    right_norm = math.sqrt(sum(value * value for value in right_values.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    dot = sum(value * right_values.get(term, 0.0) for term, value in left_values.items())
    return max(0.0, min(1.0, dot / (left_norm * right_norm)))


class TfidfEmbedder:
    """Fit a versioned word n-gram vocabulary and emit normalized sparse vectors."""

    def __init__(
        self,
        *,
        model_version: str = "tfidf-word-1-2gram-v1",
        max_features: int = 5000,
    ) -> None:
        if not model_version.strip():
            raise ValueError("model_version must not be blank")
        if max_features < 1:
            raise ValueError("max_features must be positive")
        self.model_version = model_version
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            max_features=max_features,
            norm="l2",
            token_pattern=r"(?u)\b\w+\b",
        )
        self._dimension: int | None = None
        self._fitted_version: str | None = None

    @staticmethod
    def _ordered_documents(
        documents: Mapping[int, str] | Iterable[tuple[int, str]],
    ) -> list[tuple[int, str]]:
        items = list(documents.items()) if isinstance(documents, Mapping) else list(documents)
        if not items:
            raise ValueError("at least one document is required")
        article_ids = [article_id for article_id, _ in items]
        if any(article_id <= 0 for article_id in article_ids):
            raise ValueError("article IDs must be positive")
        if len(set(article_ids)) != len(article_ids):
            raise ValueError("article IDs must be unique")
        if any(not text.strip() for _, text in items):
            raise ValueError("documents must contain non-whitespace text")
        return sorted(items, key=lambda item: item[0])

    @staticmethod
    def _hash_text(text: str) -> str:
        normalized = " ".join(text.casefold().split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def fit_transform(
        self,
        documents: Mapping[int, str] | Iterable[tuple[int, str]],
    ) -> tuple[TfidfEmbedding, ...]:
        """Fit on the supplied corpus and return embeddings in article-ID order."""
        items = self._ordered_documents(documents)
        matrix = self._vectorizer.fit_transform([text for _, text in items])
        vocabulary = self._vectorizer.get_feature_names_out()
        self._dimension = len(vocabulary)
        digest = hashlib.sha256()
        digest.update("\n".join(str(term) for term in vocabulary).encode("utf-8"))
        digest.update(self._vectorizer.idf_.tobytes(order="C"))
        self._fitted_version = f"{self.model_version}:{digest.hexdigest()[:12]}"
        output: list[TfidfEmbedding] = []
        for row_index, (article_id, text) in enumerate(items):
            row = matrix.getrow(row_index)
            terms = tuple(
                sorted(
                    (str(vocabulary[column]), float(value))
                    for column, value in zip(row.indices, row.data, strict=True)
                )
            )
            output.append(
                TfidfEmbedding(
                    article_id=article_id,
                    terms=terms,
                    dimension=self._dimension,
                    model_version=self._fitted_version,
                    content_hash=self._hash_text(text),
                )
            )
        return tuple(output)

    def transform(self, article_id: int, text: str) -> TfidfEmbedding:
        """Transform a later document using the already-fitted vocabulary."""
        if self._dimension is None or self._fitted_version is None:
            raise RuntimeError("fit_transform must be called before transform")
        if article_id <= 0:
            raise ValueError("article_id must be positive")
        if not text.strip():
            raise ValueError("document must contain non-whitespace text")
        row = self._vectorizer.transform([text]).getrow(0)
        vocabulary = self._vectorizer.get_feature_names_out()
        terms = tuple(
            sorted(
                (str(vocabulary[column]), float(value))
                for column, value in zip(row.indices, row.data, strict=True)
            )
        )
        return TfidfEmbedding(
            article_id=article_id,
            terms=terms,
            dimension=self._dimension,
            model_version=self._fitted_version,
            content_hash=self._hash_text(text),
        )


class EmbeddingProvider(Protocol):
    def fit_transform(
        self,
        documents: Mapping[int, str] | Iterable[tuple[int, str]],
    ) -> tuple[TfidfEmbedding, ...]: ...

    def transform(self, article_id: int, text: str) -> TfidfEmbedding: ...


@dataclass(frozen=True)
class EmbeddingOutcome:
    article_id: int
    embedding: TfidfEmbedding | None
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.embedding is not None


class EmbeddingService:
    """Isolate embedding-provider failures and return one explicit outcome per article."""

    def __init__(self, provider: EmbeddingProvider | None = None) -> None:
        self.provider = provider if provider is not None else TfidfEmbedder()

    def fit_transform(
        self,
        documents: Mapping[int, str] | Iterable[tuple[int, str]],
    ) -> tuple[EmbeddingOutcome, ...]:
        items = list(documents.items()) if isinstance(documents, Mapping) else list(documents)
        if not items:
            return ()
        if any(not isinstance(text, str) for _, text in items):
            raise ValueError("documents must be strings")
        ids = [article_id for article_id, _ in items]
        if any(not isinstance(article_id, int) or article_id <= 0 for article_id in ids):
            raise ValueError("article IDs must be positive integers")
        if len(set(ids)) != len(ids):
            raise ValueError("article IDs must be unique")

        outcomes: dict[int, EmbeddingOutcome] = {}
        valid = [(article_id, text) for article_id, text in items if text.strip()]
        for article_id, text in items:
            if not text.strip():
                outcomes[article_id] = EmbeddingOutcome(
                    article_id, None, "document contains no non-whitespace text"
                )
        if valid:
            try:
                embeddings = self.provider.fit_transform(valid)
            except Exception as error:
                detail = f"embedding provider failed: {type(error).__name__}: {error}"
                outcomes.update(
                    (article_id, EmbeddingOutcome(article_id, None, detail))
                    for article_id, _ in valid
                )
            else:
                returned = {embedding.article_id: embedding for embedding in embeddings}
                if (
                    len(returned) != len(embeddings)
                    or set(returned) != {article_id for article_id, _ in valid}
                ):
                    detail = "embedding provider returned unexpected or duplicate article IDs"
                    outcomes.update(
                        (article_id, EmbeddingOutcome(article_id, None, detail))
                        for article_id, _ in valid
                    )
                    return tuple(outcomes[article_id] for article_id, _ in items)
                for article_id, _ in valid:
                    embedding = returned.get(article_id)
                    outcomes[article_id] = (
                        EmbeddingOutcome(article_id, embedding)
                        if embedding is not None
                        else EmbeddingOutcome(
                            article_id, None, "embedding provider omitted the article"
                        )
                    )
        return tuple(outcomes[article_id] for article_id, _ in items)

    def transform(self, article_id: int, text: str) -> EmbeddingOutcome:
        if not isinstance(article_id, int) or article_id <= 0:
            raise ValueError("article ID must be positive")
        if not isinstance(text, str):
            raise ValueError("document must be a string")
        if not text.strip():
            return EmbeddingOutcome(
                article_id, None, "document contains no non-whitespace text"
            )
        try:
            return EmbeddingOutcome(article_id, self.provider.transform(article_id, text))
        except Exception as error:
            return EmbeddingOutcome(
                article_id,
                None,
                f"embedding provider failed: {type(error).__name__}: {error}",
            )
