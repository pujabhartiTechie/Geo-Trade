import pytest

from geotrade.narratives.embeddings import TfidfEmbedder, TfidfEmbedding, cosine_similarity


def test_tfidf_embeddings_are_sparse_and_deterministic():
    embedder = TfidfEmbedder()
    first = embedder.fit_transform(
        [(2, "sanctions affect international trade"), (1, "international trade sanctions")]
    )
    assert [embedding.article_id for embedding in first] == [1, 2]
    assert first[0].dimension > 0
    assert cosine_similarity(first[0], first[1]) > 0.0
    assert first[0].terms == embedder.transform(1, "international trade sanctions").terms


def test_empty_corpus_and_blank_documents_are_rejected():
    with pytest.raises(ValueError, match="at least one"):
        TfidfEmbedder().fit_transform([])
    with pytest.raises(ValueError, match="non-whitespace"):
        TfidfEmbedder().fit_transform([(1, "  ")])


def test_similarity_rejects_incompatible_versions():
    first = TfidfEmbedder(model_version="v1").fit_transform([(1, "trade sanctions")])[0]
    second = TfidfEmbedder(model_version="v2").fit_transform([(2, "trade sanctions")])[0]
    with pytest.raises(ValueError, match="same model version"):
        cosine_similarity(first, second)


def test_embeddings_reject_empty_content_identity():
    with pytest.raises(ValueError, match="content_hash"):
        TfidfEmbedding(
            article_id=1,
            terms=(("trade", 1.0),),
            dimension=1,
            model_version="test-v1",
            content_hash="",
        )
