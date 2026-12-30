"""Duplicate checks performed before repository insertion."""

from datetime import timedelta

from geotrade.domain import Article
from geotrade.ingestion.ports import NewsRepository


class DuplicateDetector:
    def find_duplicate(self, article: Article, repository: NewsRepository) -> str | None:
        if article.url and repository.find_by_url(article.url):
            return "url"
        if article.provider_article_id and repository.find_by_source_provider_id(
            article.source, article.provider_article_id
        ):
            return "provider_id"
        lower = article.published_at - timedelta(hours=48)
        upper = article.published_at + timedelta(hours=48)
        matches = repository.find_by_content_hash(article.content_hash, lower, upper)
        if any(
            abs((item.published_at - article.published_at).total_seconds()) <= 48 * 3600
            for item in matches
        ):
            return "content_hash"
        return None
