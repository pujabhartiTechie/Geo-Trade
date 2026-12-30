"""Normalize provider news into the shared Article contract."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from html import unescape
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from geotrade.domain import Article

_TAG = re.compile(r"<[^>]*>")
_SPACE = re.compile(r"\s+")
_TRACKING_PARAMETERS = frozenset({"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "source"})
SUMMARY_LIMIT = 500
_LANGUAGE_CODES = {
    "arabic": "ar",
    "bengali": "bn",
    "chinese": "zh",
    "dutch": "nl",
    "english": "en",
    "french": "fr",
    "german": "de",
    "hindi": "hi",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "portuguese": "pt",
    "russian": "ru",
    "spanish": "es",
    "turkish": "tr",
}


@dataclass(frozen=True)
class QuarantinedArticle:
    """Whitelisted article fields retained for an invalid-record quarantine."""

    title: str
    summary: str
    url: str | None
    provider_article_id: str | None
    published_at: str | None
    reason: str


class NormalizationError(ValueError):
    def __init__(self, reason: str, quarantined: QuarantinedArticle):
        super().__init__(reason)
        self.quarantined = quarantined


def clean_text(value: object, limit: int | None = None) -> str:
    text = _SPACE.sub(" ", _TAG.sub(" ", unescape(str(value or "")))).strip()
    return text if limit is None else text[:limit].strip()


def language_code(value: object) -> str:
    language = clean_text(value)
    if not language:
        return ""
    normalized = language.casefold()
    if normalized in _LANGUAGE_CODES:
        return _LANGUAGE_CODES[normalized]
    return normalized if len(normalized) in {2, 3} else language


def canonicalize_url(value: object) -> str | None:
    if value is None or not str(value).strip():
        return None
    parts = urlsplit(str(value).strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if scheme not in {"http", "https"} or not host:
        raise ValueError("URL must be an absolute HTTP or HTTPS URL")
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError("URL has an invalid port") from exc
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = host
    if port is not None and not (
        (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    ):
        netloc = f"{netloc}:{port}"
    query = [
        (key, val)
        for key, val in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in _TRACKING_PARAMETERS
    ]
    return urlunsplit((scheme, netloc, parts.path or "/", urlencode(sorted(query)), ""))


def _aware_datetime(value: object) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        text = value.strip()
        try:
            if re.fullmatch(r"\d{8}T\d{6}Z", text):
                parsed = datetime.strptime(text, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
            else:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            parsed = parsedate_to_datetime(text)
    else:
        raise ValueError("published_at is missing or invalid")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("published_at must include a time zone")
    return parsed.astimezone(UTC)


class ArticleNormalizer:
    def normalize(
        self,
        record: Mapping[str, object],
        *,
        source: str,
        source_weight: float,
        language: str,
    ) -> Article:
        title = clean_text(record.get("title"))
        summary = clean_text(record.get("summary"), SUMMARY_LIMIT)
        try:
            published_at_value = record.get("published_at")
            published_at = _aware_datetime(published_at_value)
            url = canonicalize_url(record.get("url"))
            provider_id = clean_text(record.get("provider_article_id")) or None
            if not title:
                raise ValueError("headline is empty")
            if url is None and provider_id is None:
                raise ValueError("article needs a URL or provider article ID")
            digest = hashlib.sha256(
                f"{title.casefold()}\n{summary.casefold()}".encode()
            ).hexdigest()
            return Article(
                title=title,
                summary=summary,
                source=source,
                source_weight=source_weight,
                published_at=published_at,
                url=url,
                provider_article_id=provider_id,
                language=language_code(record.get("language")) or language_code(language),
                content_hash=digest,
            )
        except (TypeError, ValueError) as exc:
            quarantine = QuarantinedArticle(
                title=title,
                summary=summary,
                url=clean_text(record.get("url")) or None,
                provider_article_id=clean_text(record.get("provider_article_id")) or None,
                published_at=(
                    str(record.get("published_at"))
                    if record.get("published_at") is not None
                    else None
                ),
                reason=str(exc),
            )
            raise NormalizationError(str(exc), quarantine) from exc
