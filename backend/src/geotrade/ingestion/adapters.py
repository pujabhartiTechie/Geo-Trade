"""GDELT DOC, RSS, and Yahoo Finance adapters."""

from __future__ import annotations

import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime

import httpx

from geotrade.ingestion.ports import MarketBar, MarketDataProviderError, NewsPage
from geotrade.ingestion.settings import GDELT_DEFAULT_QUERY, NewsIngestionSettings
from geotrade.preprocessing.normalizer import clean_text


class ProviderRequestError(RuntimeError):
    def __init__(
        self, message: str, *, status_code: int | None = None, retry_after: str | None = None
    ):
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


def _request(client: httpx.Client, url: str, *, timeout: float, params=None) -> httpx.Response:
    try:
        response = client.get(url, params=params, timeout=timeout)
    except httpx.TimeoutException:
        raise
    except httpx.RequestError as exc:
        raise ProviderRequestError(str(exc)) from exc
    if response.status_code == 429 or response.status_code >= 500:
        raise ProviderRequestError(
            f"provider returned HTTP {response.status_code}",
            status_code=response.status_code,
            retry_after=response.headers.get("Retry-After"),
        )
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise ProviderRequestError(
            f"provider returned HTTP {response.status_code}",
            status_code=response.status_code,
        ) from exc
    return response


class GdeltDocAdapter:
    MIN_REQUEST_INTERVAL = 5.0

    def __init__(
        self,
        base_url: str = "https://api.gdeltproject.org/api/v2/doc/doc",
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        page_size: int = 250,
        query: str = GDELT_DEFAULT_QUERY,
    ):
        self.base_url = base_url
        self.client = client or httpx.Client()
        self._owns_client = client is None
        self._sleep = sleep
        self._monotonic = monotonic
        self._last_request: float | None = None
        self.page_size = page_size
        self.query = query
        self._request_lock = threading.Lock()

    def _wait_for_rate_limit(self) -> None:
        now = self._monotonic()
        if self._last_request is not None:
            delay = self.MIN_REQUEST_INTERVAL - (now - self._last_request)
            if delay > 0:
                self._sleep(delay)

    @staticmethod
    def _gdelt_time(value: datetime) -> str:
        return value.astimezone(UTC).strftime("%Y%m%d%H%M%S")

    @staticmethod
    def _parse_gdelt_time(value: str) -> datetime:
        try:
            return datetime.strptime(value, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
        except ValueError:
            try:
                parsed = datetime.strptime(value, "%Y%m%dT%H%M%SZ")
            except ValueError as exc:
                raise ValueError(f"invalid GDELT timestamp: {value!r}") from exc
            return parsed.replace(tzinfo=UTC)

    def fetch_since(
        self,
        since: datetime,
        until: datetime,
        *,
        timeout: float,
        cursor: str | None = None,
    ) -> NewsPage:
        request_since = (
            self._parse_gdelt_time(cursor) if cursor is not None else since.astimezone(UTC)
        )
        params = {
            "query": self.query,
            "mode": "ArtList",
            "format": "json",
            "startdatetime": self._gdelt_time(request_since),
            "enddatetime": self._gdelt_time(until),
            "maxrecords": self.page_size,
            "sort": "dateasc",
        }
        with self._request_lock:
            self._wait_for_rate_limit()
            try:
                response = _request(self.client, self.base_url, timeout=timeout, params=params)
            finally:
                self._last_request = self._monotonic()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("GDELT response must contain an articles list")
        if not payload:
            return NewsPage(())
        if "articles" not in payload or not isinstance(payload["articles"], list):
            raise ValueError("GDELT response must contain an articles list")
        records: list[dict[str, object]] = []
        for item in payload["articles"]:
            if not isinstance(item, dict):
                raise ValueError("GDELT articles must be objects")
            records.append(
                {
                    "title": item.get("title", ""),
                    "summary": "",
                    "url": item.get("url"),
                    "published_at": item.get("seendate"),
                    "language": item.get("language", "en"),
                    "source": item.get("domain"),
                }
            )
        next_cursor = None
        warning = None
        if len(records) >= self.page_size:
            last_seen = payload["articles"][-1].get("seendate")
            try:
                last_time = self._parse_gdelt_time(str(last_seen))
            except ValueError:
                last_time = None
            if last_time is not None and last_time > request_since:
                next_cursor = self._gdelt_time(last_time)
            else:
                next_cursor = self._gdelt_time(request_since + timedelta(seconds=1))
                warning = (
                    "GDELT pagination did not advance; advanced the cursor by one second, "
                    "so articles may be missing."
                )
        return NewsPage(tuple(records), next_cursor, warning)

    def health_check(self, *, timeout: float) -> bool:
        try:
            self.fetch_since(datetime.now(UTC), datetime.now(UTC), timeout=timeout)
        except (httpx.TimeoutException, ProviderRequestError, ValueError):
            return False
        return True

    def close(self) -> None:
        if self._owns_client:
            self.client.close()


class RssAdapter:
    def __init__(self, feed_url: str, *, client: httpx.Client | None = None):
        self.feed_url = feed_url
        self.client = client or httpx.Client()
        self._owns_client = client is None

    def fetch_since(
        self,
        since: datetime,
        until: datetime,
        *,
        timeout: float,
        cursor: str | None = None,
    ) -> NewsPage:
        if cursor:
            return NewsPage(())
        response = _request(self.client, self.feed_url, timeout=timeout)
        try:
            root = ET.fromstring(response.content)
        except ET.ParseError as exc:
            raise ValueError("RSS response is not valid XML") from exc
        records: list[dict[str, object]] = []
        for entry in root.findall(".//item") + root.findall(
            ".//{http://www.w3.org/2005/Atom}entry"
        ):
            atom = entry.tag.endswith("entry")
            title = (
                entry.findtext("{http://www.w3.org/2005/Atom}title")
                if atom
                else entry.findtext("title")
            )
            summary = (
                entry.findtext("{http://www.w3.org/2005/Atom}summary")
                if atom
                else entry.findtext("description")
            )
            if atom:
                link_element = entry.find("{http://www.w3.org/2005/Atom}link")
                link = link_element.get("href") if link_element is not None else None
                published = entry.findtext(
                    "{http://www.w3.org/2005/Atom}published"
                ) or entry.findtext("{http://www.w3.org/2005/Atom}updated")
                provider_id = entry.findtext("{http://www.w3.org/2005/Atom}id")
            else:
                link = entry.findtext("link")
                published = entry.findtext("pubDate")
                provider_id = entry.findtext("guid")
            parsed_time: datetime | str | None = None
            if published:
                try:
                    parsed_time = parsedate_to_datetime(published)
                except (TypeError, ValueError, OverflowError):
                    parsed_time = published
            if isinstance(parsed_time, datetime) and parsed_time.tzinfo is not None:
                utc_time = parsed_time.astimezone(UTC)
                if not since <= utc_time <= until:
                    continue
                published = utc_time.isoformat()
            records.append(
                {
                    "title": clean_text(title),
                    "summary": clean_text(summary, 500),
                    "url": link,
                    "provider_article_id": provider_id,
                    "published_at": published,
                }
            )
        return NewsPage(tuple(records))

    def health_check(self, *, timeout: float) -> bool:
        try:
            response = _request(self.client, self.feed_url, timeout=timeout)
            ET.fromstring(response.content)
        except (httpx.TimeoutException, ProviderRequestError, ET.ParseError):
            return False
        return True

    def close(self) -> None:
        if self._owns_client:
            self.client.close()


class YFinanceAdapter:
    def __init__(self, *, downloader=None):
        self._downloader = downloader

    def fetch_history(
        self, symbol: str, start: date, end: date, *, timeout: float
    ) -> list[MarketBar]:
        import yfinance as yf
        from requests.exceptions import RequestException

        if self._downloader is None:
            download = yf.download
        else:
            download = self._downloader
        try:
            frame = download(
                symbol,
                start=start.isoformat(),
                end=end.isoformat(),
                interval="1d",
                auto_adjust=False,
                progress=False,
                timeout=timeout,
                threads=False,
            )
        except (
            TimeoutError,
            httpx.TimeoutException,
            RequestException,
            yf.exceptions.YFException,
        ) as exc:
            raise MarketDataProviderError(f"Yahoo Finance request failed: {exc}") from exc
        if frame is None or frame.empty:
            return []
        columns = frame.columns
        if getattr(columns, "nlevels", 1) > 1:
            frame.columns = columns.get_level_values(0)
        bars: list[MarketBar] = []
        for index, row in frame.iterrows():
            trading_date = (
                index.date() if isinstance(index, datetime) else index.to_pydatetime().date()
            )
            values: dict[str, float | None] = {}
            for name in ("Open", "High", "Low", "Close"):
                value = row.get(name)
                if value is not None and value == value:
                    values[name] = float(value)
                else:
                    values[name] = None
            if values["Close"] is not None:
                bars.append(
                    MarketBar(
                        trading_date=trading_date,
                        open=values["Open"],
                        high=values["High"],
                        low=values["Low"],
                        close=values["Close"],
                    )
                )
        return bars


def make_news_adapter(
    settings: NewsIngestionSettings, *, client: httpx.Client | None = None
) -> GdeltDocAdapter | RssAdapter:
    if settings.provider == "gdelt":
        return GdeltDocAdapter(
            settings.gdelt_base_url,
            client=client,
            page_size=settings.page_size,
            query=settings.gdelt_query,
        )
    if settings.provider == "rss":
        if not settings.rss_url:
            raise ValueError("rss_url is required when provider is 'rss'")
        return RssAdapter(settings.rss_url, client=client)
    raise ValueError(f"unsupported news provider: {settings.provider}")
