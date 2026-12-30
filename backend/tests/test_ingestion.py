from __future__ import annotations

import statistics
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from geotrade.domain import (
    Article,
    IngestionProgress,
    JobStatus,
    MarketObservation,
    ProviderCheckpoint,
)
from geotrade.ingestion.adapters import (
    GdeltDocAdapter,
    ProviderRequestError,
    RssAdapter,
    YFinanceAdapter,
    make_news_adapter,
)
from geotrade.ingestion.market import MarketDataService
from geotrade.ingestion.news import NewsIngestionService
from geotrade.ingestion.ports import MarketBar, MarketDataProviderError, NewsPage
from geotrade.ingestion.settings import (
    INSTRUMENT_SYMBOLS,
    MarketIngestionSettings,
    NewsIngestionSettings,
)
from geotrade.preprocessing.deduplication import DuplicateDetector
from geotrade.preprocessing.normalizer import ArticleNormalizer

NOW = datetime(2026, 1, 10, 12, tzinfo=UTC)
DAY = date(2026, 1, 5)


def raw_article(**changes):
    return {
        "title": "Talks resume",
        "summary": "<p>Leaders restart talks.</p>",
        "url": "https://EXAMPLE.com/story?utm_source=feed",
        "provider_article_id": "id-1",
        "published_at": "2026-01-05T17:30:00+05:30",
    } | changes


class MemoryNewsRepository:
    def __init__(self):
        self.articles: list[Article] = []
        self.quarantined = []
        self.progress: dict[tuple[str, date, date], IngestionProgress] = {}
        self.checkpoints: dict[str, ProviderCheckpoint] = {}

    def find_by_url(self, url):
        return next((article for article in self.articles if article.url == url), None)

    def find_by_source_provider_id(self, source, provider_article_id):
        return next(
            (
                article
                for article in self.articles
                if article.source == source and article.provider_article_id == provider_article_id
            ),
            None,
        )

    def find_by_content_hash(self, content_hash, since, until):
        return [
            article
            for article in self.articles
            if article.content_hash == content_hash and since <= article.published_at <= until
        ]

    def add_article(self, article):
        self.articles.append(article)

    def quarantine(self, record):
        self.quarantined.append(record)

    def get_progress(self, provider, start_day, end_day):
        return self.progress.get((provider, start_day, end_day))

    def save_progress(self, progress):
        self.progress[(progress.provider, progress.start_day, progress.end_day)] = progress

    def get_last_success(self, provider):
        checkpoint = self.get_checkpoint(provider)
        return checkpoint.last_success_at if checkpoint is not None else None

    def save_last_success(self, provider, until):
        self.save_checkpoint(ProviderCheckpoint(provider=provider, last_success_at=until))

    def get_checkpoint(self, provider):
        return self.checkpoints.get(provider)

    def save_checkpoint(self, checkpoint):
        self.checkpoints[checkpoint.provider] = checkpoint


class QueueNewsAdapter:
    def __init__(self, values):
        self.values = list(values)
        self.calls = []

    def fetch_since(self, since, until, *, timeout, cursor=None):
        self.calls.append((since, until, timeout, cursor))
        value = self.values.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    def health_check(self, *, timeout):
        return True


def news_service(adapter, repository=None, *, retries=0, sleeps=None, now=lambda: NOW):
    return NewsIngestionService(
        adapter,
        repository or MemoryNewsRepository(),
        NewsIngestionSettings(source="test", retries=retries, backoff_seconds=2),
        sleep=(sleeps if sleeps is not None else []).append,
        now=now,
    )


def test_normalizer_cleans_text_canonicalizes_url_and_converts_to_utc():
    article = ArticleNormalizer().normalize(
        raw_article(title=" <b>Talks</b>   resume ", summary="<p>Leaders &amp; allies</p>"),
        source="wire",
        source_weight=0.8,
        language="en",
    )
    assert article.title == "Talks resume"
    assert article.summary == "Leaders & allies"
    assert article.url == "https://example.com/story"
    assert article.published_at == datetime(2026, 1, 5, 12, tzinfo=UTC)


def test_normalizer_quarantines_missing_timezone_without_guessing():
    repo = MemoryNewsRepository()
    result = news_service(
        QueueNewsAdapter([NewsPage((raw_article(published_at="2026-01-05T12:00:00"),))]),
        repo,
    ).ingest_since(NOW - timedelta(days=10), NOW)
    assert result.rejected == 1
    assert repo.quarantined[0].reason == "published_at must include a time zone"


def test_missing_url_is_accepted_with_provider_id_and_quarantined_without_id():
    repo = MemoryNewsRepository()
    result = news_service(
        QueueNewsAdapter(
            [
                NewsPage(
                    (
                        raw_article(url=None),
                        raw_article(url=None, provider_article_id=None),
                    )
                )
            ]
        ),
        repo,
    ).ingest_since(NOW - timedelta(days=10), NOW)
    assert (result.accepted, result.rejected) == (1, 1)
    assert repo.articles[0].url is None


@pytest.mark.parametrize(
    ("existing", "candidate", "kind"),
    [
        (raw_article(), raw_article(title="Different headline"), "url"),
        (
            raw_article(url="https://first.example/item"),
            raw_article(url="https://second.example/item", title="Different headline"),
            "provider_id",
        ),
        (
            raw_article(url="https://first.example/item"),
            raw_article(
                url="https://second.example/item",
                provider_article_id="different-id",
                published_at="2026-01-06T12:00:00Z",
            ),
            "content_hash",
        ),
    ],
)
def test_duplicate_detector_checks_url_provider_id_then_recent_content(existing, candidate, kind):
    normalizer = ArticleNormalizer()
    repo = MemoryNewsRepository()
    original = normalizer.normalize(existing, source="test", source_weight=0.5, language="en")
    duplicate = normalizer.normalize(candidate, source="test", source_weight=0.5, language="en")
    repo.add_article(original)
    assert DuplicateDetector().find_duplicate(duplicate, repo) == kind


def test_content_hash_is_not_duplicate_outside_48_hours():
    repo = MemoryNewsRepository()
    original = ArticleNormalizer().normalize(
        raw_article(), source="test", source_weight=0.5, language="en"
    )
    later = ArticleNormalizer().normalize(
        raw_article(
            url="https://other.example/item",
            provider_article_id="other",
            published_at="2026-01-08T12:00:01Z",
        ),
        source="test",
        source_weight=0.5,
        language="en",
    )
    repo.add_article(original)
    assert DuplicateDetector().find_duplicate(later, repo) is None


def test_incremental_news_follows_cursor_pages_and_reports_counts():
    repo = MemoryNewsRepository()
    adapter = QueueNewsAdapter(
        [
            NewsPage((raw_article(),), "page-2"),
            NewsPage(
                (
                    raw_article(
                        title="Second story",
                        url="https://example.com/2",
                        provider_article_id="id-2",
                    ),
                )
            ),
        ]
    )
    result = news_service(adapter, repo).ingest_since(NOW - timedelta(days=10), NOW)
    assert (result.accepted, result.duplicate, result.rejected) == (2, 0, 0)
    assert adapter.calls[1][3] == "page-2"


def test_timeout_retries_then_succeeds_and_passes_timeout():
    sleeps = []
    adapter = QueueNewsAdapter([TimeoutError("timeout"), NewsPage((raw_article(),))])
    result = news_service(adapter, retries=1, sleeps=sleeps).ingest_since(
        NOW - timedelta(days=10), NOW
    )
    assert result.accepted == 1
    assert sleeps == [2]
    assert all(call[2] == 15 for call in adapter.calls)


def test_http_429_respects_retry_after():
    responses = iter(
        [
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(200, text="<rss><channel/></rss>"),
        ]
    )
    client = httpx.Client(transport=httpx.MockTransport(lambda request: next(responses)))
    adapter = RssAdapter("https://feed.example/rss", client=client)
    sleeps = []
    result = news_service(adapter, retries=1, sleeps=sleeps).ingest_since(
        NOW - timedelta(days=10), NOW
    )
    assert result.status is JobStatus.SUCCEEDED
    assert sleeps == [7]
    client.close()


def test_http_timeout_is_retried_through_rss_adapter():
    calls = []

    def timeout(request):
        calls.append(request)
        raise httpx.ConnectTimeout("provider timeout", request=request)

    client = httpx.Client(transport=httpx.MockTransport(timeout))
    adapter = RssAdapter("https://feed.example/rss", client=client)
    sleeps = []
    result = news_service(adapter, retries=1, sleeps=sleeps).ingest_since(
        NOW - timedelta(days=10), NOW
    )
    assert result.status is JobStatus.FAILED
    assert len(calls) == 2
    assert sleeps == [2]
    client.close()


def test_news_adapter_factory_selects_configured_provider():
    adapter = make_news_adapter(
        NewsIngestionSettings(provider="rss", rss_url="https://feed.example")
    )
    assert isinstance(adapter, RssAdapter)
    adapter.close()
    with pytest.raises(ValueError, match="rss_url is required"):
        make_news_adapter(NewsIngestionSettings(provider="rss"))


def test_retry_limit_is_bounded_and_failure_keeps_existing_records():
    repo = MemoryNewsRepository()
    existing = ArticleNormalizer().normalize(
        raw_article(), source="test", source_weight=0.5, language="en"
    )
    repo.add_article(existing)
    sleeps = []
    adapter = QueueNewsAdapter([TimeoutError("offline")] * 4)
    result = news_service(adapter, repo, retries=2, sleeps=sleeps).ingest_since(
        NOW - timedelta(days=10), NOW
    )
    assert result.status is JobStatus.FAILED
    assert len(adapter.calls) == 3
    assert sleeps == [2, 4]
    assert repo.articles == [existing]


def test_gdelt_adapter_parses_articles_paginates_and_waits_five_seconds():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "title": "Headline",
                        "url": "https://example.com/a",
                        "seendate": "20260105T120000Z",
                        "language": "English",
                        "articlebody": "must not be copied",
                    }
                ]
            },
        )

    now = [0.0]
    sleeps = []
    adapter = GdeltDocAdapter(
        "https://gdelt.example/doc",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda seconds: (sleeps.append(seconds), now.__setitem__(0, now[0] + seconds)),
        monotonic=lambda: now[0],
        page_size=1,
    )
    start = datetime(2026, 1, 5, tzinfo=UTC)
    first = adapter.fetch_since(start, start + timedelta(days=1), timeout=3)
    second = adapter.fetch_since(
        start, start + timedelta(days=1), timeout=3, cursor=first.next_cursor
    )
    assert first.records[0]["summary"] == ""
    assert "articlebody" not in first.records[0]
    assert first.next_cursor == "20260105120000"
    assert second.next_cursor is None
    assert second.complete is False
    assert "incomplete" in second.warning
    assert second.warning is not None
    assert calls[0].url.params["sort"] == "dateasc"
    assert calls[0].url.params["startdatetime"] == "20260105000000"
    assert calls[1].url.params["startdatetime"] == first.next_cursor
    assert "startrecord" not in calls[0].url.params
    assert sleeps == [5]
    adapter.client.close()


def test_gdelt_rejects_malformed_response():
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"items": []}))
    )
    adapter = GdeltDocAdapter("https://gdelt.example/doc", client=client)
    with pytest.raises(ValueError, match="articles list"):
        adapter.fetch_since(NOW - timedelta(days=1), NOW, timeout=1)
    client.close()


def test_gdelt_empty_object_is_zero_articles():
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    )
    adapter = GdeltDocAdapter("https://gdelt.example/doc", client=client)
    page = adapter.fetch_since(NOW - timedelta(days=1), NOW, timeout=1)
    assert page.records == ()
    assert page.next_cursor is None
    client.close()


def test_gdelt_default_query_contains_geopolitical_terms_and_is_configurable():
    settings = NewsIngestionSettings()
    assert "sanctions" in settings.gdelt_query
    assert "sourcelang:english" in settings.gdelt_query
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = GdeltDocAdapter("https://gdelt.example/doc", client=client, query="custom query")
    adapter.fetch_since(NOW - timedelta(days=1), NOW, timeout=1)
    assert requests[0].url.params["query"] == "custom query"
    client.close()


def test_gdelt_nonadvancing_pagination_does_not_report_completion():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "title": "Repeated",
                        "url": "https://example.com/repeated",
                        "seendate": "20260105T120000Z",
                        "domain": "example.com",
                        "language": "English",
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = GdeltDocAdapter(
        "https://gdelt.example/doc", client=client, sleep=lambda _delay: None, page_size=1
    )
    repository = MemoryNewsRepository()
    service = NewsIngestionService(
        adapter,
        repository,
        NewsIngestionSettings(provider="gdelt", source="fallback"),
        sleep=lambda _delay: None,
    )
    start = datetime(2026, 1, 5, tzinfo=UTC)
    result = service.ingest_since(start, start + timedelta(days=1))
    assert result.accepted == 1
    assert result.status is JobStatus.PARTIAL
    assert result.error_summary is not None
    assert result.resume_cursor == "20260105120000"
    assert len(calls) == 2
    assert any("incomplete" in warning for warning in result.warnings)
    client.close()


def test_rss_parses_only_short_summary_and_health_check():
    xml = (
        "<rss><channel><item><title>Headline</title><link>https://example.com/a</link>"
        "<guid>id-a</guid><pubDate>Mon, 05 Jan 2026 12:00:00 +0000</pubDate>"
        f"<description>{'x' * 700}</description></item></channel></rss>"
    )
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, text=xml))
    )
    adapter = RssAdapter("https://feed.example/rss", client=client)
    page = adapter.fetch_since(
        datetime(2026, 1, 5, tzinfo=UTC),
        datetime(2026, 1, 6, tzinfo=UTC),
        timeout=1,
    )
    assert len(page.records[0]["summary"]) == 500
    assert page.records[0]["provider_article_id"] == "id-a"
    assert adapter.health_check(timeout=1)
    client.close()


def test_backfill_interruption_persists_and_resumes_page_cursor():
    day_one = datetime(2026, 1, 1, tzinfo=UTC)
    day_two = day_one + timedelta(days=1)
    item_one = raw_article(published_at="2026-01-01T10:00:00Z")
    item_two = raw_article(
        title="Second",
        url="https://example.com/second",
        provider_article_id="id-2",
        published_at="2026-01-01T11:00:00Z",
    )
    item_three = raw_article(
        title="Third",
        url="https://example.com/third",
        provider_article_id="id-3",
        published_at="2026-01-02T11:00:00Z",
    )

    class InterruptingAdapter:
        def __init__(self):
            self.second_page_attempts = 0
            self.calls = []

        def fetch_since(self, since, until, *, timeout, cursor=None):
            self.calls.append((since.date(), cursor))
            if since.date() == day_one.date() and cursor is None:
                return NewsPage((item_one,), "next")
            if since.date() == day_one.date():
                self.second_page_attempts += 1
                if self.second_page_attempts == 1:
                    raise ProviderRequestError("interrupted")
                return NewsPage((item_two,))
            return NewsPage((item_three,))

        def health_check(self, *, timeout):
            return True

    repo = MemoryNewsRepository()
    adapter = InterruptingAdapter()
    service = news_service(adapter, repo)
    first = service.backfill(day_one.date(), day_two.date())
    assert first.status is JobStatus.PARTIAL
    assert first.resume_date == day_one.date()
    progress = repo.progress[("gdelt", day_one.date(), day_two.date())]
    assert progress.active_day == day_one.date()
    assert progress.cursor == "next"
    assert progress.completed_day is None
    assert len(repo.articles) == 1

    resumed = service.backfill(day_one.date(), day_two.date())
    assert (resumed.accepted, resumed.duplicate) == (2, 0)
    progress = repo.progress[("gdelt", day_one.date(), day_two.date())]
    assert progress.completed_day == day_two.date()
    assert progress.active_day is None
    assert progress.cursor is None
    call_count = len(adapter.calls)
    repeated = service.backfill(day_one.date(), day_two.date())
    assert repeated.accepted == repeated.duplicate == 0
    assert len(adapter.calls) == call_count


def test_backfill_progress_is_scoped_to_the_requested_range_and_can_resume():
    class DatedAdapter:
        def __init__(self):
            self.calls = []

        def fetch_since(self, since, until, *, timeout, cursor=None):
            self.calls.append(since.date())
            return NewsPage(())

        def health_check(self, *, timeout):
            return True

    repo = MemoryNewsRepository()
    adapter = DatedAdapter()
    service = news_service(adapter, repo)
    january_start, january_end = date(2026, 1, 1), date(2026, 1, 2)
    december_start, december_end = date(2025, 12, 1), date(2025, 12, 2)

    service.backfill(january_start, january_end)
    service.backfill(december_start, december_end)
    january_calls = adapter.calls.count(january_start)
    service.backfill(january_start, january_end)
    assert adapter.calls.count(january_start) == january_calls
    assert december_start in adapter.calls
    assert repo.progress[("gdelt", january_start, january_end)].completed_day == january_end
    assert repo.progress[("gdelt", december_start, december_end)].completed_day == december_end


def test_news_backfill_never_marks_today_or_future_complete():
    today = date(2026, 1, 10)

    class DatedAdapter:
        def __init__(self):
            self.calls = []

        def fetch_since(self, since, until, *, timeout, cursor=None):
            self.calls.append(since.date())
            return NewsPage(())

        def health_check(self, *, timeout):
            return True

    repo = MemoryNewsRepository()
    adapter = DatedAdapter()
    service = NewsIngestionService(
        adapter,
        repo,
        NewsIngestionSettings(provider="gdelt", source="test"),
        now=lambda: datetime(2026, 1, 10, 19, 30, tzinfo=UTC),
    )
    result = service.backfill(today - timedelta(days=1), today + timedelta(days=2))
    assert result.status is JobStatus.SUCCEEDED
    assert adapter.calls == [today - timedelta(days=1)]
    assert repo.progress[
        ("gdelt", today - timedelta(days=1), today + timedelta(days=2))
    ].completed_day == today - timedelta(days=1)


def test_ingest_latest_uses_24_hours_on_first_run_and_one_hour_overlap_later():
    repo = MemoryNewsRepository()
    adapter = QueueNewsAdapter([NewsPage(()), NewsPage(())])
    service = NewsIngestionService(
        adapter,
        repo,
        NewsIngestionSettings(provider="gdelt", source="test"),
        now=lambda: NOW,
    )

    first = service.ingest_latest()
    repeated = service.ingest_latest()

    assert first.status is JobStatus.SUCCEEDED
    assert repeated.status is JobStatus.SUCCEEDED
    assert adapter.calls[0][:2] == (NOW - timedelta(hours=24), NOW)
    assert adapter.calls[1][:2] == (NOW - timedelta(hours=1), NOW)
    assert repo.get_last_success("gdelt") == NOW


def test_incremental_cursor_is_persisted_and_resumed_with_the_same_window():
    repo = MemoryNewsRepository()
    adapter = QueueNewsAdapter(
        [
            NewsPage((), "page-2"),
            ProviderRequestError("interrupted"),
            NewsPage(()),
        ]
    )
    service = news_service(adapter, repo)

    interrupted = service.ingest_latest()
    checkpoint = repo.get_checkpoint("gdelt")
    assert interrupted.status is JobStatus.PARTIAL
    assert checkpoint is not None
    assert checkpoint.window_start == NOW - timedelta(hours=24)
    assert checkpoint.window_end == NOW
    assert checkpoint.cursor == "page-2"

    resumed = service.ingest_latest()
    assert resumed.status is JobStatus.SUCCEEDED
    assert adapter.calls[2] == (
        checkpoint.window_start,
        checkpoint.window_end,
        15,
        "page-2",
    )
    assert repo.get_checkpoint("gdelt") == ProviderCheckpoint(provider="gdelt", last_success_at=NOW)


def test_incomplete_provider_page_does_not_advance_incremental_checkpoint():
    repo = MemoryNewsRepository()
    adapter = QueueNewsAdapter([NewsPage((), warning="pagination incomplete", complete=False)])
    result = news_service(adapter, repo).ingest_latest()

    assert result.status is JobStatus.FAILED
    assert result.error_summary is not None
    assert repo.get_checkpoint("gdelt") is None


def test_ingest_latest_does_not_move_position_after_a_failed_run():
    repo = MemoryNewsRepository()
    previous_success = NOW - timedelta(days=2)
    repo.save_last_success("gdelt", previous_success)
    adapter = QueueNewsAdapter(
        [
            NewsPage((raw_article(),), "next"),
            ProviderRequestError("provider interrupted"),
        ]
    )
    service = NewsIngestionService(
        adapter,
        repo,
        NewsIngestionSettings(provider="gdelt", source="test", retries=0),
        now=lambda: NOW,
    )

    result = service.ingest_latest()

    assert result.error_summary == "provider interrupted"
    assert result.status is JobStatus.PARTIAL
    assert repo.get_last_success("gdelt") == previous_success
    assert adapter.calls[0][:2] == (previous_success - timedelta(hours=1), NOW)


class MemoryMarketRepository:
    def __init__(self):
        self.observations = {}

    def find(self, instrument, timestamp):
        return self.observations.get((instrument, timestamp))

    def add_observation(self, observation):
        self.observations[(observation.instrument, observation.timestamp)] = observation


class FakeMarketAdapter:
    def __init__(self, bars):
        self.bars = bars
        self.calls = []

    def fetch_history(self, symbol, start, end, *, timeout):
        self.calls.append((symbol, start, end, timeout))
        return self.bars


def market_service(bars, repo=None, *, now=NOW):
    return MarketDataService(
        FakeMarketAdapter(bars),
        repo or MemoryMarketRepository(),
        MarketIngestionSettings(backfill_context_days=0),
        now=lambda: now,
    )


def test_market_instrument_mapping_is_exact_and_unsupported_is_rejected():
    assert INSTRUMENT_SYMBOLS == {
        "crude_oil": "CL=F",
        "gold": "GC=F",
        "vix": "^VIX",
        "sp500": "^GSPC",
        "nifty50": "^NSEI",
        "usd_inr": "INR=X",
        "defence_ita": "ITA",
    }
    service = market_service([])
    result = service.backfill("unknown", DAY, DAY)
    assert result.rejected == 1
    assert result.status is JobStatus.FAILED


def test_market_dates_are_midnight_utc_and_no_missing_trading_day_is_invented():
    repo = MemoryMarketRepository()
    bars = [
        MarketBar(date(2026, 1, 5), 100, 105, 99, 100),
        MarketBar(date(2026, 1, 7), 110, 115, 109, 110),
    ]
    result = market_service(bars, repo).backfill("nifty50", date(2026, 1, 5), date(2026, 1, 7))
    assert result.accepted == 2
    assert len(repo.observations) == 2
    monday = repo.observations[("nifty50", datetime(2026, 1, 5, tzinfo=UTC))]
    wednesday = repo.observations[("nifty50", datetime(2026, 1, 7, tzinfo=UTC))]
    assert monday.period_return is None
    assert wednesday.period_return == pytest.approx(0.1)


def test_market_rejects_duplicate_timestamps_and_keeps_existing_record():
    repo = MemoryMarketRepository()
    timestamp = datetime(2026, 1, 5, tzinfo=UTC)
    existing = MarketObservation(instrument="gold", timestamp=timestamp, close=100)
    repo.add_observation(existing)
    bars = [
        MarketBar(DAY, 101, 101, 101, 101),
        MarketBar(DAY, 102, 102, 102, 102),
    ]
    result = market_service(bars, repo).backfill("gold", DAY, DAY)
    assert result.duplicate == 1
    assert result.rejected == 1
    assert repo.find("gold", timestamp) is existing


def test_market_does_not_store_todays_unfinished_bar():
    repo = MemoryMarketRepository()
    today = date(2026, 1, 5)
    result = market_service(
        [MarketBar(today, 100, 100, 100, 100)],
        repo,
        now=datetime(2026, 1, 5, 19, 30, tzinfo=UTC),
    ).backfill("sp500", today, today)
    assert result.accepted == 0
    assert not repo.observations


def test_market_retry_exponential_backoff_then_succeeds():
    class RecoveringMarketAdapter:
        def __init__(self):
            self.calls = 0

        def fetch_history(self, symbol, start, end, *, timeout):
            self.calls += 1
            if self.calls < 3:
                raise MarketDataProviderError("temporary market provider failure")
            return [MarketBar(DAY, 100, 100, 100, 100)]

    sleeps = []
    repo = MemoryMarketRepository()
    service = MarketDataService(
        RecoveringMarketAdapter(),
        repo,
        MarketIngestionSettings(retries=2, backoff_seconds=1, backfill_context_days=0),
        sleep=sleeps.append,
        now=lambda: datetime(2026, 1, 10, 12, tzinfo=UTC),
    )
    result = service.backfill("gold", DAY, DAY)
    assert result.status is JobStatus.SUCCEEDED
    assert result.accepted == 1
    assert sleeps == [1, 2]


def test_market_retry_exhaustion_returns_failed_result_with_error():
    class FailingMarketAdapter:
        def fetch_history(self, symbol, start, end, *, timeout):
            raise MarketDataProviderError("provider offline")

    service = MarketDataService(
        FailingMarketAdapter(),
        MemoryMarketRepository(),
        MarketIngestionSettings(retries=1, backoff_seconds=1, backfill_context_days=0),
        sleep=lambda _delay: None,
        now=lambda: datetime(2026, 1, 10, 12, tzinfo=UTC),
    )
    result = service.backfill("gold", DAY, DAY)
    assert result.status is JobStatus.FAILED
    assert "provider offline" in result.error_summary


def test_market_empty_provider_response_returns_warning():
    result = market_service([]).backfill("gold", DAY, DAY)
    assert result.status is JobStatus.SUCCEEDED
    assert any("no market rows" in warning for warning in result.warnings)


def test_gdelt_domain_weights_and_language_codes_are_used_for_articles():
    repository = MemoryNewsRepository()
    record = raw_article(
        source="wire.example",
        source_weight=0.1,
        language="English",
        published_at="2026-01-05T12:00:00Z",
    )
    result = NewsIngestionService(
        QueueNewsAdapter([NewsPage((record,))]),
        repository,
        NewsIngestionSettings(
            provider="gdelt",
            source="fallback",
            source_weight=0.4,
            source_weights={"wire.example": 0.9},
        ),
    ).ingest_since(NOW - timedelta(days=10), NOW)
    assert result.accepted == 1
    assert repository.articles[0].source == "wire.example"
    assert repository.articles[0].source_weight == 0.9
    assert repository.articles[0].language == "en"


def test_unmapped_article_domain_uses_fallback_source_weight():
    repository = MemoryNewsRepository()
    record = raw_article(source="unlisted.example", language="English")
    NewsIngestionService(
        QueueNewsAdapter([NewsPage((record,))]),
        repository,
        NewsIngestionSettings(
            provider="gdelt", source="fallback", source_weight=0.4, source_weights={}
        ),
    ).ingest_since(NOW - timedelta(days=10), NOW)
    assert repository.articles[0].source == "unlisted.example"
    assert repository.articles[0].source_weight == 0.4


def test_market_return_is_fraction_and_zero_or_negative_previous_close_gives_none():
    repo = MemoryMarketRepository()
    bars = [
        MarketBar(date(2026, 1, 5), 0, 1, -1, 0),
        MarketBar(date(2026, 1, 6), 10, 10, 10, 10),
        MarketBar(date(2026, 1, 7), 12, 12, 12, 12),
    ]
    market_service(bars, repo).backfill("crude_oil", date(2026, 1, 5), date(2026, 1, 7))
    first = repo.find("crude_oil", datetime(2026, 1, 5, tzinfo=UTC))
    second = repo.find("crude_oil", datetime(2026, 1, 6, tzinfo=UTC))
    third = repo.find("crude_oil", datetime(2026, 1, 7, tzinfo=UTC))
    assert first.period_return is None
    assert second.period_return is None
    assert third.period_return == pytest.approx(0.2)


def test_market_volatility_is_absent_unless_a_rule_is_configured():
    repo = MemoryMarketRepository()
    bars = [
        MarketBar(
            date(2026, 1, 1) + timedelta(days=index),
            100 + index,
            100 + index,
            100 + index,
            100 + index,
        )
        for index in range(22)
    ]
    market_service(bars, repo, now=datetime(2026, 2, 1, 12, tzinfo=UTC)).backfill(
        "sp500", date(2026, 1, 1), date(2026, 1, 22)
    )
    assert all(item.volatility is None for item in repo.observations.values())


def test_configured_volatility_rule_uses_its_window():
    repo = MemoryMarketRepository()
    start = date(2026, 1, 1)
    bars = [
        MarketBar(start + timedelta(days=index), 100 + index, 100 + index, 100 + index, 100 + index)
        for index in range(22)
    ]
    service = MarketDataService(
        FakeMarketAdapter(bars),
        repo,
        MarketIngestionSettings(
            backfill_context_days=0,
            volatility_rule="population_stddev",
            volatility_window=20,
        ),
        now=lambda: datetime(2026, 2, 1, 12, tzinfo=UTC),
    )
    result = service.backfill("sp500", start, start + timedelta(days=21))
    assert result.accepted == 22
    complete = sorted(repo.observations.values(), key=lambda item: item.timestamp)
    assert complete[19].volatility is None
    expected = [item.period_return for item in complete[1:21]]
    assert complete[20].volatility == pytest.approx(statistics.pstdev(expected))


def test_volatility_configuration_requires_a_rule_and_positive_window():
    assert MarketIngestionSettings().volatility_rule is None
    with pytest.raises(ValueError, match="configured together"):
        MarketIngestionSettings(volatility_window=20)
    with pytest.raises(ValueError, match="positive"):
        MarketIngestionSettings(volatility_rule="population_stddev", volatility_window=0)


def test_yfinance_adapter_maps_daily_frame_without_network():
    import pandas as pd

    frame = pd.DataFrame(
        {"Open": [10], "High": [12], "Low": [9], "Close": [11]},
        index=pd.DatetimeIndex(["2026-01-05"]),
    )
    calls = []

    def downloader(symbol, **kwargs):
        calls.append((symbol, kwargs))
        return frame

    bars = YFinanceAdapter(downloader=downloader).fetch_history(
        "^NSEI", DAY, DAY + timedelta(days=1), timeout=4
    )
    assert bars == [MarketBar(DAY, 10, 12, 9, 11)]
    assert calls[0][0] == "^NSEI"
    assert calls[0][1]["timeout"] == 4


def test_daily_refresh_fetches_completed_dates_only():
    today = date(2026, 1, 10)
    repo = MemoryMarketRepository()
    adapter = FakeMarketAdapter(
        [
            MarketBar(today - timedelta(days=1), 10, 10, 10, 10),
            MarketBar(today, 11, 11, 11, 11),
        ]
    )
    service = MarketDataService(
        adapter,
        repo,
        MarketIngestionSettings(refresh_lookback_days=3, backfill_context_days=0),
        now=lambda: datetime(2026, 1, 10, 12, tzinfo=UTC),
    )
    result = service.refresh_daily("gold")
    assert result.accepted == 1
    assert list(repo.observations.values())[0].timestamp == datetime(2026, 1, 9, tzinfo=UTC)


def test_daily_refresh_and_backfill_do_not_overwrite_existing_prices():
    repo = MemoryMarketRepository()
    timestamp = datetime(2026, 1, 5, tzinfo=UTC)
    old = MarketObservation(instrument="gold", timestamp=timestamp, close=50)
    repo.add_observation(old)
    result = market_service([MarketBar(DAY, 60, 60, 60, 60)], repo).backfill("gold", DAY, DAY)
    assert result.duplicate == 1
    assert repo.find("gold", timestamp).close == 50
