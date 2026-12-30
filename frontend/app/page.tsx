"use client";

import { useEffect, useMemo, useState } from "react";
import { ApiResourceStatus, FreshnessLine } from "@/components/ApiStates";
import { GTITrend } from "@/components/GTITrend";
import { DemoBanner, EmptyState } from "@/components/States";
import { WorldMap } from "@/components/WorldMap";
import { apiConfig } from "@/lib/api-client";
import type {
  DashboardSummaryResponse,
  EventDetailResponse,
  EventsResponse,
  GTIResponse,
  MarketPredictionsResponse,
  MarketTimelineResponse,
  RegionDetailsResponse,
  RegionsResponse,
  SystemStatusResponse
} from "@/lib/api-types";
import { useApiResource } from "@/lib/use-api-resource";

const navItems = ["Earth Pulse", "Geo Map", "AI Signals", "Website / About"] as const;
type View = (typeof navItems)[number];
const supportedMarketInstruments = [
  "crude_oil",
  "gold",
  "vix",
  "sp500",
  "nifty50",
  "usd_inr",
  "defence_ita"
];

function withQuery(
  endpoint: string,
  values: Record<string, string | null | undefined>
): string {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(values)) {
    if (value) query.set(key, value);
  }
  const search = query.toString();
  return search ? `${endpoint}?${search}` : endpoint;
}

function displayNumber(value: number | null): string {
  return value === null ? "No data" : new Intl.NumberFormat().format(value);
}

function displayPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function marketPlotPoints(values: number[]): string {
  if (values.length < 2) return "";
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const span = maximum - minimum || 1;
  return values
    .map((value, index) => {
      const x = 12 + (index / (values.length - 1)) * 876;
      const y = 10 + (1 - (value - minimum) / span) * 250;
      return `${x},${y}`;
    })
    .join(" ");
}

function dateTimeInputValue(value: Date): string {
  return new Date(value.getTime() - value.getTimezoneOffset() * 60_000)
    .toISOString()
    .slice(0, 16);
}

export default function DashboardPage() {
  const [activeNav, setActiveNav] = useState<View>("Earth Pulse");
  const [selectedRegion, setSelectedRegion] = useState("");
  const [selectedCountry, setSelectedCountry] = useState<string | null>(null);
  const [selectedCategory, setSelectedCategory] = useState("");
  const [selectedEventId, setSelectedEventId] = useState<number | null>(null);
  const [selectedGtiKey, setSelectedGtiKey] = useState("");
  const [signalsOpen, setSignalsOpen] = useState(true);
  const [filterOpen, setFilterOpen] = useState(false);
  const [marketOverlayOpen, setMarketOverlayOpen] = useState(false);
  const [selectedInstrument, setSelectedInstrument] = useState("");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [knownCategories, setKnownCategories] = useState<string[]>([]);
  const [selectedSignalTab, setSelectedSignalTab] = useState("OVERVIEW");

  function selectCategory(category: string) {
    setSelectedCategory(category);
    setSelectedEventId(null);
  }

  const summaryPath = "/api/v1/dashboard/summary";
  const regionsPath = "/api/v1/dashboard/regions";
  const eventsPath = withQuery("/api/v1/dashboard/events", {
    region: selectedRegion || undefined,
    category: selectedCategory || undefined,
    limit: "20",
    offset: "0"
  });
  const gtiPath = withQuery("/api/v1/dashboard/gti", {
    region: selectedRegion || undefined,
    limit: "100",
    offset: "0"
  });
  const predictionsPath = withQuery("/api/v1/market/predictions", {
    region: selectedRegion || undefined,
    limit: "20",
    offset: "0"
  });
  const detailsPath = selectedRegion
    ? `/api/v1/dashboard/regions/${encodeURIComponent(selectedRegion)}/details`
    : null;
  const eventDetailPath = selectedEventId
    ? `/api/v1/dashboard/events/${selectedEventId}`
    : null;
  const validTimelineRange =
    Boolean(from && to) && new Date(from).getTime() <= new Date(to).getTime();
  const timelinePath =
    marketOverlayOpen && selectedInstrument && validTimelineRange
      ? withQuery("/api/v1/market/timeline", {
          instrument: selectedInstrument,
          from: new Date(from).toISOString(),
          to: new Date(to).toISOString()
        })
      : null;

  const summary = useApiResource<DashboardSummaryResponse>(summaryPath);
  const events = useApiResource<EventsResponse>(eventsPath);
  const regions = useApiResource<RegionsResponse>(regionsPath);
  const gti = useApiResource<GTIResponse>(gtiPath);
  const predictions = useApiResource<MarketPredictionsResponse>(predictionsPath);
  const regionDetails = useApiResource<RegionDetailsResponse>(detailsPath);
  const eventDetail = useApiResource<EventDetailResponse>(eventDetailPath);
  const timeline = useApiResource<MarketTimelineResponse>(timelinePath);
  const system = useApiResource<SystemStatusResponse>("/api/v1/system/status");

  useEffect(() => {
    const currentEvents = events.dataPath === eventsPath ? events.data : null;
    const returnedCategories = currentEvents?.items.map((item) => item.category) ?? [];
    if (returnedCategories.length > 0) {
      setKnownCategories((previous) =>
        Array.from(new Set([...previous, ...returnedCategories]))
      );
    }
  }, [events.data, events.dataPath, eventsPath]);

  useEffect(() => {
    if (
      !detailsPath ||
      regionDetails.dataPath !== detailsPath ||
      !regionDetails.data
    ) {
      return;
    }
    const availableInstruments = regionDetails.data.assets.map((asset) => asset.instrument);
    setSelectedInstrument((current) =>
      availableInstruments.includes(current) ? current : availableInstruments[0] ?? ""
    );
  }, [detailsPath, regionDetails.data, regionDetails.dataPath]);

  const activeEventsResponse = events.dataPath === eventsPath ? events.data : null;
  const activeEvents =
    activeEventsResponse?.items.filter(
      (event) => !selectedCategory || event.category === selectedCategory
    ) ?? [];
  const focusedEvent =
    activeEvents.find((event) => event.event_id === selectedEventId) ??
    activeEvents[0] ??
    null;
  const selectedGti = useMemo(
    () =>
      gti.data?.items.find(
        (item) => `${item.day}:${item.region}` === selectedGtiKey
      ) ??
      gti.data?.items.find((item) => item.region === selectedRegion) ??
      gti.data?.items[0] ??
      null,
    [gti.data, selectedGtiKey, selectedRegion]
  );
  const gtiChartRegion =
    selectedRegion || selectedGti?.region || gti.data?.items[0]?.region;
  const gtiChartItems =
    gti.data?.items.filter((item) => item.region === gtiChartRegion) ?? [];
  const assets =
    regionDetails.dataPath === detailsPath ? regionDetails.data?.assets ?? [] : [];
  const marketInstruments = Array.from(
    new Set([
      ...supportedMarketInstruments,
      ...assets.map((asset) => asset.instrument),
      ...(predictions.data?.items.map((item) => item.instrument) ?? [])
    ])
  );
  const activeTimeline = timeline.dataPath === timelinePath ? timeline.data : null;
  const activeEventDetail =
    eventDetail.dataPath === eventDetailPath ? eventDetail.data : null;
  const marketObservations = activeTimeline?.observations ?? [];
  const latestObservation = marketObservations[marketObservations.length - 1] ?? null;
  const marketChartPoints = marketPlotPoints(
    marketObservations.map((observation) => observation.close)
  );
  const riskRegimes = Array.from(
    new Set(predictions.data?.items.map((item) => item.risk_regime) ?? [])
  );
  const systemState = system.data?.state ?? "UNAVAILABLE";
  const globalGti = summary.data?.global_gti;
  const hasDemoConfig = apiConfig.demo;
  const hasDemoResponse = [
    summary.data?.freshness.data_mode,
    activeEventsResponse?.freshness.data_mode,
    regions.data?.freshness.data_mode,
    regionDetails.data?.freshness.data_mode,
    gti.data?.freshness.data_mode,
    predictions.data?.freshness.data_mode,
    timeline.data?.freshness.data_mode
  ].includes("DEMO");

  return (
    <main className="console" data-testid="dashboard">
      {(hasDemoConfig || hasDemoResponse) && <DemoBanner responseDemo={hasDemoResponse} />}
      <header className="topbar">
        <button
          className="brand"
          onClick={() => setActiveNav("Earth Pulse")}
          aria-label="GeoTrade home"
        >
          <span className="brand-mark" aria-hidden="true">∿</span>
          <span className="brand-copy">
            <strong>GEOTRADE</strong>
            <small>TRADER V2.0</small>
          </span>
        </button>
        <div className="header-gti" aria-label="Global tension index">
          <span className="header-gti-label">GLOBAL TENSION INDEX (GTI)</span>
          <strong>
            {globalGti?.status === "OK" && globalGti.score !== null
              ? globalGti.score.toFixed(1)
              : "—"}
          </strong>
          <span className="gti-state">
            {globalGti?.status === "OK" && globalGti.score !== null
              ? "STORED SCORE"
              : "NO GTI DATA"}
          </span>
        </div>
        <nav aria-label="Primary navigation" role="tablist">
          {navItems.map((item) => (
            <button
              key={item}
              role="tab"
              aria-selected={activeNav === item}
              className={activeNav === item ? "nav-active" : ""}
              onClick={() => setActiveNav(item)}
            >
              {item}
            </button>
          ))}
        </nav>
        <div className="header-health" aria-label="System status">
          <span className={`system-state state-${systemState.toLowerCase()}`}>
            <i aria-hidden="true" />{systemState}
          </span>
          <span>{system.data?.storage_available ? "STORAGE READY" : "STORAGE UNAVAILABLE"}</span>
        </div>
        <button
          className="planned-nav"
          disabled
          title="Portfolio navigation is not in the current SRS"
        >
          Portfolio — Planned
        </button>
      </header>

      <div className="status-strip">
        <span className={`system-state state-${systemState.toLowerCase()}`}>
          ● {systemState}
        </span>
        {system.data ? (
          <>
            <span>Storage: {system.data.storage_available ? "available" : "unavailable"}</span>
            <span>Checked: {system.data.checked_at}</span>
          </>
        ) : (
          <span>{system.error?.message ?? "Checking system status"}</span>
        )}
        <span>
          Global GTI:{" "}
          {!summary.data
            ? "Unavailable"
            : summary.data.freshness.no_data ||
                !globalGti ||
                globalGti.status === "NO_DATA" ||
                globalGti.score === null
              ? "No data"
              : `${globalGti.score}/100`}
        </span>
        <button onClick={() => setFilterOpen(true)}>Filters</button>
      </div>

      {activeNav === "Website / About" ? (
        <section className="about-view">
          <span className="eyebrow">ABOUT GEOTRADE</span>
          <h1>Geopolitical risk intelligence</h1>
          <p>
            GeoTrade presents analytical context about stored geopolitical
            events and market-impact signals. It is a read-only client, not a
            trading recommendation service.
          </p>
          <p>
            All displayed observations come from the versioned dashboard API.
            The dashboard does not contact news or market providers.
          </p>
        </section>
      ) : activeNav === "Geo Map" ? (
        <section className="geo-workspace" aria-label="Geographic market map">
          <section className="geo-map-stage">
            <div className="geo-map-toolbar">
              <button className="map-filters-button" onClick={() => setFilterOpen(true)}>
                <span aria-hidden="true">›</span> FILTERS
              </button>
              <label className="geo-region-select">
                <span>REGION</span>
                <select value={selectedRegion} onChange={(event) => setSelectedRegion(event.target.value)}>
                  <option value="">All stored regions</option>
                  {regions.data?.items.map((item) => (
                    <option key={item.region} value={item.region}>{item.region}</option>
                  ))}
                </select>
              </label>
            </div>
            <WorldMap
              selected={selectedRegion || "All regions"}
              onSelect={setSelectedCountry}
              events={activeEvents}
            />
            <div className="geo-map-legend">
              <strong>EVENT SEVERITY</strong>
              <span><i className="severity-high" /> HIGH RULE SEVERITY</span>
              <span><i className="severity-elevated" /> ELEVATED RULE SEVERITY</span>
              <small>Uncalibrated event classification</small>
            </div>
          </section>

          <section className="geo-market-panel" aria-label="Stored market data">
            <header className="geo-market-header">
              <div>
                <span className="eyebrow">MARKET IMPACT MAP</span>
                <h2>SELECT ASSET TO ANALYSE</h2>
              </div>
              <span className="market-source-state">
                {marketInstruments.length > 0 ? "SUPPORTED SYMBOLS · GLOBAL" : "NO ASSET MAPPINGS"}
              </span>
            </header>
            <div className="geo-asset-strip">
              {marketInstruments.length > 0 ? marketInstruments.map((instrument) => (
                <button
                  className={selectedInstrument === instrument ? "asset-chip asset-chip-active" : "asset-chip"}
                  key={instrument}
                  onClick={() => {
                    setSelectedInstrument(instrument);
                    setMarketOverlayOpen(true);
                    const end = new Date();
                    const start = new Date(end);
                    start.setDate(start.getDate() - 60);
                    setFrom(dateTimeInputValue(start));
                    setTo(dateTimeInputValue(end));
                  }}
                >
                  <span>{instrument}</span>
                  <strong>{selectedInstrument === instrument ? "SELECTED" : "VIEW"}</strong>
                </button>
              )) : (
                <p>No stored asset mappings or model predictions are available for this region.</p>
              )}
              {marketInstruments.length > 0 && (
                <p className="geo-asset-note">Provider symbols are global market feeds, not region-to-asset mappings.</p>
              )}
            </div>
            <div className="geo-chart-heading">
              <div>
                <strong>{selectedInstrument || "MARKET TIMELINE"}</strong>
                <span>{selectedInstrument ? "Stored observations" : "Select a stored asset to view observations"}</span>
              </div>
              <div className="geo-date-controls">
                <label>FROM<input type="datetime-local" value={from} onChange={(event) => setFrom(event.target.value)} /></label>
                <label>TO<input type="datetime-local" value={to} onChange={(event) => setTo(event.target.value)} /></label>
              </div>
            </div>
            <div className="geo-chart" role="img" aria-label={marketChartPoints ? `Stored market timeline for ${selectedInstrument}` : "Stored market timeline unavailable"}>
              <svg viewBox="0 0 900 270" preserveAspectRatio="none" aria-hidden="true">
                {[0, 1, 2, 3, 4].map((line) => (
                  <line key={`h-${line}`} x1="0" y1={line * 67.5} x2="900" y2={line * 67.5} />
                ))}
                {[0, 1, 2, 3, 4, 5, 6].map((line) => (
                  <line key={`v-${line}`} x1={line * 150} y1="0" x2={line * 150} y2="270" />
                ))}
                {marketChartPoints && <polyline points={marketChartPoints} />}
              </svg>
              {!marketChartPoints && (
                <p>
                  {timelinePath && timeline.loading
                    ? "Loading stored market observations…"
                    : timelinePath && timeline.error
                      ? timeline.error.message
                      : "No stored market timeline data for the selected asset and range."}
                </p>
              )}
              <ApiResourceStatus resource={timeline} path={timelinePath} />
            </div>
            <div className="geo-ohlc">
              {(["OPEN", "HIGH", "LOW", "CLOSE"] as const).map((label) => (
                <div key={label}>
                  <span>{label}</span>
                  <strong>
                    {latestObservation
                      ? displayNumber(latestObservation[label.toLowerCase() as "open" | "high" | "low" | "close"])
                      : "—"}
                  </strong>
                </div>
              ))}
            </div>
            <div className="geo-exposure">
              <span className="eyebrow">SECTOR EXPOSURE</span>
              <p>The current API has no stored sector exposure data.</p>
            </div>
          </section>
        </section>
      ) : activeNav === "AI Signals" ? (
        <section className="ai-workspace" aria-label="AI event signals">
          <aside className="ai-filter-rail">
            <div className="ai-filter-group">
              <span className="eyebrow">EVENT CATEGORY</span>
              <button className={!selectedCategory ? "ai-filter-active" : ""} onClick={() => selectCategory("")}>All categories</button>
              {knownCategories.map((category) => (
                <button
                  className={selectedCategory === category ? "ai-filter-active" : ""}
                  key={category}
                  onClick={() => selectCategory(category)}
                >
                  {category.replaceAll("_", " ")}
                </button>
              ))}
            </div>
            <div className="ai-filter-group">
              <span className="eyebrow">REGION</span>
              <button className={!selectedRegion ? "ai-filter-active" : ""} onClick={() => setSelectedRegion("")}>All regions</button>
              {regions.data?.items.map((item) => (
                <button
                  className={selectedRegion === item.region ? "ai-filter-active" : ""}
                  key={item.region}
                  onClick={() => setSelectedRegion(item.region)}
                >
                  {item.region.replaceAll("_", " ")} <small>{item.event_count}</small>
                </button>
              ))}
            </div>
          </aside>

          <section className="ai-event-list" aria-label="Stored signal list">
            <header>
              <div>
                <span className="eyebrow">STORED EVENT ANALYSIS</span>
                <h2>Signal feed</h2>
              </div>
              <span>{activeEvents.length} EVENTS</span>
            </header>
            <ApiResourceStatus resource={events} path={eventsPath} />
            {activeEvents.length > 0 ? activeEvents.map((event) => (
              <button
                className={focusedEvent?.event_id === event.event_id ? "ai-event-card ai-event-card-active" : "ai-event-card"}
                key={event.event_id}
                onClick={() => setSelectedEventId(event.event_id)}
                aria-pressed={focusedEvent?.event_id === event.event_id}
              >
                <span className="ai-event-category">{event.category.replaceAll("_", " ")}</span>
                <strong>{event.title}</strong>
                <span className="ai-event-meta">
                  {event.region ?? "Region unresolved"}
                  {event.severity !== null ? ` · severity ${Math.round(event.severity * 100)}` : ""}
                </span>
                {event.severity !== null && <i><b style={{ width: `${event.severity * 100}%` }} /></i>}
              </button>
            )) : (
              <EmptyState message="No stored event analysis matches these filters." />
            )}
          </section>

          <section className="ai-detail-panel" aria-label="Selected signal detail">
            <header className="ai-detail-header">
              <div>
                <span className="eyebrow">RISK / MARKET IMPACT</span>
                <h1>{focusedEvent?.title ?? "AI Signals"}</h1>
                {focusedEvent && <p>{focusedEvent.category.replaceAll("_", " ")} · {focusedEvent.region ?? "Region unresolved"}</p>}
              </div>
              <span className="uncalibrated-badge">RULE BASED · UNCALIBRATED</span>
            </header>
            <div className="prediction-status-note">
              {predictions.data?.items.length
                ? `${predictions.data.items.length} stored model predictions are available.`
                : "No stored prediction data. Showing event analysis only."}
            </div>
            <nav className="ai-detail-tabs" aria-label="Signal detail sections">
              {["OVERVIEW", "CLASSIFICATION", "RELIABILITY"].map((tab) => (
                <button
                  className={selectedSignalTab === tab ? "ai-detail-tab-active" : ""}
                  key={tab}
                  onClick={() => setSelectedSignalTab(tab)}
                >
                  {tab}
                </button>
              ))}
            </nav>
            {focusedEvent ? (
              selectedSignalTab === "OVERVIEW" ? (
                <div className="ai-detail-content">
                  <div className="ai-severity-summary">
                    <div>
                      <span>RULE SEVERITY</span>
                      <strong>{focusedEvent.severity === null ? "Unavailable" : `${Math.round(focusedEvent.severity * 100)}%`}</strong>
                    </div>
                    {focusedEvent.severity !== null && <i><b style={{ width: `${focusedEvent.severity * 100}%` }} /></i>}
                  </div>
                  <article className="ai-trigger-card">
                    <span>STORED EVENT</span>
                    <strong>{focusedEvent.title}</strong>
                    <p>{focusedEvent.summary ?? "No source summary is stored for this event."}</p>
                  </article>
                  <div className="ai-fact-grid">
                    <div><span>EVENT TYPE</span><strong>{focusedEvent.category.replaceAll("_", " ")}</strong></div>
                    <div><span>REGION</span><strong>{focusedEvent.region ?? "Unresolved"}</strong></div>
                    <div><span>COUNTRY CODE</span><strong>{focusedEvent.country_code ?? "Unavailable"}</strong></div>
                    <div><span>OCCURRED AT</span><strong>{focusedEvent.occurred_at ?? "Unavailable"}</strong></div>
                  </div>
                </div>
              ) : selectedSignalTab === "CLASSIFICATION" ? (
                <div className="ai-detail-content"><EmptyState message="Transparent keyword rules classified this stored event. The classification is uncalibrated and is not a trade signal." /></div>
              ) : (
                <div className="ai-detail-content"><EmptyState message="No calibrated model confidence, reliability score, or market forecast is stored for this event." /></div>
              )
            ) : (
              <div className="ai-detail-content"><EmptyState message="Select a stored event to inspect its analysis." /></div>
            )}
          </section>
        </section>
      ) : (
        <div className="dashboard-grid" data-view={activeNav}>
            <section className="map-and-region">
              <div className="map-toolbar">
                <button className="map-filters-button" onClick={() => setFilterOpen(true)}>
                  <span aria-hidden="true">›</span> FILTERS
                </button>
                <div className="map-live-tag">
                  <span className="pulse-dot" />
                  {activeEventsResponse?.freshness.no_data
                    ? "NO STORED EVENTS"
                    : `${activeEventsResponse?.pagination.total ?? "…"} STORED EVENTS`}
                </div>
              </div>
              <WorldMap
                selected={selectedRegion || "All regions"}
                onSelect={setSelectedCountry}
                events={activeEvents}
              />
              <section className="region-picker panel-card">
                <label htmlFor="region-select">Select stored-data region</label>
                {regions.data?.freshness && (
                  <FreshnessLine freshness={regions.data.freshness} />
                )}
                <ApiResourceStatus resource={regions} path={regionsPath} />
                {regions.data &&
                (regions.data.freshness.no_data || regions.data.items.length === 0) ? (
                  <EmptyState message="No regions with stored data." />
                ) : regions.data ? (
                  <select
                    id="region-select"
                    value={selectedRegion}
                    onChange={(event) => setSelectedRegion(event.target.value)}
                  >
                    <option value="">All regions</option>
                    {regions.data?.items.map((item) => (
                      <option key={item.region} value={item.region}>
                        {item.region}
                      </option>
                    ))}
                  </select>
                ) : null}
                {detailsPath && (
                  <>
                    {regionDetails.dataPath === detailsPath &&
                      regionDetails.data &&
                      regionDetails.data.freshness && (
                        <FreshnessLine freshness={regionDetails.data.freshness} />
                      )}
                    <ApiResourceStatus resource={regionDetails} path={detailsPath} />
                    {regionDetails.dataPath === detailsPath &&
                      regionDetails.data?.freshness.no_data && regionDetails.data && (
                        <p>No stored details for {regionDetails.data.region}.</p>
                      )}
                  </>
                )}
                {selectedCountry && (
                  <p className="resource-note">
                    Selected country: {selectedCountry}. The API contract does
                    not define a country-to-region mapping.
                  </p>
                )}
              </section>
            </section>

            <aside
              className={
                signalsOpen
                  ? "signal-panel"
                  : "signal-panel signal-panel-collapsed"
              }
              aria-label="Risk signal panel"
            >
              <button
                className="panel-toggle"
                onClick={() => setSignalsOpen((open) => !open)}
                aria-expanded={signalsOpen}
              >
                {signalsOpen ? "Collapse" : "Open"} risk signals
              </button>
              {signalsOpen && (
                <>
                  <div className="panel-heading">
                    <div>
                      <span className="eyebrow">ANALYTICAL SIGNALS</span>
                      <h2>Risk / Market Impact</h2>
                    </div>
                  </div>
                  {predictions.data?.freshness && (
                    <FreshnessLine freshness={predictions.data.freshness} />
                  )}
                  <ApiResourceStatus resource={predictions} path={predictionsPath} />
                  {riskRegimes.length > 0 && (
                    <div className="risk-legend" aria-label="API risk regimes">
                      <span className="eyebrow">RISK REGIMES IN RESPONSE</span>
                      <div>{riskRegimes.join(" · ")}</div>
                    </div>
                  )}
                  {predictions.data && predictions.data.items.length > 0 ? (
                    <div className="signal-list">
                      {predictions.data?.items.map((item) => (
                        <article
                          className="signal-card"
                          key={`${item.instrument}-${item.region}-${item.horizon}-${item.timestamp}`}
                        >
                          <h3>{item.instrument}</h3>
                          <p>{item.region} · {item.horizon}</p>
                          <dl>
                            <div><dt>Volatility risk</dt><dd>{displayPercent(item.volatility_risk)}</dd></div>
                            <div><dt>Bias</dt><dd>{item.bias}</dd></div>
                            <div><dt>Risk regime</dt><dd>{item.risk_regime}</dd></div>
                            <div><dt>Confidence</dt><dd>{displayPercent(item.confidence)}</dd></div>
                          </dl>
                          <small>Model {item.model_version} · Features {item.feature_version}</small>
                          <small>{item.timestamp}</small>
                        </article>
                      ))}
                    </div>
                  ) : activeEvents.length > 0 ? (
                    <div className="signal-list event-signal-list">
                      <div className="signal-list-label">
                        STORED EVENT CUES <span>{activeEvents.length}</span>
                      </div>
                      {activeEvents.slice(0, 8).map((event) => (
                        <article className="signal-card event-signal-card" key={event.event_id}>
                          <div className="event-signal-topline">
                            <strong>{event.category.replaceAll("_", " ")}</strong>
                            <span>
                              {event.severity === null
                                ? "RULE CUE"
                                : `SEVERITY ${Math.round(event.severity * 100)}`}
                            </span>
                          </div>
                          <h3>{event.title}</h3>
                          <p>{event.region ?? "Region unresolved"}</p>
                          {event.severity !== null && (
                            <div className="severity-track" aria-label={`Rule severity ${Math.round(event.severity * 100)} percent`}>
                              <span style={{ width: `${event.severity * 100}%` }} />
                            </div>
                          )}
                          <small>Transparent rule based classification · uncalibrated</small>
                        </article>
                      ))}
                    </div>
                  ) : predictions.data ? (
                    <EmptyState message="No stored prediction data." />
                  ) : null}
                </>
              )}
            </aside>

            <section className="summary-panel">
              <div className="panel-heading">
                <div>
                  <span className="eyebrow">SYSTEM SUMMARY</span>
                  <h2>{selectedRegion || "Global"} Intelligence</h2>
                </div>
              </div>
              {summary.data?.freshness && (
                <FreshnessLine freshness={summary.data.freshness} />
              )}
              <ApiResourceStatus resource={summary} path={summaryPath} />
              <div className="summary-metrics">
                <div>
                  <span>Global GTI</span>
                  <strong>
                    {!summary.data
                      ? "Unavailable"
                      : summary.data.freshness.no_data ||
                          globalGti?.status === "NO_DATA" ||
                          !globalGti ||
                          globalGti.score === null
                        ? "No data"
                        : `${displayNumber(globalGti.score)}/100`}
                  </strong>
                </div>
                <div>
                  <span>Active events</span>
                  <strong>
                    {summary.data?.freshness.no_data
                      ? "No data"
                      : summary.data
                        ? displayNumber(summary.data.active_events_count)
                        : "Unavailable"}
                  </strong>
                </div>
                <div>
                  <span>Regions</span>
                  <strong>
                    {summary.data?.freshness.no_data
                      ? "No data"
                      : summary.data
                        ? displayNumber(summary.data.regions_count)
                        : "Unavailable"}
                  </strong>
                </div>
              </div>
              {summary.data?.freshness.no_data && (
                <EmptyState message="The API reports no summary data." />
              )}
            </section>

            <section className="events-panel">
              <div className="panel-heading">
                <div>
                  <span className="eyebrow">LATEST EVENTS</span>
                  <h2>Recent activity</h2>
                </div>
              </div>
              {activeEventsResponse?.freshness && (
                <FreshnessLine freshness={activeEventsResponse.freshness} />
              )}
              <ApiResourceStatus resource={events} path={eventsPath} />
              <div className="category-filter" aria-label="Event categories">
                <button
                  className={selectedCategory === "" ? "filter-active" : ""}
                  onClick={() => selectCategory("")}
                >
                  All
                </button>
                {knownCategories.map((category) => (
                  <button
                    key={category}
                    className={selectedCategory === category ? "filter-active" : ""}
                    onClick={() => selectCategory(category)}
                  >
                    {category}
                  </button>
                ))}
              </div>
              {activeEventsResponse &&
              (activeEventsResponse.freshness.no_data || activeEvents.length === 0) ? (
                <EmptyState
                  message={
                    activeEventsResponse.freshness.no_data
                      ? "The API reports no event data."
                      : "No matching events."
                  }
                />
              ) : activeEventsResponse ? (
                <div className="event-list">
                  {activeEvents.map((event) => (
                    <button
                      className="event-row"
                      key={event.event_id}
                      onClick={() => setSelectedEventId(event.event_id)}
                    >
                      <span className="eyebrow">{event.category}</span>
                      <strong>{event.title}</strong>
                      <span>
                        {event.region ?? "Region unavailable"}
                        {event.occurred_at ? ` · ${event.occurred_at}` : ""}
                      </span>
                    </button>
                  ))}
                </div>
              ) : null}
              {selectedEventId && (
                <section className="event-detail">
                  <button
                    className="drawer-close"
                    onClick={() => setSelectedEventId(null)}
                    aria-label="Close event detail"
                  >
                    ×
                  </button>
                  <h3>Event detail</h3>
                  {activeEventDetail?.freshness && (
                    <FreshnessLine freshness={activeEventDetail.freshness} />
                  )}
                  <ApiResourceStatus resource={eventDetail} path={eventDetailPath} />
                  {activeEventDetail && (
                    <>
                      <strong>{activeEventDetail.event.title}</strong>
                      <p>{activeEventDetail.event.summary ?? "No source summary is stored for this event."}</p>
                    </>
                  )}
                </section>
              )}
            </section>

            <section className="timeline-panel">
              <div className="panel-heading">
                <div>
                  <span className="eyebrow">REGIONAL GTI</span>
                  <h2>Timeline</h2>
                </div>
              </div>
              {gti.data?.freshness && <FreshnessLine freshness={gti.data.freshness} />}
              <ApiResourceStatus resource={gti} path={gtiPath} />
              {gti.data && gti.data.items.length > 0 && (
                <GTITrend
                  region={gtiChartRegion ?? "selected region"}
                  items={gtiChartItems}
                />
              )}
              {gti.data &&
              (gti.data.freshness.no_data || !gti.data.items.length) ? (
                <EmptyState message="No GTI timeline records." />
              ) : gti.data ? (
                <div className="timeline-list" aria-label="GTI timeline">
                  {gti.data.items.map((item) => (
                    <button
                      key={`${item.day}-${item.region}`}
                      className={
                        selectedGti?.day === item.day &&
                        selectedGti.region === item.region
                          ? "timeline-active"
                          : ""
                      }
                      onClick={() => {
                        setSelectedGtiKey(`${item.day}:${item.region}`);
                        if (!selectedRegion) setSelectedRegion(item.region);
                      }}
                    >
                      <span>{item.day} · {item.region}</span>
                      <strong>
                        {item.status === "NO_DATA" || item.score === null
                          ? "No data"
                          : `${item.score}/100`}
                      </strong>
                    </button>
                  ))}
                </div>
              ) : null}
              {selectedGti && (
                <p className="timeline-selection">
                  Selected: {selectedGti.day} · {selectedGti.region}
                </p>
              )}
            </section>

            <section className="clusters-panel">
              <div className="panel-heading">
                <span className="eyebrow">NARRATIVE CLUSTERS</span>
                <h2>Unavailable</h2>
              </div>
              <EmptyState message="The published API contract has no narrative-cluster endpoint." />
            </section>
        </div>
      )}

      {(activeNav === "Earth Pulse" || activeNav === "Geo Map") && (
        <section className="dashboard-dock" aria-label="GTI trend and recent events">
          <div className="dock-gti">
            <div className="dock-heading">
              <span>GTI TREND</span>
              <strong>
                {globalGti?.status === "OK" && globalGti.score !== null
                  ? globalGti.score.toFixed(1)
                  : "NO SCORE"}
              </strong>
            </div>
            {gtiChartItems.length > 0 && gtiChartRegion ? (
              <GTITrend items={gtiChartItems} region={gtiChartRegion} />
            ) : (
              <p>GTI history unavailable</p>
            )}
          </div>
          <div className="dock-events">
            {activeEvents.slice(0, 2).map((event, index) => (
              <article className={`dock-event dock-event-${index + 1}`} key={event.event_id}>
                <span>{event.category.replaceAll("_", " ")}</span>
                <strong>{event.title}</strong>
                <small>
                  {event.region ?? "Region unresolved"}
                  {event.occurred_at
                    ? ` · ${new Date(event.occurred_at).toLocaleTimeString([], {
                        hour: "2-digit",
                        minute: "2-digit",
                        timeZone: "UTC"
                      })} UTC`
                    : " · time unavailable"}
                </small>
              </article>
            ))}
            {activeEvents.length === 0 && <p>No recent stored events.</p>}
          </div>
          <div className="dock-feed-state">
            <span>{systemState}</span>
            <small>{activeEventsResponse?.pagination.total ?? 0} EVENTS STORED</small>
          </div>
        </section>
      )}

      {activeNav !== "Website / About" && activeNav !== "AI Signals" && (
        <section className={`market-overlay panel-card${activeNav === "Earth Pulse" || activeNav === "Geo Map" ? " market-overlay-hidden" : ""}`}>
          <label>
            <input
              type="checkbox"
              checked={marketOverlayOpen}
              disabled={assets.length === 0}
              onChange={(event) => setMarketOverlayOpen(event.target.checked)}
            />
            Optional market-price overlay
          </label>
          {assets.length === 0 ? (
            <p>Instrument mappings are unavailable until a region with stored assets is selected.</p>
          ) : (
            <>
              <label>
                Instrument
                <select
                  value={selectedInstrument}
                  onChange={(event) => setSelectedInstrument(event.target.value)}
                >
                  {assets.map((asset) => (
                    <option key={asset.instrument} value={asset.instrument}>
                      {asset.display_name ?? asset.instrument} ({asset.instrument})
                    </option>
                  ))}
                </select>
              </label>
              <label>From (local time)<input type="datetime-local" value={from} onChange={(event) => setFrom(event.target.value)} /></label>
              <label>To (local time)<input type="datetime-local" value={to} onChange={(event) => setTo(event.target.value)} /></label>
              {marketOverlayOpen && (!from || !to) && (
                <p>Select both endpoints to request the inclusive UTC market timeline.</p>
              )}
              {from && to && !validTimelineRange && (
                <p role="alert">The start time must not be later than the end time.</p>
              )}
              {timeline.data?.freshness && (
                <FreshnessLine freshness={timeline.data.freshness} />
              )}
              <ApiResourceStatus resource={timeline} path={timelinePath} />
              {timeline.data?.freshness.no_data && (
                <EmptyState message="The API reports no market timeline data." />
              )}
              {timeline.data?.observations.map((observation) => (
                <div className="market-observation" key={`${observation.instrument}-${observation.timestamp}`}>
                  <strong>{observation.instrument}</strong>
                  <span>{observation.timestamp}</span>
                  <span>Close: {observation.close}</span>
                  {observation.period_return !== null && (
                    <span>Period return: {observation.period_return}</span>
                  )}
                  {observation.volatility !== null && (
                    <span>Volatility: {observation.volatility}</span>
                  )}
                </div>
              ))}
              {timeline.data?.predictions.map((prediction) => (
                <div className="market-observation" key={`${prediction.instrument}-${prediction.timestamp}-${prediction.horizon}`}>
                  <strong>{prediction.instrument} risk signal</strong>
                  <span>{prediction.timestamp} · {prediction.horizon}</span>
                  <span>Volatility risk: {displayPercent(prediction.volatility_risk)}</span>
                  <span>Bias: {prediction.bias}</span>
                  <span>Risk regime: {prediction.risk_regime}</span>
                  <span>Confidence: {displayPercent(prediction.confidence)}</span>
                </div>
              ))}
              {timeline.data &&
                !timeline.data.freshness.no_data &&
                timeline.data.observations.length === 0 &&
                timeline.data.predictions.length === 0 && (
                  <EmptyState message="No observations or predictions in this range." />
                )}
            </>
          )}
        </section>
      )}

      <div className="disclaimer" role="note">
        Analytical information only. Signals are not guaranteed outcomes or trading recommendations.
      </div>

      {filterOpen && (
        <div className="filter-drawer" role="dialog" aria-label="Filter drawer">
          <button
            className="drawer-close"
            onClick={() => setFilterOpen(false)}
            aria-label="Close filters"
          >
            ×
          </button>
          <h2>Filters</h2>
          <label htmlFor="region-select-drawer">Stored-data region</label>
          <select
            id="region-select-drawer"
            value={selectedRegion}
            onChange={(event) => setSelectedRegion(event.target.value)}
          >
            <option value="">All regions</option>
            {regions.data?.items.map((item) => (
              <option key={item.region} value={item.region}>{item.region}</option>
            ))}
          </select>
          <label htmlFor="category-select">Event category</label>
          <select
            id="category-select"
            value={selectedCategory}
            onChange={(event) => selectCategory(event.target.value)}
          >
            <option value="">All categories</option>
            {knownCategories.map((category) => (
              <option key={category} value={category}>{category}</option>
            ))}
          </select>
          <p>Categories are populated from stored API event responses.</p>
        </div>
      )}
    </main>
  );
}
