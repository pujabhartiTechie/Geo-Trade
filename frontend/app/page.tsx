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
    const returnedCategories = events.data?.items.map((item) => item.category) ?? [];
    if (returnedCategories.length > 0) {
      setKnownCategories((previous) =>
        Array.from(new Set([...previous, ...returnedCategories]))
      );
    }
  }, [events.data]);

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

  const activeEvents =
    events.data?.items.filter(
      (event) => !selectedCategory || event.category === selectedCategory
    ) ?? [];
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
  const riskRegimes = Array.from(
    new Set(predictions.data?.items.map((item) => item.risk_regime) ?? [])
  );
  const systemState = system.data?.state ?? "UNAVAILABLE";
  const globalGti = summary.data?.global_gti;
  const hasDemoConfig = apiConfig.demo;
  const hasDemoResponse = [
    summary.data?.freshness.data_mode,
    events.data?.freshness.data_mode,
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
          <span className="brand-mark">GT</span>
          <span>GEOTRADE</span>
        </button>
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
      ) : (
        <div className="dashboard-grid" data-view={activeNav}>
          {activeNav !== "AI Signals" && (
            <section className="map-and-region">
              <WorldMap
                selected={selectedRegion || "All regions"}
                onSelect={setSelectedCountry}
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
          )}

          {activeNav !== "Geo Map" && (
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
                  {predictions.data &&
                  (predictions.data.freshness.no_data ||
                    predictions.data.items.length === 0) ? (
                    <EmptyState message="No stored prediction data." />
                  ) : predictions.data ? (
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
                  ) : null}
                </>
              )}
            </aside>
          )}

          {activeNav !== "AI Signals" && activeNav !== "Geo Map" && (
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
          )}

          {activeNav !== "AI Signals" && (
            <section className="events-panel">
              <div className="panel-heading">
                <div>
                  <span className="eyebrow">LATEST EVENTS</span>
                  <h2>Recent activity</h2>
                </div>
              </div>
              {events.data?.freshness && (
                <FreshnessLine freshness={events.data.freshness} />
              )}
              <ApiResourceStatus resource={events} path={eventsPath} />
              <div className="category-filter" aria-label="Event categories">
                <button
                  className={selectedCategory === "" ? "filter-active" : ""}
                  onClick={() => setSelectedCategory("")}
                >
                  All
                </button>
                {knownCategories.map((category) => (
                  <button
                    key={category}
                    className={selectedCategory === category ? "filter-active" : ""}
                    onClick={() => setSelectedCategory(category)}
                  >
                    {category}
                  </button>
                ))}
              </div>
              {events.data &&
              (events.data.freshness.no_data || activeEvents.length === 0) ? (
                <EmptyState
                  message={
                    events.data?.freshness.no_data
                      ? "The API reports no event data."
                      : "No matching events."
                  }
                />
              ) : events.data ? (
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
                  {eventDetail.data?.freshness && (
                    <FreshnessLine freshness={eventDetail.data.freshness} />
                  )}
                  <ApiResourceStatus resource={eventDetail} path={eventDetailPath} />
                  {eventDetail.data && (
                    <>
                      <strong>{eventDetail.data.event.title}</strong>
                      <p>{eventDetail.data.event.summary ?? "Summary unavailable."}</p>
                    </>
                  )}
                </section>
              )}
            </section>
          )}

          {activeNav !== "Geo Map" && (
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
          )}

          {activeNav !== "Geo Map" && activeNav !== "AI Signals" && (
            <section className="clusters-panel">
              <div className="panel-heading">
                <span className="eyebrow">NARRATIVE CLUSTERS</span>
                <h2>Unavailable</h2>
              </div>
              <EmptyState message="The published API contract has no narrative-cluster endpoint." />
            </section>
          )}
        </div>
      )}

      {activeNav !== "Website / About" && activeNav !== "AI Signals" && (
        <section className="market-overlay panel-card">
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
          <label htmlFor="category-select">Event category</label>
          <select
            id="category-select"
            value={selectedCategory}
            onChange={(event) => setSelectedCategory(event.target.value)}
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
