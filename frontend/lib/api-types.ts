export type DataMode = "CACHE" | "DATABASE" | "DEMO";

export interface FreshnessMetadata {
  generated_at: string;
  data_as_of: string | null;
  stale: boolean;
  no_data: boolean;
  data_mode: DataMode;
}

export interface PaginationMetadata {
  offset: number;
  limit: number;
  total: number;
  has_more: boolean;
}

export interface ApiErrorResponse {
  error: {
    code: string;
    message: string;
    request_id: string | null;
  };
}

export interface EventArc {
  source: string;
  target: string;
}

export interface DashboardEvent {
  event_id: number;
  event_type: string;
  category: string;
  title: string;
  summary: string | null;
  region: string | null;
  country_code: string | null;
  occurred_at: string | null;
  severity: number | null;
  arc: EventArc | null;
}

export interface GTIItem {
  day: string;
  scope: string;
  region: string;
  status: "OK" | "NO_DATA";
  score: number | null;
  components: Record<string, number>;
  formula_version: string;
  calculated_at: string;
}

export interface PredictionItem {
  instrument: string;
  region: string;
  timestamp: string;
  horizon: string;
  volatility_risk: number;
  bias: "BULLISH" | "BEARISH" | "NEUTRAL";
  risk_regime: "LOW" | "MEDIUM" | "HIGH";
  confidence: number;
  model_version: string;
  feature_version: string;
}

export interface MarketObservationItem {
  instrument: string;
  timestamp: string;
  open: number | null;
  high: number | null;
  low: number | null;
  close: number;
  period_return: number | null;
  volatility: number | null;
}

export interface RegionSummary {
  region: string;
  event_count: number;
  latest_gti: GTIItem | null;
}

export interface AssetMapping {
  instrument: string;
  asset_class: string | null;
  display_name: string | null;
}

export interface JobRunSummary {
  job_name: string;
  status: "SCHEDULED" | "QUEUED" | "RUNNING" | "RETRYING" | "SUCCEEDED" | "PARTIAL" | "FAILED";
  started_at: string | null;
  finished_at: string | null;
  records_processed: number;
  error_count: number;
}

export interface DashboardSummaryResponse {
  freshness: FreshnessMetadata;
  global_gti: GTIItem | null;
  active_events_count: number;
  regions_count: number;
  top_events: DashboardEvent[];
}

export interface EventsResponse {
  freshness: FreshnessMetadata;
  pagination: PaginationMetadata;
  items: DashboardEvent[];
}

export interface EventDetailResponse {
  freshness: FreshnessMetadata;
  event: DashboardEvent;
}

export interface RegionsResponse {
  freshness: FreshnessMetadata;
  items: RegionSummary[];
}

export interface RegionDetailsResponse {
  freshness: FreshnessMetadata;
  region: string;
  assets: AssetMapping[];
  events: DashboardEvent[];
  latest_gti: GTIItem | null;
  predictions: PredictionItem[];
}

export interface GTIResponse {
  freshness: FreshnessMetadata;
  pagination: PaginationMetadata;
  items: GTIItem[];
}

export interface MarketPredictionsResponse {
  freshness: FreshnessMetadata;
  pagination: PaginationMetadata;
  items: PredictionItem[];
}

export interface MarketTimelineResponse {
  freshness: FreshnessMetadata;
  instrument: string;
  observations: MarketObservationItem[];
  predictions: PredictionItem[];
}

export interface SystemStatusResponse {
  checked_at: string;
  state: "HEALTHY" | "DEGRADED" | "UNAVAILABLE";
  last_successful_run: JobRunSummary | null;
  storage_available: boolean;
}
