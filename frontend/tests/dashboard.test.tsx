import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type {
  DashboardEvent,
  DataMode,
  GTIItem,
  PredictionItem
} from "../lib/api-types";
import DashboardPage from "../app/page";

const demoEvent = (
  event_id: number,
  category: string,
  title: string
): DashboardEvent => ({
  event_id,
  event_type: category,
  category,
  title,
  summary: null,
  region: "EUROPE",
  country_code: null,
  occurred_at: "2026-01-01T00:00:00Z",
  severity: null,
  arc: null
});

const demoGti = (day: string, score: number): GTIItem => ({
  day,
  scope: "REGION",
  region: "EUROPE",
  status: "OK",
  score,
  components: {},
  formula_version: "demo-formula",
  calculated_at: `${day}T12:00:00Z`
});

function mockDashboardApi({
  events = [],
  gti = [],
  predictions = [],
  dataMode = "DEMO",
  noData = false,
  stale = false
}: {
  events?: DashboardEvent[];
  gti?: GTIItem[];
  predictions?: PredictionItem[];
  dataMode?: DataMode;
  noData?: boolean;
  stale?: boolean;
}) {
  vi.stubEnv("NEXT_PUBLIC_GEOTRADE_API_BASE_URL", "https://api.example.test");
  const freshness = {
    generated_at: "2026-01-02T12:00:00Z",
    data_as_of: "2026-01-02T11:00:00Z",
    stale,
    no_data: noData,
    data_mode: dataMode
  };
  const responses: Record<string, unknown> = {
    "/api/v1/dashboard/summary": {
      freshness,
      global_gti: null,
      active_events_count: noData ? 0 : events.length,
      regions_count: noData ? 0 : 1,
      top_events: events
    },
    "/api/v1/dashboard/events": {
      freshness,
      pagination: { offset: 0, limit: 20, total: events.length, has_more: false },
      items: events
    },
    "/api/v1/dashboard/regions": {
      freshness,
      items: noData ? [] : [{ region: "EUROPE", event_count: events.length, latest_gti: null }]
    },
    "/api/v1/dashboard/gti": {
      freshness,
      pagination: { offset: 0, limit: 100, total: gti.length, has_more: false },
      items: gti
    },
    "/api/v1/market/predictions": {
      freshness,
      pagination: { offset: 0, limit: 20, total: predictions.length, has_more: false },
      items: predictions
    },
    "/api/v1/system/status": {
      checked_at: freshness.generated_at,
      state: "HEALTHY",
      last_successful_run: null,
      storage_available: true
    }
  };
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const path = new URL(String(input)).pathname;
      const body = responses[path];
      return {
        ok: body !== undefined,
        status: body === undefined ? 404 : 200,
        json: async () => body ?? {
          error: {
            code: "NOT_FOUND",
            message: "The requested record was not found.",
            request_id: null
          }
        }
      };
    })
  );
}

describe("GeoTrade dashboard contract-blocked states", () => {
  it("shows unavailable states without fabricated statistics", () => {
    render(<DashboardPage />);
    expect(screen.getAllByText(/UNAVAILABLE/).length).toBeGreaterThan(0);
    expect(screen.queryByText(/BUY|SELL|allocation/i)).not.toBeInTheDocument();
    expect(screen.getByText(/Signals are not guaranteed outcomes or trading recommendations/)).toBeInTheDocument();
  });

  it("selects a country without inventing a region mapping", async () => {
    render(<DashboardPage />);
    fireEvent.click(screen.getByRole("button", { name: "Select India" }));
    expect(await screen.findByText(/Selected country: India/)).toBeInTheDocument();
  });

  it("opens and closes filters and signal panel", () => {
    render(<DashboardPage />);
    fireEvent.click(screen.getByRole("button", { name: "Collapse risk signals" }));
    expect(screen.queryByText("Risk / Market Impact")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Filters" }));
    expect(screen.getByRole("dialog", { name: "Filter drawer" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Close filters" }));
  });

  it("does not present a timeline as empty data when the API is unavailable", () => {
    render(<DashboardPage />);
    expect(screen.getByRole("img", { name: "Interactive 2D fallback world map" })).toBeInTheDocument();
    expect(screen.queryByText("No GTI timeline records.")).not.toBeInTheDocument();
  });

  it("supports clickable fallback countries", () => {
    render(<DashboardPage />);
    fireEvent.click(screen.getByRole("button", { name: "Select India" }));
    expect(screen.getByText(/Selected country: India/)).toBeInTheDocument();
  });

  it("navigates to map, analytical signals, and about views", () => {
    render(<DashboardPage />);
    fireEvent.click(screen.getByRole("tab", { name: "Geo Map" }));
    expect(screen.getByRole("region", { name: "World region map" })).toBeInTheDocument();
    expect(screen.queryByText("Risk / Market Impact")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "AI Signals" }));
    expect(screen.getByText("Risk / Market Impact")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "Website / About" }));
    expect(screen.getByRole("heading", { name: "Geopolitical risk intelligence" })).toBeInTheDocument();
  });

  it("does not invent event categories before an API response arrives", () => {
    render(<DashboardPage />);
    expect(screen.queryByRole("button", { name: "Conflict" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "All" })).toBeInTheDocument();
  });

  it("filters events using categories returned by the API", async () => {
    mockDashboardApi({
      events: [
        demoEvent(1, "SANCTIONS", "Demo sanctions event"),
        demoEvent(2, "CONFLICT", "Demo conflict event")
      ]
    });
    render(<DashboardPage />);

    fireEvent.click(await screen.findByRole("button", { name: /^SANCTIONS$/ }));
    expect(await screen.findByText("Demo sanctions event")).toBeInTheDocument();
    expect(screen.queryByText("Demo conflict event")).not.toBeInTheDocument();
  });

  it("selects a stored GTI timeline record and plots only returned scores", async () => {
    mockDashboardApi({
      gti: [demoGti("2026-01-02", 42), demoGti("2026-01-01", 38)]
    });
    render(<DashboardPage />);

    expect(
      await screen.findByRole("img", { name: "Stored GTI score trend for EUROPE" })
    ).toBeInTheDocument();
    fireEvent.click(await screen.findByRole("button", { name: /2026-01-01 · EUROPE/ }));
    expect(screen.getByText("Selected: 2026-01-01 · EUROPE")).toBeInTheDocument();
  });

  it("shows API-reported demo mode and stale status", async () => {
    mockDashboardApi({ dataMode: "DEMO", noData: true, stale: true });
    render(<DashboardPage />);

    expect(await screen.findByText(/API reports DEMO data/)).toBeInTheDocument();
    expect(await screen.findAllByText("STALE")).not.toHaveLength(0);
  });

  it("shows unavailable prediction data without inventing confidence or trade actions", async () => {
    mockDashboardApi({ noData: true });
    render(<DashboardPage />);
    fireEvent.click(screen.getByRole("tab", { name: "AI Signals" }));

    expect(await screen.findByText("No stored prediction data.")).toBeInTheDocument();
    expect(screen.queryByText(/BUY|SELL|Confidence/)).not.toBeInTheDocument();
  });
});
