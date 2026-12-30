import { describe, expect, it, vi, afterEach } from "vitest";
import { ApiError, getApi } from "../lib/api-client";
import type { DashboardSummaryResponse } from "../lib/api-types";

afterEach(() => vi.unstubAllGlobals());

describe("getApi", () => {
  it("returns successful JSON without assuming backend envelope fields", async () => {
    vi.stubEnv("NEXT_PUBLIC_GEOTRADE_API_BASE_URL", "https://api.example.test");
    const response: DashboardSummaryResponse = {
      freshness: {
        generated_at: "2026-01-01T00:00:00Z",
        data_as_of: null,
        stale: false,
        no_data: true,
        data_mode: "DEMO"
      },
      global_gti: null,
      active_events_count: 0,
      regions_count: 0,
      top_events: []
    };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: true,
      json: async () => response
    }));

    const result = await getApi<DashboardSummaryResponse>("/api/v1/dashboard/summary");
    expect(result.data).toEqual(response);
    expect(result.data.freshness.data_mode).toBe("DEMO");
  });

  it("maps HTTP failures", async () => {
    vi.stubEnv("NEXT_PUBLIC_GEOTRADE_API_BASE_URL", "https://api.example.test");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: false, status: 503 }));

    await expect(getApi("/api/v1/dashboard/summary")).rejects.toMatchObject({
      status: 503,
      kind: "http"
    });
  });

  it("maps the contract error envelope", async () => {
    vi.stubEnv("NEXT_PUBLIC_GEOTRADE_API_BASE_URL", "https://api.example.test");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: false,
      status: 503,
      json: async () => ({
        error: {
          code: "STORAGE_UNAVAILABLE",
          message: "Stored data is temporarily unavailable.",
          request_id: "demo-request-id"
        }
      })
    }));

    await expect(getApi("/api/v1/dashboard/summary")).rejects.toMatchObject({
      status: 503,
      kind: "http",
      code: "STORAGE_UNAVAILABLE",
      message: "Stored data is temporarily unavailable.",
      requestId: "demo-request-id"
    });
  });

  it("reports an unconfigured API without a fabricated result", async () => {
    vi.stubEnv("NEXT_PUBLIC_GEOTRADE_API_BASE_URL", "");
    await expect(getApi("/api/v1/dashboard/summary")).rejects.toBeInstanceOf(ApiError);
  });
});
