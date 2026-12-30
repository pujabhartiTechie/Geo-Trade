import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { useApiResource } from "../lib/use-api-resource";

describe("useApiResource", () => {
  it("retains the last response after a refresh error", async () => {
    vi.stubEnv("NEXT_PUBLIC_GEOTRADE_API_BASE_URL", "https://api.example.test");
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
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
        })
      })
      .mockResolvedValueOnce({
        ok: false,
        status: 503,
        json: async () => ({
          error: {
            code: "STORAGE_UNAVAILABLE",
            message: "Stored data is temporarily unavailable.",
            request_id: null
          }
        })
      });
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() =>
      useApiResource<{ freshness: { data_mode: string } }>("/api/v1/dashboard/summary")
    );
    await waitFor(() => expect(result.current.data?.freshness.data_mode).toBe("DEMO"));

    act(() => result.current.retry());
    await waitFor(() => expect(result.current.error?.code).toBe("STORAGE_UNAVAILABLE"));
    expect(result.current.data?.freshness.data_mode).toBe("DEMO");
  });
});
