import { describe, expect, it, vi, afterEach } from "vitest";
import { ApiError, getApi } from "../lib/api-client";

afterEach(() => vi.unstubAllGlobals());

describe("getApi", () => {
  it("returns successful JSON without assuming backend envelope fields", async () => {
    vi.stubEnv("NEXT_PUBLIC_GEOTRADE_API_BASE_URL", "https://api.example.test");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ timestamp: "2026-12-30T10:00:00Z", mode: "LIVE" })
    }));

    const result = await getApi<{ timestamp: string; mode: "LIVE" }>("/api/v1/test");
    expect(result.data).toEqual({ timestamp: "2026-12-30T10:00:00Z", mode: "LIVE" });
  });

  it("maps HTTP failures", async () => {
    vi.stubEnv("NEXT_PUBLIC_GEOTRADE_API_BASE_URL", "https://api.example.test");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: false, status: 503 }));

    await expect(getApi("/api/v1/test")).rejects.toMatchObject({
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
    await expect(getApi("/api/v1/test")).rejects.toBeInstanceOf(ApiError);
  });
});
