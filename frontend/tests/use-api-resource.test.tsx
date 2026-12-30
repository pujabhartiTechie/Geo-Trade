import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { useApiResource } from "../lib/use-api-resource";

describe("useApiResource", () => {
  it("retains the last response after a refresh error", async () => {
    vi.stubEnv("NEXT_PUBLIC_GEOTRADE_API_BASE_URL", "https://api.example.test");
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ value: "last successful result" })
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

    const { result } = renderHook(() => useApiResource<{ value: string }>("/api/v1/test"));
    await waitFor(() => expect(result.current.data?.value).toBe("last successful result"));

    act(() => result.current.retry());
    await waitFor(() => expect(result.current.error?.code).toBe("STORAGE_UNAVAILABLE"));
    expect(result.current.data?.value).toBe("last successful result");
  });
});
