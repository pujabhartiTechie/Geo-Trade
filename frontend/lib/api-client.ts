export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
    readonly kind: "network" | "http" | "timeout" | "invalid" = "network",
    readonly code?: string,
    readonly requestId?: string | null
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export interface ApiResult<T> {
  data: T;
}

export const apiConfig = {
  get baseUrl() {
    return process.env.NEXT_PUBLIC_GEOTRADE_API_BASE_URL?.replace(/\/$/, "") ?? "";
  },
  get timeoutMs() {
    return Number(process.env.NEXT_PUBLIC_GEOTRADE_API_TIMEOUT_MS ?? "10000");
  },
  get demo() {
    return process.env.NEXT_PUBLIC_GEOTRADE_DEMO === "true";
  }
};

export async function getApi<T>(path: string, signal?: AbortSignal): Promise<ApiResult<T>> {
  const baseUrl = process.env.NEXT_PUBLIC_GEOTRADE_API_BASE_URL?.replace(/\/$/, "") ?? "";
  const timeoutMs = Number(process.env.NEXT_PUBLIC_GEOTRADE_API_TIMEOUT_MS ?? "10000");
  if (!baseUrl) {
    throw new ApiError("API base URL is not configured", undefined, "invalid");
  }

  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  signal?.addEventListener("abort", () => controller.abort(), { once: true });

  try {
    const response = await fetch(`${baseUrl}${path}`, {
      headers: { Accept: "application/json" },
      signal: controller.signal
    });
    if (!response.ok) {
      let code: string | undefined;
      let message = `API request failed (${response.status})`;
      let requestId: string | null | undefined;
      try {
        const body: unknown = await response.json();
        if (typeof body === "object" && body !== null && "error" in body) {
          const apiError = (body as { error?: unknown }).error;
          if (typeof apiError === "object" && apiError !== null) {
            const detail = apiError as { code?: unknown; message?: unknown; request_id?: unknown };
            if (typeof detail.code === "string") code = detail.code;
            if (typeof detail.message === "string") message = detail.message;
            if (typeof detail.request_id === "string" || detail.request_id === null) {
              requestId = detail.request_id;
            }
          }
        }
      } catch {
        // Non-JSON error bodies still surface as an HTTP error.
      }
      throw new ApiError(message, response.status, "http", code, requestId);
    }

    return { data: (await response.json()) as T };
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error instanceof Error && error.name === "AbortError") {
      throw new ApiError("API request timed out", undefined, "timeout");
    }
    throw new ApiError("Unable to reach the API", undefined, "network");
  } finally {
    window.clearTimeout(timeout);
  }
}
