import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { DemoBanner, EmptyState, LoadingState, StaleState } from "../components/States";
import { ApiResourceStatus, FreshnessLine } from "../components/ApiStates";
import { ApiError } from "../lib/api-client";

describe("dashboard reusable states", () => {
  it("renders loading and empty states distinctly", () => {
    const { rerender } = render(<LoadingState />);
    expect(screen.getByRole("status")).toHaveTextContent("Loading intelligence");
    rerender(<EmptyState />);
    expect(screen.getByRole("status")).toHaveTextContent("No data is available.");
  });

  it("renders stale timestamp without inventing a value", () => {
    render(<StaleState timestamp={null} />);
    expect(screen.getByText("CACHED / STALE")).toBeInTheDocument();
    expect(screen.getByText("Timestamp unavailable")).toBeInTheDocument();
  });

  it("marks demo configuration explicitly", () => {
    render(<DemoBanner />);
    expect(screen.getByRole("status")).toHaveTextContent("DEMO");
  });

  it("renders response mode, stale state, and generated timestamp from the API", () => {
    render(
      <FreshnessLine
        freshness={{
          generated_at: "2026-01-01T00:00:00Z",
          data_as_of: null,
          stale: true,
          no_data: true,
          data_mode: "CACHE"
        }}
      />
    );
    expect(screen.getByText("CACHED (CACHE)")).toBeInTheDocument();
    expect(screen.getByText("STALE")).toBeInTheDocument();
    expect(screen.getByText("NO DATA")).toBeInTheDocument();
    expect(screen.getByText("Data as of: unavailable")).toBeInTheDocument();
    expect(screen.getByText("Generated: 2026-01-01T00:00:00Z")).toBeInTheDocument();
  });

  it("surfaces structured API errors and provides retry", () => {
    const retry = vi.fn();
    render(
      <ApiResourceStatus
        resource={{
          data: null,
          dataPath: null,
          loading: false,
          error: new ApiError(
            "Stored data is temporarily unavailable.",
            503,
            "http",
            "STORAGE_UNAVAILABLE",
            "request-1"
          ),
          retry
        }}
      />
    );
    expect(screen.getByRole("alert")).toHaveTextContent("STORAGE_UNAVAILABLE");
    expect(screen.getByRole("alert")).toHaveTextContent("request-1");
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(retry).toHaveBeenCalledOnce();
  });
});
