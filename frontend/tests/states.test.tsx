import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { DemoBanner, EmptyState, LoadingState, StaleState } from "../components/States";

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
});
