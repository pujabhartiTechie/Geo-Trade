import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import DashboardPage from "../app/page";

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
});
