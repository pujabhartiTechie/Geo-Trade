import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import GlobeMap from "../components/GlobeMap";

vi.mock("react-globe.gl", () => ({
  default: ({
    polygonsData,
    onPolygonClick,
    width,
    height
  }: {
    polygonsData: Array<{ properties?: { name?: string } }>;
    onPolygonClick: (polygon: object) => void;
    width: number;
    height: number;
  }) => {
    const india = polygonsData.find((polygon) => polygon.properties?.name === "India");
    return (
      <button
        data-testid="rendered-globe"
        data-width={width}
        data-height={height}
        onClick={() => india && onPolygonClick(india)}
      >
        Select India on globe
      </button>
    );
  }
}));

afterEach(() => vi.unstubAllGlobals());

describe("3D country selection", () => {
  it("reports the selected static country feature", () => {
    const onCountrySelect = vi.fn();
    render(<GlobeMap selectedCountry={null} onCountrySelect={onCountrySelect} />);
    fireEvent.click(screen.getByRole("button", { name: "Select India on globe" }));
    expect(onCountrySelect).toHaveBeenCalledWith("India");
  });

  it("sizes the renderer to the observed container and uses 80% of its height", async () => {
    class MockResizeObserver implements ResizeObserver {
      constructor(private readonly callback: ResizeObserverCallback) {}

      observe(target: Element) {
        this.callback(
          [
            {
              target,
              contentRect: { width: 640, height: 400 }
            } as ResizeObserverEntry
          ],
          this
        );
      }

      unobserve() {}
      disconnect() {}
    }

    vi.stubGlobal("ResizeObserver", MockResizeObserver);
    render(<GlobeMap selectedCountry={null} onCountrySelect={vi.fn()} />);

    const globe = await screen.findByTestId("rendered-globe");
    expect(globe).toHaveAttribute("data-width", "640");
    expect(globe).toHaveAttribute("data-height", "320");
  });
});
