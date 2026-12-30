import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import GlobeMap from "../components/GlobeMap";

vi.mock("react-globe.gl", () => ({
  default: ({
    polygonsData,
    onPolygonClick
  }: {
    polygonsData: Array<{ properties?: { name?: string } }>;
    onPolygonClick: (polygon: object) => void;
  }) => {
    const india = polygonsData.find((polygon) => polygon.properties?.name === "India");
    return (
      <button onClick={() => india && onPolygonClick(india)}>
        Select India on globe
      </button>
    );
  }
}));

describe("3D country selection", () => {
  it("reports the selected static country feature", () => {
    const onCountrySelect = vi.fn();
    render(<GlobeMap selectedCountry={null} onCountrySelect={onCountrySelect} />);
    fireEvent.click(screen.getByRole("button", { name: "Select India on globe" }));
    expect(onCountrySelect).toHaveBeenCalledWith("India");
  });
});
