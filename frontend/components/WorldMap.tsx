"use client";

import dynamic from "next/dynamic";
import { Component, useEffect, useMemo, useState, type ReactNode } from "react";
import { geoMercator, geoPath } from "d3-geo";
import type { DashboardEvent } from "@/lib/api-types";
import { countryFeatures } from "@/lib/countries";

const GlobeMap = dynamic(() => import("./GlobeMap"), {
  ssr: false,
  loading: () => (
    <div className="globe-loading" role="status">
      Loading 3D globe
    </div>
  )
});

class GlobeErrorBoundary extends Component<
  { onFailure: () => void; children: ReactNode },
  { hasError: boolean }
> {
  state = { hasError: false };

  static getDerivedStateFromError() {
    return { hasError: true };
  }

  componentDidCatch() {
    this.props.onFailure();
  }

  render() {
    return this.state.hasError ? null : this.props.children;
  }
}

function selectedRegionLabel(region: string, country: string | null) {
  if (!country) return region;
  return country === region ? country : `${country} / ${region}`;
}

export function WorldMap({
  selected,
  onSelect,
  events = []
}: {
  selected: string;
  onSelect: (region: string) => void;
  events?: DashboardEvent[];
}) {
  const [webGlAvailable, setWebGlAvailable] = useState(false);
  const [selectedCountry, setSelectedCountry] = useState<string | null>(null);
  const countryPath = useMemo(
    () =>
      geoPath(
        geoMercator().fitSize([520, 280], {
          type: "FeatureCollection",
          features: countryFeatures
        })
      ),
    []
  );

  useEffect(() => {
    const canvas = document.createElement("canvas");
    const context =
      canvas.getContext("webgl2") ??
      canvas.getContext("webgl") ??
      canvas.getContext("experimental-webgl");
    setWebGlAvailable(Boolean(context));
  }, []);

  if (webGlAvailable) {
    return (
      <section className="map-panel" aria-label="World region map">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">REGION VIEW</span>
            <h2>Global Map</h2>
          </div>
          <span className="mode-chip">3D / EVENT OVERLAY UNAVAILABLE</span>
        </div>
        <GlobeErrorBoundary onFailure={() => setWebGlAvailable(false)}>
          <GlobeMap
            selectedCountry={selectedCountry}
            events={events}
            onCountrySelect={(country) => {
              setSelectedCountry(country);
              onSelect(country);
            }}
          />
        </GlobeErrorBoundary>
        <div className="selected-region">
          Selected region: {selectedRegionLabel(selected, selectedCountry)}
        </div>
        <label className="overlay-unavailable">
          <input type="checkbox" disabled />
          Instrument-price overlay unavailable until API support is defined
        </label>
      </section>
    );
  }

  return (
    <section className="map-panel" aria-label="World region map">
      <div className="panel-heading">
        <div>
          <span className="eyebrow">REGION VIEW</span>
          <h2>Global Map</h2>
        </div>
        <span className="mode-chip">2D FALLBACK / EVENT OVERLAY UNAVAILABLE</span>
      </div>

      <div className="map-canvas">
        <svg
          viewBox="0 0 520 280"
          role="img"
          aria-label="Interactive 2D fallback world map"
        >
          {countryFeatures.map((country, index) => {
            const name = country.properties?.name ?? `Country ${index + 1}`;
            const path = countryPath(country);
            if (!path) return null;
            return (
              <path
                key={country.id ?? name}
                d={path}
                role="button"
                tabIndex={0}
                aria-label={`Select ${name}`}
                onClick={() => {
                  setSelectedCountry(name);
                  onSelect(name);
                }}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    setSelectedCountry(name);
                    onSelect(name);
                  }
                }}
                fill={selectedCountry === name ? "#2c9c85" : "#1b6c53"}
                stroke="#11899a"
                strokeWidth=".35"
                className="country-shape"
              />
            );
          })}
        </svg>
      </div>
      <div className="selected-region">
        Selected region: {selectedRegionLabel(selected, selectedCountry)}
      </div>
      <label className="overlay-unavailable">
        <input type="checkbox" disabled />
        Instrument-price overlay unavailable until API support is defined
      </label>
    </section>
  );
}
