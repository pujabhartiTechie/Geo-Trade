"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import Globe, { type GlobeMethods } from "react-globe.gl";
import { countryFeatures, type CountryFeature } from "@/lib/countries";

const INITIAL_GLOBE_VIEW = { lat: 20, lng: 0, altitude: 1.55 };

export default function GlobeMap({
  selectedCountry,
  onCountrySelect
}: {
  selectedCountry: string | null;
  onCountrySelect: (country: string) => void;
}) {
  const globeRef = useRef<GlobeMethods | undefined>(undefined);
  const containerRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 1, height: 1 });

  const countries = useMemo(() => countryFeatures, []);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const updateSize = (width: number, height: number) => {
      const nextSize = {
        width: Math.max(1, Math.floor(width)),
        height: Math.max(1, Math.floor(height))
      };
      setSize((current) =>
        current.width === nextSize.width && current.height === nextSize.height
          ? current
          : nextSize
      );
    };
    const resize = () => {
      const bounds = container.getBoundingClientRect();
      updateSize(bounds.width, bounds.height);
    };
    resize();
    if (typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", resize);
      return () => window.removeEventListener("resize", resize);
    }
    const observer = new ResizeObserver((entries) => {
      const bounds = entries[0]?.contentRect;
      if (bounds) updateSize(bounds.width, bounds.height);
    });
    observer.observe(container);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const globe = globeRef.current;
    if (!globe) return;
    globe.controls().autoRotate = true;
    globe.controls().autoRotateSpeed = 0.35;
    globe.controls().enableDamping = true;
    globe.pointOfView(INITIAL_GLOBE_VIEW, 0);
  }, []);

  return (
    <div className="globe-canvas" data-testid="3d-globe" ref={containerRef}>
      <Globe
        ref={globeRef}
        width={size.width}
        height={Math.max(1, Math.floor(size.height * 0.8))}
        backgroundColor="rgba(7,16,17,0)"
        atmosphereColor="#86bcae"
        atmosphereAltitude={0.12}
        polygonsData={countries}
        polygonAltitude={(polygon: object) => {
          const country = polygon as CountryFeature;
          const name = country.properties?.name;
          return name === selectedCountry ? 0.04 : 0.012;
        }}
        polygonCapColor={(polygon: object) => {
          const country = polygon as CountryFeature;
          const name = country.properties?.name;
          return name === selectedCountry ? "#86bcae" : "#1d4a45";
        }}
        polygonSideColor={() => "rgba(29,74,69,0.35)"}
        polygonStrokeColor={() => "#86bcae"}
        polygonLabel={(polygon: object) =>
          ((polygon as CountryFeature).properties?.name as string | undefined) ?? "Country"
        }
        onPolygonClick={(polygon: object) => {
          const name = (polygon as CountryFeature).properties?.name;
          if (name) onCountrySelect(name);
        }}
      />
      <div className="globe-controls" aria-label="Globe controls">
        <button
          aria-label="Zoom in globe"
          onClick={() => {
            const globe = globeRef.current;
            const point = globe?.pointOfView();
            if (globe && point) {
              globe.pointOfView({ ...point, altitude: Math.max(0.2, point.altitude - 0.25) }, 300);
            }
          }}
        >
          +
        </button>
        <button
          aria-label="Zoom out globe"
          onClick={() => {
            const globe = globeRef.current;
            const point = globe?.pointOfView();
            if (globe && point) {
              globe.pointOfView({ ...point, altitude: Math.min(3, point.altitude + 0.25) }, 300);
            }
          }}
        >
          -
        </button>
        <button
          aria-label="Reset globe rotation"
          onClick={() =>
            globeRef.current?.pointOfView(INITIAL_GLOBE_VIEW, 300)
          }
        >
          Reset
        </button>
      </div>
    </div>
  );
}
