"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import Globe, { type GlobeMethods } from "react-globe.gl";
import type { DashboardEvent } from "@/lib/api-types";
import { countryFeatures, type CountryFeature } from "@/lib/countries";

export default function GlobeMap({
  selectedCountry,
  onCountrySelect,
  events = []
}: {
  selectedCountry: string | null;
  onCountrySelect: (country: string) => void;
  events?: DashboardEvent[];
}) {
  const globeRef = useRef<GlobeMethods | undefined>(undefined);
  const containerRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(520);
  const [height, setHeight] = useState(440);

  const countries = useMemo(() => countryFeatures, []);
  const globeTexture = useMemo(
    () =>
      `data:image/svg+xml,${encodeURIComponent(
        '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="512"><defs><radialGradient id="o"><stop stop-color="#0d2943"/><stop offset="1" stop-color="#041126"/></radialGradient></defs><rect width="1024" height="512" fill="url(#o)"/><path d="M0 128h1024M0 256h1024M0 384h1024M256 0v512M512 0v512M768 0v512" stroke="#2d7590" stroke-opacity=".13" stroke-width="1"/></svg>'
      )}`,
    []
  );
  const eventSeverityByCountry = useMemo(() => {
    const displayNames = new Intl.DisplayNames(["en"], { type: "region" });
    const severities = new Map<string, number>();
    for (const event of events) {
      if (!event.country_code || event.severity === null) continue;
      const countryName = displayNames.of(event.country_code);
      if (!countryName) continue;
      const key = countryName.toLocaleLowerCase();
      severities.set(key, Math.max(severities.get(key) ?? 0, event.severity));
    }
    return severities;
  }, [events]);

  const countrySeverity = (country: CountryFeature) => {
    const name = country.properties?.name?.toLocaleLowerCase() ?? "";
    for (const [eventCountry, severity] of eventSeverityByCountry) {
      if (name.includes(eventCountry) || eventCountry.includes(name)) return severity;
    }
    return null;
  };

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const resize = () => {
      setWidth(Math.max(1, Math.floor(container.clientWidth)));
      setHeight(Math.max(320, Math.floor(container.clientHeight)));
    };
    resize();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(resize);
    observer.observe(container);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const globe = globeRef.current;
    if (!globe) return;
    globe.controls().autoRotate = true;
    globe.controls().autoRotateSpeed = 0.35;
    globe.controls().enableDamping = true;
    globe.pointOfView({ lat: 20, lng: -72, altitude: 1.55 }, 0);
  }, []);

  return (
    <div className="globe-canvas" data-testid="3d-globe" ref={containerRef}>
      <Globe
        ref={globeRef}
        width={width}
        height={height}
        backgroundColor="rgba(7,16,17,0)"
        globeImageUrl={globeTexture}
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
          const severity = countrySeverity(country);
          if (name === selectedCountry) return "#2c9c85";
          if (severity !== null && severity >= 0.65) return "#d94b50";
          if (severity !== null && severity >= 0.45) return "#d58b22";
          if (severity !== null) return "#118bb8";
          return "#1b6c53";
        }}
        polygonSideColor={() => "rgba(13,82,72,0.42)"}
        polygonStrokeColor={() => "#11899a"}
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
          onClick={() => globeRef.current?.pointOfView({ lat: 20, lng: -72, altitude: 1.55 }, 300)}
        >
          Reset
        </button>
      </div>
    </div>
  );
}
