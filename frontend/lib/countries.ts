import { feature } from "topojson-client";
import countriesTopology from "world-atlas/countries-110m.json";
import type { Feature, FeatureCollection, Geometry } from "geojson";

export type CountryProperties = { name?: string };
export type CountryFeature = Feature<Geometry, CountryProperties>;

const topology = countriesTopology as unknown as {
  objects: { countries: never };
};

export const countryFeatures = (
  feature(topology as never, topology.objects.countries) as unknown as FeatureCollection<
    Geometry,
    CountryProperties
  >
).features;
