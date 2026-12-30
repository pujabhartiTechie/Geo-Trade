# GeoTrade frontend

The dashboard is a read-only Next.js client for the published GeoTrade
OpenAPI v1 contract. It only reads stored dashboard data; it does not access the
database, start ingestion, run inference, or contact news/market providers.

## API routes

The dashboard uses:

- `GET /api/v1/dashboard/summary`
- `GET /api/v1/dashboard/events` and `/api/v1/dashboard/events/{event_id}`
- `GET /api/v1/dashboard/regions` and `/api/v1/dashboard/regions/{region}/details`
- `GET /api/v1/dashboard/gti`
- `GET /api/v1/market/predictions` and `/api/v1/market/timeline`
- `GET /api/v1/system/status`

Event categories are derived from returned events. Country selection remains
separate from API region selection because the contract defines no country-to-
region mapping. The contract has no narrative-cluster endpoint.

## Environment

Copy `.env.example` to `.env.local`:

- `NEXT_PUBLIC_GEOTRADE_API_BASE_URL`: FastAPI origin (scheme and host; versioned route paths are appended).
- `NEXT_PUBLIC_GEOTRADE_DEMO`: set to `true` only for an explicitly labeled demo.
- `NEXT_PUBLIC_GEOTRADE_API_TIMEOUT_MS`: request timeout in milliseconds.

Do not commit credentials or `.env.local`.
`NEXT_PUBLIC_*` values are embedded at build time; set them before running
`npm run build`.

## Commands

```powershell
npm install
npm run dev
npm run test
npm run typecheck
npm run build
npm run test:e2e
```

The 3D globe uses `react-globe.gl` (Three.js/WebGL). Static country boundaries
come from `world-atlas` and `topojson-client`; the SVG fallback projects the same
country polygons with `d3-geo`. These are bundled static geographic assets, not
live API data. When WebGL is unavailable or globe initialization fails, the
country-selectable SVG map is shown.
