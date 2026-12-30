# GeoTrade frontend

The dashboard is a read-only Next.js client. It does not make API requests until
Dev 1 publishes an OpenAPI document and response examples.

## Environment

Copy `.env.example` to `.env.local`:

- `NEXT_PUBLIC_GEOTRADE_API_BASE_URL`: versioned FastAPI origin.
- `NEXT_PUBLIC_GEOTRADE_DEMO`: set to `true` only for an explicitly labeled demo.
- `NEXT_PUBLIC_GEOTRADE_API_TIMEOUT_MS`: request timeout in milliseconds.

Do not commit credentials or `.env.local`.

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
