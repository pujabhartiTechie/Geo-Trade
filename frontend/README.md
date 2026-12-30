# GeoTrade frontend

The dashboard is a read-only Next.js client that consumes the published
`backend/contracts/openapi-v1.json` response shapes. It calls only the
versioned GET routes. Narrative-cluster data, event-arc coordinates, and
country-to-region mappings are not present in the current API contract, so the
UI labels those capabilities unavailable rather than inferring them.

## Environment

Copy `.env.example` to `.env.local`:

- `NEXT_PUBLIC_GEOTRADE_API_BASE_URL`: versioned FastAPI origin.
- `NEXT_PUBLIC_GEOTRADE_DEMO`: set to `true` only for an explicitly labeled demo.
- `NEXT_PUBLIC_GEOTRADE_API_TIMEOUT_MS`: request timeout in milliseconds.
- `GEOTRADE_API_PROXY_TARGET`: optional server-side target for the local Next.js
  `/api/v1` rewrite, avoiding cross-origin browser requests during development.

Do not commit credentials or `.env.local`.

## Commands

```powershell
npm ci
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
