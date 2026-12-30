import { test, expect } from "../../frontend/node_modules/@playwright/test";

test("dashboard loads without unsupported recommendations or fabricated values", async ({ page }) => {
  await page.goto("/");

  await expect(page.getByRole("main")).toBeVisible();
  await expect(page.getByText("UNAVAILABLE").first()).toBeVisible();
  await expect(page.getByText(/Signals are not guaranteed outcomes or trading recommendations/)).toBeVisible();
  await expect(page.getByText(/BUY|SELL|Portfolio allocation/i)).toHaveCount(0);
});

test("desktop top row aligns region, globe, and signals without horizontal overflow", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/");

  const layout = await page.evaluate(() => {
    const region = document.querySelector(".region-picker")?.getBoundingClientRect();
    const map = document.querySelector(".map-panel")?.getBoundingClientRect();
    const signals = document.querySelector(".signal-panel")?.getBoundingClientRect();
    return {
      regionTop: region?.top,
      mapTop: map?.top,
      signalsTop: signals?.top,
      scrollWidth: document.documentElement.scrollWidth,
      clientWidth: document.documentElement.clientWidth
    };
  });

  expect(layout.regionTop).toBe(layout.mapTop);
  expect(layout.mapTop).toBe(layout.signalsTop);
  expect(layout.scrollWidth).toBeLessThanOrEqual(layout.clientWidth);
});

test("region selection, filters, signal panel, and timeline work", async ({ page }) => {
  await page.goto("/");

  await page.getByRole("button", { name: "Select India" }).click();
  await expect(page.getByText(/Selected country: India/)).toBeVisible();

  await page.getByRole("button", { name: "Collapse risk signals" }).click();
  await expect(page.getByText("Risk / Market Impact")).toHaveCount(0);

  await page.getByRole("button", { name: "Filters" }).click();
  await expect(page.getByRole("dialog", { name: "Filter drawer" })).toBeVisible();
});

test("navigation changes dashboard view", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("tab", { name: "Geo Map" }).click();
  await expect(page.getByRole("region", { name: "World region map" })).toBeVisible();
  await expect(page.getByText("Risk / Market Impact")).toHaveCount(0);

  await page.getByRole("tab", { name: "AI Signals" }).click();
  await expect(page.getByText("Risk / Market Impact")).toBeVisible();

  await page.getByRole("tab", { name: "Website / About" }).click();
  await expect(page.getByRole("heading", { name: "Geopolitical risk intelligence" })).toBeVisible();
});

test("2D fallback and planned portfolio destination are visible", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("img", { name: "Interactive 2D fallback world map" })).toBeVisible();
  await page.getByRole("button", { name: "Select Australia" }).click();
  await expect(page.getByText(/Selected country: Australia/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Portfolio — Planned" })).toBeDisabled();
});

test("renders the documented demo no-data response without showing zero as a measurement", async ({ page }) => {
  const freshness = {
    generated_at: "2026-01-01T00:00:00Z",
    data_as_of: null,
    stale: false,
    no_data: true,
    data_mode: "DEMO"
  };
  const responses: Record<string, object> = {
    "/api/v1/dashboard/summary": {
      freshness,
      global_gti: null,
      active_events_count: 0,
      regions_count: 0,
      top_events: []
    },
    "/api/v1/dashboard/events": {
      freshness,
      pagination: { offset: 0, limit: 20, total: 0, has_more: false },
      items: []
    },
    "/api/v1/dashboard/regions": { freshness, items: [] },
    "/api/v1/dashboard/gti": {
      freshness,
      pagination: { offset: 0, limit: 100, total: 0, has_more: false },
      items: []
    },
    "/api/v1/market/predictions": {
      freshness,
      pagination: { offset: 0, limit: 20, total: 0, has_more: false },
      items: []
    },
    "/api/v1/system/status": {
      checked_at: "2026-01-01T00:00:00Z",
      state: "DEGRADED",
      last_successful_run: null,
      storage_available: true
    }
  };

  await page.route("**/api/v1/**", async (route) => {
    const pathname = new URL(route.request().url()).pathname;
    const body = responses[pathname];
    await route.fulfill({
      status: body ? 200 : 404,
      contentType: "application/json",
      body: JSON.stringify(body ?? {
        error: {
          code: "NOT_FOUND",
          message: "The requested record was not found.",
          request_id: "demo-request-id"
        }
      })
    });
  });

  await page.goto("/");
  await expect(page.getByText("DEMO", { exact: true }).first()).toBeVisible();
  await expect(page.locator(".summary-metrics")).toContainText("No data");
  await expect(page.locator(".summary-metrics")).not.toContainText("0");
  await expect(page.getByText("Generated: 2026-01-01T00:00:00Z").first()).toBeVisible();
  await expect(page.getByText("DEGRADED").first()).toBeVisible();
  await expect(page.getByText("No stored prediction data.")).toBeVisible();
  await expect(page.getByText("Confidence", { exact: true })).toHaveCount(0);
});

test("populates event categories from the documented API response", async ({ page }) => {
  const response = {
    freshness: {
      generated_at: "2026-01-01T00:00:00Z",
      data_as_of: null,
      stale: false,
      no_data: false,
      data_mode: "DEMO"
    },
    pagination: { offset: 0, limit: 20, total: 1, has_more: false },
    items: [{
      event_id: 1,
      event_type: "DEMO_EVENT",
      category: "DEMO_EVENT",
      title: "Demo event",
      summary: null,
      region: null,
      country_code: null,
      occurred_at: null,
      severity: null,
      arc: null
    }]
  };
  await page.route("**/api/v1/dashboard/events**", (route) => {
    const pathname = new URL(route.request().url()).pathname;
    const body = pathname.endsWith("/1")
      ? { freshness: response.freshness, event: response.items[0] }
      : response;
    return route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(body)
    });
  });

  await page.goto("/");
  await expect(page.getByRole("button", { name: "DEMO_EVENT", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "DEMO_EVENT", exact: true }).click();
  await expect(page.getByText("Demo event", { exact: true })).toBeVisible();
  await page.getByText("Demo event", { exact: true }).click();
  await expect(page.getByRole("heading", { name: "Event detail" })).toBeVisible();
  await expect(page.getByText("Summary unavailable.")).toBeVisible();
  await expect(page.getByText("DEMO", { exact: true }).first()).toBeVisible();
});

test("selects only API-returned regions and reads their detail response", async ({ page }) => {
  const freshness = {
    generated_at: "2026-01-01T00:00:00Z",
    data_as_of: null,
    stale: false,
    no_data: false,
    data_mode: "DEMO"
  };
  const detail = {
    freshness: { ...freshness, no_data: true },
    region: "DEMO_REGION",
    assets: [],
    events: [],
    latest_gti: null,
    predictions: []
  };
  await page.route("**/api/v1/dashboard/regions**", (route) => {
    const pathname = new URL(route.request().url()).pathname;
    const body = pathname.endsWith("/details")
      ? detail
      : {
          freshness,
          items: [{ region: "DEMO_REGION", event_count: 0, latest_gti: null }]
        };
    return route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(body)
    });
  });

  await page.goto("/");
  await page.getByLabel("Select stored-data region").selectOption("DEMO_REGION");
  await expect(page.getByText("No stored details for DEMO_REGION.")).toBeVisible();
  await expect(page.getByText("Selected region: DEMO_REGION")).toBeVisible();
});

test("selects a returned GTI timeline record without inventing a score", async ({ page }) => {
  const response = {
    freshness: {
      generated_at: "2026-01-01T00:00:00Z",
      data_as_of: null,
      stale: false,
      no_data: false,
      data_mode: "DEMO"
    },
    pagination: { offset: 0, limit: 100, total: 1, has_more: false },
    items: [{
      day: "2026-01-01",
      scope: "REGION",
      region: "DEMO_REGION",
      status: "NO_DATA",
      score: null,
      components: {},
      formula_version: "DEMO",
      calculated_at: "2026-01-01T00:00:00Z"
    }]
  };
  await page.route("**/api/v1/dashboard/gti**", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(response)
    })
  );

  await page.goto("/");
  await page.getByRole("button", { name: /2026-01-01 · DEMO_REGION/ }).click();
  await expect(page.getByText("Selected: 2026-01-01 · DEMO_REGION")).toBeVisible();
  await expect(page.getByRole("button", { name: /2026-01-01 · DEMO_REGION/ })).toContainText("No data");
});
