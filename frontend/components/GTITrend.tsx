import type { GTIItem } from "@/lib/api-types";

interface TrendPoint {
  day: string;
  score: number;
  x: number;
  y: number;
}

function trendRuns(items: GTIItem[]): TrendPoint[][] {
  const ordered = [...items].sort((left, right) => left.day.localeCompare(right.day));
  const datedItems = ordered.map((item) => ({
    item,
    timestamp: Date.parse(`${item.day}T00:00:00Z`)
  }));
  const validTimestamps = datedItems
    .filter(({ item }) => item.status === "OK" && item.score !== null)
    .map(({ timestamp }) => timestamp);
  if (!validTimestamps.length) return [];

  const firstDay = Math.min(...datedItems.map(({ timestamp }) => timestamp));
  const lastDay = Math.max(...datedItems.map(({ timestamp }) => timestamp));
  const span = lastDay - firstDay;
  const runs: TrendPoint[][] = [];
  let currentRun: TrendPoint[] = [];

  for (const { item, timestamp } of datedItems) {
    if (item.status !== "OK" || item.score === null) {
      if (currentRun.length) runs.push(currentRun);
      currentRun = [];
      continue;
    }

    const previous = currentRun[currentRun.length - 1];
    if (previous && timestamp - Date.parse(`${previous.day}T00:00:00Z`) > 86_400_000) {
      runs.push(currentRun);
      currentRun = [];
    }

    currentRun.push({
      day: item.day,
      score: item.score,
      x: span === 0 ? 180 : 10 + ((timestamp - firstDay) / span) * 340,
      y: 90 - (item.score / 100) * 80
    });
  }
  if (currentRun.length) runs.push(currentRun);
  return runs;
}

export function GTITrend({ items, region }: { items: GTIItem[]; region: string }) {
  const runs = trendRuns(items);
  const points = runs.flat();
  if (!points.length) {
    return <p className="timeline-note">No scored GTI values to plot.</p>;
  }

  return (
    <svg
      className="gti-trend"
      viewBox="0 0 360 100"
      role="img"
      aria-label={`Stored GTI score trend for ${region}`}
    >
      <title>{points.map(({ day, score }) => `${day}: ${score}`).join("; ")}</title>
      <line x1="10" y1="10" x2="350" y2="10" />
      <line x1="10" y1="90" x2="350" y2="90" />
      <text x="0" y="13">100</text>
      <text x="0" y="93">0</text>
      {runs.map((run, index) =>
        run.length > 1 ? (
          <polyline
            key={`run-${index}`}
            points={run.map(({ x, y }) => `${x},${y}`).join(" ")}
          />
        ) : null
      )}
      {points.map(({ day, score, x, y }) => (
        <circle key={`${day}-${score}`} cx={x} cy={y} r="3" />
      ))}
    </svg>
  );
}
