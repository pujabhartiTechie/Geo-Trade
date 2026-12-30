export function LoadingState({ label = "Loading intelligence" }: { label?: string }) {
  return (
    <div className="state-card" role="status" aria-live="polite">
      <span className="pulse-dot" />
      {label}
    </div>
  );
}

export function EmptyState({ message = "No data is available." }: { message?: string }) {
  return (
    <div className="state-card" role="status">
      {message}
    </div>
  );
}

export function FailureState({ message }: { message: string }) {
  return (
    <div className="state-card state-error" role="alert">
      <strong>Data unavailable</strong>
      <span>{message}</span>
    </div>
  );
}

export function StaleState({ timestamp }: { timestamp: string | null }) {
  return (
    <div className="state-card" role="status">
      <strong>CACHED / STALE</strong>
      <span>{timestamp ? `Response timestamp: ${timestamp}` : "Timestamp unavailable"}</span>
    </div>
  );
}

export function DemoBanner({ responseDemo = false }: { responseDemo?: boolean }) {
  return (
    <div className="demo-banner" role="status">
      {responseDemo
        ? "API reports DEMO data; values are not live production data."
        : "DEMO UI configuration is enabled; API response modes are shown separately."}
    </div>
  );
}
