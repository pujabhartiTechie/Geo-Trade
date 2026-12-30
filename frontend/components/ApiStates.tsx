import { FailureState, LoadingState } from "./States";
import type { FreshnessMetadata } from "@/lib/api-types";
import type { ApiResource } from "@/lib/use-api-resource";

export function ApiResourceStatus<T>({
  resource,
  path
}: {
  resource: ApiResource<T>;
  path?: string | null;
}) {
  if (resource.loading) {
    return resource.data ? (
      <p className="resource-note" role="status">
        {path && resource.dataPath !== path
          ? "Showing previously loaded results while this request loads."
          : "Refreshing; previously loaded data is retained."}
      </p>
    ) : (
      <LoadingState />
    );
  }

  if (resource.error) {
    const detail = [
      resource.error.code,
      resource.error.message,
      resource.error.requestId ? `Request ID: ${resource.error.requestId}` : null
    ]
      .filter(Boolean)
      .join(" — ");
    return resource.data ? (
      <div>
        <p className="resource-error" role="alert">
          {path && resource.dataPath !== path
            ? "The new request failed; showing the previous query's results. "
            : "Refresh failed; retained the last successful response. "}
          {detail}
        </p>
        <button className="retry-button" onClick={resource.retry}>Retry</button>
      </div>
    ) : (
      <div>
        <FailureState message={detail} />
        <button className="retry-button" onClick={resource.retry}>Retry</button>
      </div>
    );
  }

  return null;
}

export function FreshnessLine({ freshness }: { freshness: FreshnessMetadata }) {
  const mode = freshness.data_mode === "CACHE" ? "CACHED (CACHE)" : freshness.data_mode;
  return (
    <div className="freshness-line" aria-label="Response freshness">
      <span>{mode}</span>
      {freshness.stale && <strong>STALE</strong>}
      {freshness.no_data && <strong>NO DATA</strong>}
      <span>
        Data as of: {freshness.data_as_of ?? "unavailable"}
      </span>
      <span>Generated: {freshness.generated_at}</span>
    </div>
  );
}
