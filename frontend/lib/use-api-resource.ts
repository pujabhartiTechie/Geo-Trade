"use client";

import { useEffect, useState } from "react";
import { useCallback } from "react";
import { ApiError, getApi } from "./api-client";

interface ResourceState<T> {
  data: T | null;
  dataPath: string | null;
  loading: boolean;
  error: ApiError | null;
}

export interface ApiResource<T> extends ResourceState<T> {
  retry: () => void;
}

export function useApiResource<T>(path: string | null): ApiResource<T> {
  const [resource, setResource] = useState<ResourceState<T>>({
    data: null,
    dataPath: null,
    loading: false,
    error: null
  });
  const [retryToken, setRetryToken] = useState(0);
  const retry = useCallback(() => setRetryToken((value) => value + 1), []);

  useEffect(() => {
    if (!path) {
      setResource((previous) => ({ ...previous, loading: false, error: null }));
      return;
    }

    const controller = new AbortController();
    setResource((previous) => ({ ...previous, loading: true, error: null }));
    getApi<T>(path, controller.signal)
      .then(({ data }) => {
        setResource({ data, dataPath: path, loading: false, error: null });
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setResource((previous) => ({
          ...previous,
          loading: false,
          error: error instanceof ApiError
            ? error
            : new ApiError("Unable to load this data")
        }));
      });

    return () => controller.abort();
  }, [path, retryToken]);

  return { ...resource, retry };
}
