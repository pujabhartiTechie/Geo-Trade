"""Stable application errors shared across API and persistence boundaries."""


class GeoTradeError(Exception):
    code = "INTERNAL_ERROR"
    message = "An unexpected error occurred."
    status_code = 500


class InvalidParameterError(GeoTradeError):
    code = "INVALID_PARAMETER"
    message = "The request parameters are invalid."
    status_code = 400


class RecordNotFoundError(GeoTradeError):
    code = "NOT_FOUND"
    message = "The requested record was not found."
    status_code = 404


class StorageUnavailableError(GeoTradeError):
    code = "STORAGE_UNAVAILABLE"
    message = "Stored data is temporarily unavailable."
    status_code = 503


class CacheUnavailableError(Exception):
    """Cache connectivity failed; readers should try committed database data."""
