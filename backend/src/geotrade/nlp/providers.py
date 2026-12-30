"""Shared explicit errors for injected NLP providers."""


class ProviderExecutionError(RuntimeError):
    """An injected provider failed or returned an invalid result."""
