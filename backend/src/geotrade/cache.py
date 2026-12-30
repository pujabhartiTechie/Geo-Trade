"""Dashboard snapshot cache port and explicit cache-disabled implementation."""

from typing import Protocol

from geotrade.read_models import DashboardSnapshot


class DashboardCache(Protocol):
    def get_snapshot(self) -> DashboardSnapshot | None: ...

    def replace_snapshot(self, snapshot: DashboardSnapshot) -> None: ...


class DisabledDashboardCache:
    """Cache-disabled mode; dashboard reads fall through to committed storage."""

    def get_snapshot(self) -> DashboardSnapshot | None:
        return None

    def replace_snapshot(self, snapshot: DashboardSnapshot) -> None:
        return None
