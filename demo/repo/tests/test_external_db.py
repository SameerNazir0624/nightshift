"""Scenario 3: Deterministic infrastructure failure simulation (no real network)."""

from __future__ import annotations

import os


class ServiceUnavailableError(RuntimeError):
    """Raised when a required external dependency/service is unavailable."""


def test_external_artifact_registry_reachable():
    """Simulates an unavailable build dependency/service in CI."""
    if os.environ.get("DEMO_INFRA_OK") != "1":
        raise ServiceUnavailableError(
            "HTTP 503: simulated dependency registry 'registry.internal:5000' "
            "is unreachable (connection refused). Check CI runner network/service health."
        )
