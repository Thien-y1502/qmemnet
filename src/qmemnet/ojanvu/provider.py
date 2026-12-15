"""OjanvuProvider: Qiskit-style entrypoint for Ojanvu Planck 2 discovery, quota, and backends."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.resources import ShotBudgetGuard
from .backend import (
    DEFAULT_OJANVU_BASE_URL,
    OjanvuBackend,
    OjanvuHTTPTransport,
    RecordedReplayBackend,
)


class OjanvuProvider:
    """Qiskit-idiomatic provider for Ojanvu Quantum Cloud (``Planck 2``) and offline replay.

    Example
    -------
    >>> from qmemnet.ojanvu import OjanvuProvider
    >>> provider = OjanvuProvider()  # reads OJANVU_API_KEY automatically if set
    >>> replay = provider.get_backend("planck2_replay")
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = DEFAULT_OJANVU_BASE_URL,
        max_session_shots: int = 4500,
        timeout_s: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.budget_guard = ShotBudgetGuard(max_shots=int(max_session_shots))
        self.transport = OjanvuHTTPTransport(
            base_url=self.base_url,
            api_key=api_key,
            timeout_s=timeout_s,
        )

    def __repr__(self) -> str:
        auth = "authenticated" if self.transport.has_api_key else "offline_replay_only"
        return (
            f"OjanvuProvider(base_url={self.base_url!r}, mode={auth!r}, "
            f"remaining_guard_shots={self.budget_guard.remaining_shots})"
        )

    def close(self) -> None:
        self.transport.close()

    def __enter__(self) -> OjanvuProvider:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def backends(self) -> list[str]:
        """List available backend identifiers."""
        return ["planck2", "planck2_replay"]

    def health(self) -> dict[str, Any]:
        """Query ``GET /v1/health`` (0 shots billed, no authentication required)."""
        return self.transport.request_json("GET", "/v1/health", require_auth=False)

    def quota(self) -> dict[str, Any]:
        """Query ``GET /v1/auth/me`` (0 shots billed) for remaining live shot quota."""
        resp = self.transport.request_json("GET", "/v1/auth/me", require_auth=True)
        user = resp.get("user") if isinstance(resp.get("user"), dict) else resp
        return {
            "effective_quota": user.get("effective_quota"),
            "used_shots": user.get("used_shots"),
            "remaining_shots": user.get("remaining_shots"),
            "session_guard_consumed": self.budget_guard.consumed_shots,
            "session_guard_remaining": self.budget_guard.remaining_shots,
        }

    def devices(self) -> list[dict[str, Any]]:
        """Query ``GET /v1/devices`` (0 shots billed)."""
        resp = self.transport.request_json("GET", "/v1/devices", require_auth=True)
        devs = resp.get("devices")
        return list(devs) if isinstance(devs, list) else [resp]

    def queue_status(self) -> dict[str, Any]:
        """Query ``GET /v1/queue/status`` (0 shots billed)."""
        return self.transport.request_json("GET", "/v1/queue/status", require_auth=True)

    def get_backend(
        self,
        name: str = "planck2",
        *,
        device_id: str | None = None,
        raw_provider_bit_order: str = "little",
        enable_cache: bool = False,
        fixture_path: str | Path | None = None,
        seed: int = 2026,
    ) -> OjanvuBackend | RecordedReplayBackend:
        """Retrieve the live ``planck2`` backend or offline ``planck2_replay`` backend."""
        norm = name.strip().lower().replace("-", "")
        if norm in ("planck2", "ojanvu.planck2", "live"):
            return OjanvuBackend(
                base_url=self.base_url,
                device_id=device_id,
                budget_guard=self.budget_guard,
                raw_provider_bit_order=raw_provider_bit_order,
                enable_cache=enable_cache,
                transport=self.transport,
            )
        if norm in ("planck2_replay", "planck2replay", "ojanvu.planck2.replay", "replay"):
            kwargs: dict[str, Any] = {"seed": seed}
            if fixture_path is not None:
                kwargs["fixture_path"] = fixture_path
            return RecordedReplayBackend(**kwargs)
        raise ValueError(f"Unknown Ojanvu backend {name!r}; choose from {self.backends()}")

    def get_qiskit_backend(
        self,
        name: str = "planck2",
        *,
        num_qubits: int = 336,
        **kwargs: Any,
    ) -> Any:
        """Return a native ``qiskit.providers.BackendV2`` wrapping ``planck2`` or ``planck2_replay``."""
        from .qiskit_bridge import OjanvuQiskitBackendV2

        core_backend = self.get_backend(name, **kwargs)
        return OjanvuQiskitBackendV2(core_backend, num_qubits=num_qubits)
