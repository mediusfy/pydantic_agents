"""Feature flags and A/B variants through OpenFeature, served by the self-hosted flagd over OFREP.

``configure_feature_flags()`` registers the OFREP provider once per process when ``FLAGD_OFREP_URL`` is set; without
it the OpenFeature no-op provider answers every flag with its code default. ``evaluate_experiments()`` resolves the
flags listed in ``EXPERIMENT_FLAGS`` for one run, so every agent call of a run lands in the same variant.
"""

from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar
from dataclasses import dataclass

from openfeature import api
from openfeature.evaluation_context import EvaluationContext

from pydantic_agents.core.settings import settings

logger = logging.getLogger(__name__)

PRODUCT = "pydantic-agents"

# The variants the current run was served, keyed by flag; agents read them with current_variant().
experiment_variants_var: ContextVar[dict[str, str] | None] = ContextVar("experiment_variants", default=None)

_configured_url: str | None = None


@dataclass(frozen=True)
class FlagResult:
    """One evaluated string flag (experiments are string arms); variant is empty when flagd did not answer."""

    key: str
    value: str
    variant: str


def experiment_flag_keys() -> list[str]:
    """The flag keys from ``EXPERIMENT_FLAGS`` (comma-separated), without blanks or duplicates, in order."""
    seen: dict[str, None] = {}
    for raw in settings.experiment_flags.split(","):
        key = raw.strip()
        if key:
            seen.setdefault(key, None)
    return list(seen)


def configure_feature_flags() -> bool:
    """Register the OFREP provider for ``FLAGD_OFREP_URL``; returns whether flags come from flagd.

    Safe to call more than once: the provider is replaced only when the URL changed. A provider that cannot be built
    leaves the no-op provider in place, so a bad flag setup never stops the server.
    """
    global _configured_url
    url = settings.flagd_ofrep_url.strip().rstrip("/")
    if not url:
        return False
    if url == _configured_url:
        return True
    try:
        from openfeature.contrib.provider.ofrep import OFREPProvider

        api.set_provider(OFREPProvider(base_url=url, timeout=settings.flagd_timeout_seconds))
    except Exception as exc:  # noqa: BLE001 - flags are optional; defaults keep working
        logger.warning("Feature flags: OFREP provider for %s not registered, using defaults: %s", url, exc)
        return False
    _configured_url = url
    logger.info("Feature flags: OpenFeature OFREP provider registered for %s", url)
    return True


def evaluate_string_flag(key: str, default: str, targeting_key: str) -> FlagResult:
    """Evaluate one string flag for ``targeting_key``; any error yields ``default`` with an empty variant."""
    client = api.get_client(PRODUCT)
    ctx = EvaluationContext(targeting_key=targeting_key, attributes={"product": PRODUCT})
    try:
        details = client.get_string_details(key, default, ctx)
    except Exception as exc:  # noqa: BLE001 - the SDK normally returns errors in details; this is a backstop
        logger.debug("Feature flag %s failed: %s", key, exc)
        return FlagResult(key=key, value=default, variant="")
    if details.error_code is not None:
        logger.debug("Feature flag %s: %s (%s), serving default", key, details.error_code, details.error_message)
        return FlagResult(key=key, value=default, variant="")
    # Same rule as notebook-gateway: only flags tagged for this product are used, so a typo in EXPERIMENT_FLAGS
    # cannot put another product's experiment on these runs.
    if (details.flag_metadata or {}).get("product") != PRODUCT:
        logger.debug("Feature flag %s is not tagged metadata.product=%s, serving default", key, PRODUCT)
        return FlagResult(key=key, value=default, variant="")
    return FlagResult(key=key, value=str(details.value), variant=details.variant or "")


async def evaluate_experiments(targeting_key: str) -> dict[str, str]:
    """The served variant of each ``EXPERIMENT_FLAGS`` key for one run; flags flagd did not answer are left out.

    The OFREP provider is synchronous (``requests``), so evaluation runs in a worker thread off the event loop.
    """
    keys = experiment_flag_keys()
    # configure_feature_flags() also runs at app start; calling it here covers runs outside create_http_app (stdio).
    if not keys or not targeting_key or not configure_feature_flags():
        return {}

    def _all() -> dict[str, str]:
        out: dict[str, str] = {}
        for key in keys:
            result = evaluate_string_flag(key, "", targeting_key)
            if result.variant:
                out[key] = result.variant
        return out

    return await asyncio.to_thread(_all)


def current_variant(key: str, default: str = "") -> str:
    """The variant this run was served for ``key``, or ``default`` outside an experiment."""
    return (experiment_variants_var.get() or {}).get(key, default)


def variant_span_attributes(variants: dict[str, str]) -> dict[str, str]:
    """Span attributes for the served variants (``variant.<flag>``), the trace side of the A/B convention."""
    return {f"variant.{key}": value for key, value in variants.items()}


def release_info() -> dict[str, str]:
    """The ``GET /version`` body of the deploy-versioning convention."""
    sha = settings.release_sha.strip()
    version = settings.release_version.strip() or (sha[:7] if len(sha) >= 7 else "") or "dev"
    return {
        "service": PRODUCT,
        "version": version,
        "sha": sha,
        "variant": settings.release_variant.strip(),
        "flags": "flagd" if settings.flagd_ofrep_url.strip() else "defaults",
    }
