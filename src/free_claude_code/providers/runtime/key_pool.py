"""Per-key cooldown and active rotation state for NVIDIA NIM API keys."""

import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from hashlib import sha256

from loguru import logger

from free_claude_code.config.api_keys import ApiKeyList
from free_claude_code.core.failures import FailureKind
from free_claude_code.core.trace import trace_event

RATE_LIMIT_COOLDOWN_SECONDS = 60.0
AUTH_PERMISSION_COOLDOWN_SECONDS = 300.0
TRANSIENT_COOLDOWN_SECONDS = 15.0


def _key_digest(api_key: str) -> bytes:
    return sha256(api_key.encode("utf-8")).digest()


def _retry_after_from_error(error: Exception, *, now_monotonic: float) -> float | None:
    from free_claude_code.providers.recovery_errors import ProviderRecoveryExhausted
    from free_claude_code.providers.recovery_policy import retry_after_seconds

    if (
        isinstance(error, ProviderRecoveryExhausted)
        and error.retry_not_before is not None
    ):
        return max(0.0, error.retry_not_before - now_monotonic)
    response: object = getattr(error, "response", None)
    headers: object = getattr(response, "headers", None)
    if not isinstance(headers, Mapping):
        return None
    return retry_after_seconds(headers.get("retry-after"), now=datetime.now(UTC))


def _cooldown_for_failure(
    error: Exception,
    *,
    now_monotonic: float,
) -> tuple[FailureKind, float] | None:
    from free_claude_code.providers.failure_classification import classify

    verdict = classify(error)
    if verdict.kind in {
        FailureKind.INVALID_REQUEST,
        FailureKind.CONTEXT_WINDOW_EXCEEDED,
    }:
        return None
    retry_after = _retry_after_from_error(error, now_monotonic=now_monotonic)
    if verdict.kind is FailureKind.RATE_LIMIT:
        return verdict.kind, max(retry_after or 0.0, RATE_LIMIT_COOLDOWN_SECONDS)
    if verdict.kind in {FailureKind.AUTHENTICATION, FailureKind.PERMISSION}:
        return verdict.kind, max(retry_after or 0.0, AUTH_PERMISSION_COOLDOWN_SECONDS)
    return verdict.kind, max(retry_after or 0.0, TRANSIENT_COOLDOWN_SECONDS)


class NvidiaNimKeyPool:
    """Coordinate automatic NVIDIA NIM API key failover and sticky rotation."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._cooldown_until: dict[bytes, float] = {}
        self._active_key_hash: bytes | None = None

    def _prune_expired(self, now: float) -> None:
        expired = [
            digest
            for digest, deadline in self._cooldown_until.items()
            if deadline <= now
        ]
        for digest in expired:
            del self._cooldown_until[digest]

    def ordered_key_numbers(self, keys: ApiKeyList) -> tuple[int, ...]:
        """Return 1-based NVIDIA NIM key numbers with healthy keys first."""
        if not keys:
            return ()
        if len(keys) == 1:
            return (1,)

        now = self._clock()
        self._prune_expired(now)
        digests = [_key_digest(key.get_secret_value()) for key in keys]
        start = (
            digests.index(self._active_key_hash)
            if self._active_key_hash in digests
            else 0
        )
        rotated_indices = [(start + offset) % len(keys) for offset in range(len(keys))]
        ready = [
            index + 1
            for index in rotated_indices
            if digests[index] not in self._cooldown_until
        ]
        cooled = sorted(
            (
                index + 1
                for index in rotated_indices
                if digests[index] in self._cooldown_until
            ),
            key=lambda number: self._cooldown_until[digests[number - 1]],
        )
        return tuple(ready + cooled)

    def is_key_cooled_down(self, keys: ApiKeyList, api_key_number: int) -> bool:
        """Return whether a 1-based key is currently cooling down after a limit."""
        if not 1 <= api_key_number <= len(keys):
            return False
        now = self._clock()
        self._prune_expired(now)
        digest = _key_digest(keys[api_key_number - 1].get_secret_value())
        return digest in self._cooldown_until

    def record_success(self, keys: ApiKeyList, api_key_number: int) -> None:
        """Keep future requests pinned to a key that succeeded."""
        if not 1 <= api_key_number <= len(keys):
            return
        digest = _key_digest(keys[api_key_number - 1].get_secret_value())
        self._cooldown_until.pop(digest, None)
        self._active_key_hash = digest

    def record_failure(
        self,
        keys: ApiKeyList,
        api_key_number: int,
        error: Exception,
    ) -> bool:
        """Cool down a limited NVIDIA key and advance to the next healthy key."""
        if not 1 <= api_key_number <= len(keys):
            return False
        now = self._clock()
        self._prune_expired(now)
        cooldown = _cooldown_for_failure(error, now_monotonic=now)
        if cooldown is None:
            return False
        kind, cooldown_s = cooldown
        digests = [_key_digest(key.get_secret_value()) for key in keys]
        failed_digest = digests[api_key_number - 1]
        self._cooldown_until[failed_digest] = now + cooldown_s

        next_number: int | None = None
        for offset in range(1, len(keys)):
            candidate_index = (api_key_number - 1 + offset) % len(keys)
            candidate_digest = digests[candidate_index]
            if candidate_digest not in self._cooldown_until:
                self._active_key_hash = candidate_digest
                next_number = candidate_index + 1
                break

        if next_number is not None:
            logger.warning(
                "NVIDIA NIM Key {} reached {} ({:.0f}s cooldown); switching active key to Key {}",
                api_key_number,
                kind.value,
                cooldown_s,
                next_number,
            )
            trace_event(
                stage="provider",
                event="nvidia_nim.key_pool.switched",
                source="provider",
                from_key=api_key_number,
                to_key=next_number,
                reason=kind.value,
                cooldown_s=round(cooldown_s, 1),
            )
        else:
            logger.warning(
                "NVIDIA NIM Key {} reached {} ({:.0f}s cooldown); all {} configured keys are in cooldown",
                api_key_number,
                kind.value,
                cooldown_s,
                len(keys),
            )
        return True
