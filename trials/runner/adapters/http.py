"""Send a request, and try again when a service is only busy."""

import time
from collections.abc import Callable
from typing import Any

import httpx

from trials.runner.adapters.base import ProviderError

TRIES = 4
_BUSY = frozenset({408, 429, 500, 502, 503, 504, 529})


def post(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    version: str,
    wait: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """The answer as data. Waits 1, 2 and 4 seconds between tries."""
    problem = ""
    for attempt in range(TRIES):
        if attempt:
            wait(2.0 ** (attempt - 1))
        try:
            response = client.post(url, headers=headers, json=body)
        except httpx.TransportError as error:
            problem = type(error).__name__
            continue
        if response.status_code in _BUSY:
            problem = str(response.status_code)
            continue
        if response.is_error:
            raise ProviderError(f"{version}: {response.status_code} {response.text[:300]}")
        found: dict[str, Any] = response.json()
        return found
    raise ProviderError(f"{version}: still failing after {TRIES} tries ({problem})")
