"""The systems on trial, and how to reach them."""

import os
from collections.abc import Sequence
from pathlib import Path

import httpx
import yaml

from trials.models import System
from trials.runner.adapters.anthropic import AnthropicAdapter
from trials.runner.adapters.base import Adapter
from trials.runner.adapters.gemini import GeminiAdapter
from trials.runner.adapters.openai import OpenAIAdapter
from trials.runner.adapters.openai_compatible import OpenAICompatibleAdapter

SYSTEMS = Path(__file__).parents[1] / "systems.yaml"
PROVIDERS = 3
_SECONDS = 600.0  # for one reply


def read_systems(path: Path = SYSTEMS) -> tuple[System, ...]:
    return tuple(System.model_validate(one) for one in yaml.safe_load(path.read_text())["systems"])


def missing_systems(systems: Sequence[System]) -> list[str]:
    """What a published trial still lacks."""
    todo = []
    providers = {one.provider for one in systems if not one.open_weights}
    if len(providers) < PROVIDERS:
        todo.append(f"systems from {PROVIDERS - len(providers)} more providers")
    if not any(one.open_weights for one in systems):
        todo.append("a system with open weights")
    return todo


def connect(system: System, client: httpx.Client | None = None) -> Adapter:
    """An adapter that is ready to use. Keys come from the environment."""
    if system.adapter == "anthropic":
        return AnthropicAdapter(system.version, effort=system.effort)
    name = system.key_variable
    key = os.environ.get(name, "") if name else ""
    if name and not key:
        raise ValueError(f"set {name} to use {system.id}")
    client = client or httpx.Client(timeout=_SECONDS)
    if system.adapter == "gemini":
        return GeminiAdapter(system.version, key, client, system.effort)
    if system.adapter == "openai":
        return OpenAIAdapter(system.version, key, client, system.effort)
    if not system.base_url:
        raise ValueError(f"{system.id} needs a base_url")
    return OpenAICompatibleAdapter(system.version, system.base_url, key, client)
