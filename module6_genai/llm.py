"""Text-generation backends for the GenAI agents.

Every agent decides WHAT to say with code (the planner, RL policy, student
model and simulator make the decisions). A backend only decides HOW to say it.
Each call therefore comes with a ready-made, grounded `fallback` sentence:

- ``TemplateBackend`` (the default) returns the fallback unchanged. It needs no
  network or API key, is deterministic and is what the tests use.
- ``ClaudeBackend`` asks Claude to rephrase the fallback in the agent's voice.
  If the SDK is missing, the call fails, the model refuses, or the reply does
  not pass the caller's grounding check, the fallback is used instead.

    backend = make_backend("claude")   # needs `pip install anthropic` and credentials
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

DEFAULT_MODEL = "claude-opus-5-5"


class LLMBackend(Protocol):
    name: str

    def generate(
        self,
        role: str,
        system: str,
        prompt: str,
        fallback: str,
        validate: Callable[[str], bool] | None = None,
    ) -> str: ...


@dataclass
class BackendStats:
    calls: int = 0
    generated: int = 0
    rejected: int = 0
    errors: int = 0
    last_error: str = ""


class TemplateBackend:
    """Offline backend: the grounded template text is the utterance."""

    name = "template"

    def __init__(self) -> None:
        self.stats = BackendStats()

    def generate(self, role, system, prompt, fallback, validate=None) -> str:
        self.stats.calls += 1
        return fallback


@dataclass
class ClaudeBackend:
    """Rephrases template utterances with Claude, keeping the template as a safety net.

    ``max_calls`` caps the number of API requests in one lesson; after that the
    template text is used, so a long simulation cannot run up an unbounded bill.
    """

    model: str = DEFAULT_MODEL
    max_calls: int = 200
    effort: str = "low"
    name: str = "claude"
    stats: BackendStats = field(default_factory=BackendStats)
    client: object | None = None  # an anthropic.Anthropic(); created from the environment if None
    _cache: dict[tuple[str, str], str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError(
                "The Claude backend needs the anthropic package: python -m pip install anthropic"
            ) from exc
        self._anthropic = anthropic
        # Credentials: ANTHROPIC_API_KEY, or a profile from `ant auth login`.
        self._client = self.client if self.client is not None else anthropic.Anthropic()

    def _call(self, system: str, prompt: str) -> str | None:
        anthropic = self._anthropic
        try:
            response = self._client.beta.messages.create(
                model=self.model,
                max_tokens=1024,  # utterances are one to four sentences
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": self.effort},
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.AuthenticationError:
            self.stats.last_error = "authentication failed (run `ant auth login` or set ANTHROPIC_API_KEY)"
            self.max_calls = 0  # do not keep retrying with bad credentials
            return None
        except anthropic.RateLimitError:
            self.stats.last_error = "rate limited"
            return None
        except anthropic.APIStatusError as exc:
            self.stats.last_error = f"API error {exc.status_code}: {exc.message}"
            return None
        except anthropic.APIConnectionError:
            self.stats.last_error = "network error"
            return None
        except TypeError as exc:  # an older SDK that does not know a parameter
            self.stats.last_error = f"SDK too old: {exc}"
            self.max_calls = 0
            return None
        if response.stop_reason == "refusal":
            self.stats.last_error = "refusal"
            return None
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        return text or None

    def generate(self, role, system, prompt, fallback, validate=None) -> str:
        self.stats.calls += 1
        key = (system, prompt)
        if key in self._cache:
            return self._cache[key]
        if self.stats.generated + self.stats.errors + self.stats.rejected >= self.max_calls:
            return fallback
        text = self._call(system, prompt)
        if text is None:
            self.stats.errors += 1
            return fallback
        if validate is not None and not validate(text):
            self.stats.rejected += 1
            return fallback
        self.stats.generated += 1
        self._cache[key] = text
        return text


def make_backend(name: str = "template", **kwargs) -> LLMBackend:
    """``template`` (offline, default) or ``claude``. ``auto`` uses Claude when the SDK and a key are present."""
    if name == "template":
        return TemplateBackend()
    if name == "claude":
        return ClaudeBackend(**kwargs)
    if name == "auto":
        if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            try:
                return ClaudeBackend(**kwargs)
            except RuntimeError:
                pass
        return TemplateBackend()
    raise ValueError(f"Unknown LLM backend {name!r}; choose template, claude or auto")
