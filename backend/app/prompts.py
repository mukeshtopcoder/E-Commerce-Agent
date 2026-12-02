"""Loads system prompts from ``backend/prompts/*.md``.

Prompts live in files, not in Python string literals, for one practical
reason: at the cutover to a real model, fixes go in prompts rather than in
nodes. A prompt in a file has a diff, a blame history and can be edited
without a code review of the graph.

The loader is deliberately dull. It reads, caches and checks the file is not
obviously wrong. Context - the previous intent, what is in the cart, the
retrieved sources - is assembled by the calling node and passed as a separate
message, so the cached system prompt stays byte-identical across turns. That
matters beyond tidiness: a system prompt that changes every turn cannot be
prompt-cached, and caching the stable prefix is what keeps repeated turns
cheap once a real model is in play.
"""

from __future__ import annotations

from functools import lru_cache

from app.config import settings


class PromptError(RuntimeError):
    """A prompt file is missing or does not look like a prompt."""


@lru_cache(maxsize=32)
def load_prompt(name: str) -> str:
    """Return the system prompt named ``name`` (without the .md extension).

    Cached: prompt files do not change while the process is running, and
    re-reading one per model call is pointless I/O.
    """
    path = settings.prompts_path / f"{name}.md"
    if not path.exists():
        available = sorted(p.stem for p in settings.prompts_path.glob("*.md"))
        raise PromptError(
            f"No prompt file {path.name!r} in {settings.prompts_path}.\n"
            f"  Available: {available or '(none)'}"
        )

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise PromptError(f"{path.name} is empty")
    if "<role>" not in text:
        # Every prompt in this project is XML-tagged. A file without <role>
        # is almost certainly a stray note rather than a prompt, and sending
        # it to a model is a confusing way to find that out.
        raise PromptError(
            f"{path.name} has no <role> section - prompts in this project use "
            "XML-tagged sections (<role>, <rules>, <output_format>)."
        )
    return text


def available_prompts() -> list[str]:
    """Names of every prompt on disk. Used by /api/health and by tests."""
    if not settings.prompts_path.exists():
        return []
    return sorted(p.stem for p in settings.prompts_path.glob("*.md"))


def reset_cache() -> None:
    """Drop cached prompts, so edits take effect without a restart."""
    load_prompt.cache_clear()
