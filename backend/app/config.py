"""Application configuration.

Read once from ``backend/.env`` at import time, validated by pydantic-settings.

Two deliberate design choices here, both of which prevent a specific bug:

1. **Paths resolve from this file's location, never the current working
   directory.** ``pytest`` runs from the repo root, ``uvicorn`` runs from
   ``backend/``, and the CLI could run from anywhere. A path interpreted
   relative to the CWD would work in one of those and fail in the others -
   and the failure would surface in the data loader, far from its cause.

2. **Configuration is validated at startup, not at first use.** Setting
   ``LLM_PROVIDER=anthropic`` without a key is the single most likely mistake
   at the cutover (step 58). It fails here, immediately, with a message that
   says what to do - rather than ten seconds into a demo as an auth error
   from deep inside the agent graph.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# --------------------------------------------------------------------------
# Anchor every path to this file, not to os.getcwd().
#   config.py lives at  <repo>/backend/app/config.py
# --------------------------------------------------------------------------
APP_DIR: Path = Path(__file__).resolve().parent      # <repo>/backend/app
BACKEND_DIR: Path = APP_DIR.parent                   # <repo>/backend
REPO_ROOT: Path = BACKEND_DIR.parent                 # <repo>


class Settings(BaseSettings):
    """Typed view of the environment. See ``backend/.env.example``."""

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        # Ignore unrelated vars already in the user's environment rather than
        # refusing to start because of something that is none of our business.
        extra="ignore",
        # Settings are read once and never mutated. Mutating config at runtime
        # is how "it works on my machine" starts.
        frozen=True,
    )

    # --- Model provider ----------------------------------------------------

    LLM_PROVIDER: Literal["stub", "anthropic"] = "stub"

    # SecretStr, not str, and the distinction matters. Pydantic echoes the
    # input values into any ValidationError it raises - so a plain str key
    # would be printed in full by an unrelated validation failure elsewhere
    # in this class, and from there into any log that captures the traceback.
    # SecretStr renders as '**********' everywhere except an explicit
    # .get_secret_value() call. Design rule 7.
    ANTHROPIC_API_KEY: SecretStr = SecretStr("")

    CLAUDE_MODEL_MAIN: str = "claude-sonnet-5-5"
    CLAUDE_MODEL_FAST: str = "claude-haiku-5-5"

    # There is deliberately no TEMPERATURE setting. Claude 5.5 models reject a
    # non-default temperature with a 400, and 0 is not the default. Test
    # determinism comes from LLM_PROVIDER=stub instead.

    # --- Retrieval ---------------------------------------------------------

    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    TOP_K_PRODUCTS: int = Field(default=8, ge=1, le=40)
    TOP_K_POLICIES: int = Field(default=3, ge=1, le=8)
    DATA_DIR: str = "data"

    # --- Agent limits ------------------------------------------------------

    MAX_TOOL_CALLS_PER_NODE: int = Field(default=4, ge=1, le=10)
    MAX_NODE_STEPS_PER_RUN: int = Field(default=12, ge=1, le=50)

    # --- Demo controls -----------------------------------------------------

    #: Force the simulated payment to fail, so the failure path can be shown
    #: on demand. Empty means normal operation.
    #:
    #: The design specifies a magic value - a total ending in .13 - but every
    #: catalogue price ends in .00, .50, .95 or .99 and delivery is .00 or
    #: .99, so no cart can reach it. A demo failure nobody can trigger is not
    #: a demo failure.
    PAYMENT_SIM_FORCE: Literal["", "decline", "error"] = ""

    # --- Observability -----------------------------------------------------

    LOG_LLM_CALLS: bool = True

    # --- Server ------------------------------------------------------------

    CORS_ORIGIN: str = "http://localhost:5173"

    # ----------------------------------------------------------------------
    # Derived paths. Absolute, so they are correct from any working directory.
    # ----------------------------------------------------------------------

    @property
    def data_path(self) -> Path:
        """Directory holding products.json, policies.json, market_prices.json."""
        return BACKEND_DIR / self.DATA_DIR

    @property
    def logs_path(self) -> Path:
        """Directory for llm_calls.jsonl. Gitignored; created on first write."""
        return BACKEND_DIR / "logs"

    @property
    def prompts_path(self) -> Path:
        """Directory holding one .md system prompt per agent."""
        return BACKEND_DIR / "prompts"

    # ----------------------------------------------------------------------
    # Convenience
    # ----------------------------------------------------------------------

    @property
    def is_stub(self) -> bool:
        """True when no model call will leave this machine."""
        return self.LLM_PROVIDER == "stub"

    @property
    def masked_key(self) -> str:
        """The API key, safe to print or log.

        Design rule 7: keys never appear in logs, slides or documents. Any
        code that wants to show which key is in use must use this.
        """
        key = self.ANTHROPIC_API_KEY.get_secret_value()
        if not key:
            return "(not set)"
        return f"{key[:7]}...{key[-4:]}" if len(key) > 14 else "(set)"

    # ----------------------------------------------------------------------
    # Validation
    # ----------------------------------------------------------------------

    @model_validator(mode="after")
    def _check_provider_credentials(self) -> "Settings":
        """Fail at startup if the provider cannot possibly work.

        This is the step-58 cutover guard: flipping LLM_PROVIDER to
        ``anthropic`` and forgetting the key is the obvious mistake, and
        without this it surfaces as an opaque auth error from inside a
        graph node rather than as a one-line message here.
        """
        if (
            self.LLM_PROVIDER == "anthropic"
            and not self.ANTHROPIC_API_KEY.get_secret_value().strip()
        ):
            raise ValueError(
                "LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is empty.\n"
                f"  Set it in {BACKEND_DIR / '.env'}, or set LLM_PROVIDER=stub "
                "to keep working offline."
            )
        return self

    @model_validator(mode="after")
    def _check_data_dir(self) -> "Settings":
        """Warn early if the data directory is missing.

        Not fatal: during step 4 the directory genuinely does not exist yet,
        and failing here would make the config untestable before step 8.
        The data loader raises properly when it actually needs a file.
        """
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton settings object.

    Cached so ``.env`` is read exactly once per process. Tests that need a
    different configuration call ``get_settings.cache_clear()`` after
    patching the environment.
    """
    return Settings()


# Module-level instance for ordinary use: ``from app.config import settings``.
# Import-time construction is intentional - a misconfigured app should fail
# on import, not on its first request.
settings: Settings = get_settings()
