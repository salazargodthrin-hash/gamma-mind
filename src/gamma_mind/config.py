"""Application configuration via pydantic-settings.

All values are read from environment variables or a `.env` file.
See `.env.example` for the full list of supported variables.
"""

from __future__ import annotations

import logging

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Primary symbol
    symbol: str = Field(default="NVDA", description="Primary ticker symbol")

    # TODO: Set POLYGON_API_KEY in .env (https://polygon.io)
    # Free Starter plan includes options snapshot data.
    polygon_api_key: str = Field(default="", description="Polygon.io API key")

    # TODO: Set DATABENTO_API_KEY in .env (https://databento.com)
    # Options chain + open interest via OPRA.PILLAR dataset.
    # New accounts receive $125 in free historical-data credits.
    databento_api_key: str = Field(default="", description="Databento API key")

    # TODO: Set FRED_API_KEY in .env (https://fred.stlouisfed.org/docs/api/api_key.html)
    # Used for live risk-free rate in Black-Scholes pricing.
    fred_api_key: str = Field(default="", description="FRED API key")

    # Fallback risk-free rate (annualised decimal) when FRED/^IRX unavailable
    risk_free_rate_default: float = Field(
        default=0.05,
        description="Default annualised risk-free rate",
    )

    # Backtest configuration
    backtest_months: int = Field(default=12, description="Months of history for backtest")

    # Output
    report_dir: str = Field(default="reports", description="Directory for generated reports")

    # Agent / LLM configuration
    # -------------------------------------------------------------------------
    # Vendor-specific keys — set whichever one matches your provider.
    # The factory in llm_provider.py reads all of them and picks the right one
    # based on the priority chain documented there.
    # -------------------------------------------------------------------------

    # Anthropic (Claude) — https://console.anthropic.com
    anthropic_api_key: str = Field(
        default="",
        description="Anthropic API key — auto-selects Anthropic provider when set.",
    )

    # OpenAI — https://platform.openai.com/api-keys
    # Also works as the override key for any OpenAI-compatible endpoint when
    # combined with OPENAI_BASE_URL (mirrors the standard OpenAI env var name).
    openai_api_key: str = Field(
        default="",
        description=(
            "OpenAI API key — auto-selects OpenAI provider when set. "
            "Also used as the auth key for OpenAI-compatible endpoints when "
            "OPENAI_BASE_URL points to a custom server."
        ),
    )
    openai_base_url: str = Field(
        default="",
        description=(
            "Override base URL for the OpenAI provider, e.g. for Azure OpenAI "
            "('https://<resource>.openai.azure.com/openai/deployments/<name>') "
            "or a self-hosted vLLM / LiteLLM proxy. "
            "Defaults to 'https://api.openai.com/v1' when not set."
        ),
    )

    # Model names — apply regardless of which provider key is active
    agent_orchestrator_model: str = Field(
        default="claude-opus-4-6",
        description="Model used by the orchestrator synthesis step.",
    )
    agent_specialist_model: str = Field(
        default="claude-sonnet-4-6",
        description="Model used by each specialist analyst agent.",
    )

    # -------------------------------------------------------------------------
    # Generic / override LLM settings — highest priority; override everything.
    # Use these to point at any third-party or self-hosted endpoint without
    # changing the vendor-specific keys above.
    # -------------------------------------------------------------------------
    llm_provider: str = Field(
        default="",
        description=(
            "Explicit provider type: 'anthropic' | 'openai' | 'openai_compatible'. "
            "Auto-detected from the vendor keys above when not set."
        ),
    )
    llm_base_url: str = Field(
        default="",
        description=(
            "Override endpoint URL for any provider. "
            "E.g. 'http://localhost:11434/v1' (Ollama), "
            "'https://api.groq.com/openai/v1' (Groq). "
            "Setting this without LLM_PROVIDER implies openai_compatible."
        ),
    )
    llm_api_key: str = Field(
        default="",
        description=(
            "Override API key — takes precedence over all vendor-specific keys. "
            "Use a dummy string like 'ollama' for local servers that require no auth."
        ),
    )
    llm_timeout: int = Field(
        default=120,
        description="LLM request timeout in seconds (default 120).",
    )
    llm_max_retries: int = Field(
        default=3,
        description="Number of retry attempts on transient LLM errors (default 3).",
    )

    # Logging
    log_level: str = Field(default="INFO", description="Log level")


settings = Settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
