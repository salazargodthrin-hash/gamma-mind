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

    # TODO: Set TRADIER_API_KEY in .env (https://tradier.com)
    # Alternative options data source with free sandbox.
    tradier_api_key: str = Field(default="", description="Tradier API key")
    tradier_sandbox: bool = Field(default=True, description="Use Tradier sandbox")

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
    anthropic_api_key: str = Field(
        default="",
        description="Anthropic API key — required for agent mode",
    )
    agent_orchestrator_model: str = Field(
        default="claude-opus-4-6",
        description="Model used by the orchestrator synthesis step",
    )
    agent_specialist_model: str = Field(
        default="claude-sonnet-4-6",
        description="Model used by each specialist analyst agent",
    )

    # Logging
    log_level: str = Field(default="INFO", description="Log level")


settings = Settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
