"""Typed, env-overridable platform configuration (spec section 20).

Loads from environment variables, an optional ``.env`` file and an optional
YAML override. Every value has a safe default; the paper-trading default is
enforced structurally (``live_trading_enabled`` defaults False and requires
both an env var *and* a broker adapter to matter).
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class TradingMode(str, Enum):
    HISTORICAL_REPLAY = "historical_replay"
    END_OF_DAY = "end_of_day"
    PAPER = "paper"
    LIVE = "live"


class ServiceConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=os.environ.get("STOIKOV_ENV_FILE", str(REPO_ROOT / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )


class InferenceSettings(ServiceConfig):
    model_config = SettingsConfigDict(env_prefix="INFERENCE_", extra="ignore")
    host: str = "127.0.0.1"
    port: int = 8010
    api_key: Optional[str] = Field(default=None, description="Bearer key for the inference service")
    model_name: str = str(REPO_ROOT / "models" / "Qwen2.5-7B-Instruct")
    artifacts_path: str = str(REPO_ROOT / "artifacts" / "calibrated_artifacts_7b_real.pt")
    device: str = "cuda"
    load_in_4bit: bool = True
    real_model: bool = True
    trust_remote_code: bool = False
    max_concurrency: int = 1
    queue_capacity: int = 16
    request_timeout_ms: int = 180_000
    oom_retry_limit: int = 2
    gpu_memory_budget_mb: int = 7000


class QwenSettings(ServiceConfig):
    model_config = SettingsConfigDict(env_prefix="QWEN_", extra="ignore")
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 8011
    model_name: str = str(REPO_ROOT / "models" / "Qwen2.5-7B-Instruct")
    artifacts_path: str = str(REPO_ROOT / "artifacts" / "calibrated_artifacts_7b_real.pt")
    device: str = "cuda"
    load_in_4bit: bool = True
    real_model: bool = True
    max_concurrency: int = 1
    queue_capacity: int = 8
    request_timeout_ms: int = 180_000


class ModelLifecycleSettings(ServiceConfig):
    """Controls whether Inkling and Qwen may be resident simultaneously."""

    model_config = SettingsConfigDict(env_prefix="MODEL_", extra="ignore")
    simultaneous_residency: bool = False
    swap_timeout_ms: int = 120_000
    idle_unload_s: int = 600
    hysteresis_s: float = 30.0


class PaperSettings(ServiceConfig):
    model_config = SettingsConfigDict(env_prefix="PAPER_", extra="ignore")
    initial_capital: float = 100_000.0
    currency: str = "INR"
    mode: TradingMode = TradingMode.PAPER
    slippage_bps: float = 5.0
    fill_probability: float = 1.0
    max_participation_rate: float = 0.10
    brokerage_flat_minor: int = 0
    brokerage_bps: float = 3.0
    brokerage_max_per_order_minor: int = 2000
    tick_size_minor: int = 1
    require_depth_for_intraday: bool = True
    allow_short: bool = False


class RiskSettings(ServiceConfig):
    model_config = SettingsConfigDict(env_prefix="RISK_", extra="ignore")
    max_position_pct: float = 0.10
    max_gross_exposure_pct: float = 0.90
    max_net_exposure_pct: float = 0.80
    max_sector_pct: float = 0.35
    max_order_notional_inr: float = 50_000.0
    max_daily_loss_pct: float = 0.03
    max_drawdown_pct: float = 0.10
    max_turnover_inr: float = 500_000.0
    max_orders_per_minute: int = 20
    stale_data_seconds: int = 120
    kill_switch: bool = False


class DataSettings(ServiceConfig):
    model_config = SettingsConfigDict(env_prefix="DATA_", extra="ignore")
    storage_root: str = str(REPO_ROOT / "data" / "trading")
    import_dir: str = str(REPO_ROOT / "data" / "trading" / "imports")
    nse_enabled: bool = True
    bse_enabled: bool = True
    us_fallback_for_simulation: bool = True
    us_symbols: List[str] = Field(
        default_factory=lambda: [
            # Large-cap core across Tech, Semis, Comm, Consumer, Financials, Healthcare, Energy
            "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AMD", "JPM", "UNH", "XOM",
            # Mid-cap growth & value across Cloud, Clean Energy, Biotech, Consumer, Auto
            "CRWD", "DDOG", "ENPH", "DECK", "DUOL", "FSLR", "MRNA", "RIVN",
            # Small-cap / emerging across Fintech, Digital Health, Aerospace, Quantum, Beverage
            "SOFI", "HIMS", "UPST", "IONQ", "AFRM", "CELH", "SMCI", "RKLB",
            # Broad benchmarks
            "SPY", "QQQ",
        ]
    )
    news_enabled: bool = True
    request_timeout_s: int = 30
    user_agent: str = (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    )
    max_retries: int = 3
    retry_backoff_s: float = 2.0
    min_request_interval_s: float = 0.7

    @field_validator("storage_root", "import_dir")
    @classmethod
    def _expand(cls, v: str) -> str:
        return str(Path(v).expanduser())


class ServerSettings(ServiceConfig):
    model_config = SettingsConfigDict(env_prefix="TRADING_", extra="ignore")
    host: str = "127.0.0.1"
    port: int = 8020
    api_key: Optional[str] = None
    cors_origins: List[str] = Field(default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"])


class ResourceSettings(ServiceConfig):
    model_config = SettingsConfigDict(env_prefix="RESOURCE_", extra="ignore")
    ram_pressure_pct: float = 85.0
    ram_critical_pct: float = 93.0
    gpu_pressure_pct: float = 90.0
    monitor_interval_s: float = 5.0
    disk_pressure_pct: float = 92.0


class Settings(BaseSettings):
    """Root configuration aggregating all service blocks."""

    model_config = SettingsConfigDict(
        env_file=os.environ.get("STOIKOV_ENV_FILE", str(REPO_ROOT / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
    log_json: bool = Field(default=True, validation_alias="LOG_JSON")
    log_dir: str = Field(default=str(REPO_ROOT / "logs"), validation_alias="LOG_DIR")
    timezone: str = "Asia/Kolkata"

    inference: InferenceSettings = Field(default_factory=InferenceSettings)
    qwen: QwenSettings = Field(default_factory=QwenSettings)
    lifecycle: ModelLifecycleSettings = Field(default_factory=ModelLifecycleSettings)
    paper: PaperSettings = Field(default_factory=PaperSettings)
    risk: RiskSettings = Field(default_factory=RiskSettings)
    data: DataSettings = Field(default_factory=DataSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    resources: ResourceSettings = Field(default_factory=ResourceSettings)

    @property
    def live_trading_enabled(self) -> bool:
        """Live execution needs mode=LIVE *and* an explicit env acknowledgement."""
        ack = os.environ.get("STOIKOV_ENABLE_LIVE_TRADING", "").strip().lower()
        return self.paper.mode is TradingMode.LIVE and ack in {"1", "true", "yes"}


def load_settings() -> Settings:
    return Settings()
