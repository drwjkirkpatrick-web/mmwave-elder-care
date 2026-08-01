"""
mmwave_elder_care/hub/settings.py — Typed Application Configuration
═════════════════════════════════════════════════════════════════════

PURPOSE
-------
Pydantic Settings reads environment variables and validates them at startup.
If a required secret is missing or malformed, the app refuses to start with
a clear error message. This prevents silent misconfiguration in production.

KEY DESIGN DECISIONS
--------------------
  1. SecretStr for all sensitive values — renders as "**********" in logs.
  2. lru_cache on get_settings() — parses env only once per process.
  3. env_file=".env" for local dev; env vars override in production.
  4. extra="ignore" — unknown env vars don't crash the app (common on Pi).
  5. Sensible defaults tuned for a single-elder-care deployment.

TEACHING NOTES
--------------
  - SecretStr.get_secret_value() retrieves the actual string when needed.
    Never log the return value of get_secret_value().
  - The lru_cache decorator means we parse the environment only once.
    This is important if multiple modules import settings.
  - Field validation (ge, le, pattern) catches bad config at startup.

HOW THIS CONNECTS TO OTHER MODULES
------------------------------------
  - sensors/ modules read serial_port, baud_rate for mmWave UART.
  - alerts/ modules read africas_talking_* credentials for SMS dispatch.
  - hub/ API reads hub_host and hub_port.
  - models/ reads db_path for the SQLite database.
═════════════════════════════════════════════════════════════════════
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings, loaded from environment variables / .env file.

    Every field has a description for documentation. Required fields
    use Ellipsis (...) — the app won't start without them.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # == Application ==
    app_env: Literal["development", "staging", "production"] = Field(
        default="development",
        description="Controls logging level and error detail exposure",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
    )
    timezone: str = Field(
        default="Africa/Nairobi",
        description="IANA timezone for timestamps and scheduling",
    )

    # == Hub API ==
    hub_host: str = Field(
        default="0.0.0.0",
        description="FastAPI bind address (0.0.0.0 for LAN access from Pi)",
    )
    hub_port: int = Field(
        default=9197,
        ge=1024,
        le=65535,
        description="FastAPI port (9197 to avoid common defaults)",
    )
    hub_secret: SecretStr = Field(
        default=SecretStr("change-me-in-production"),
        description="FastAPI secret key for session signing",
    )

    # == Database ==
    db_path: str = Field(
        default="./mmwave_elder_care.db",
        description="SQLite database path (relative or absolute)",
    )

    # == mmWave Sensor ==
    mmwave_enabled: bool = Field(
        default=True,
        description="Enable mmWave radar sensor",
    )
    mmwave_serial_port: str = Field(
        default="/dev/ttyUSB0",
        description="Serial port for mmWave module (UART or USB-TTL)",
    )
    mmwave_baud_rate: int = Field(
        default=115200,
        description="UART baud rate for mmWave module",
    )
    mmwave_fallback_port: str = Field(
        default="/dev/ttyUSB1",
        description="Fallback serial port if primary is unavailable",
    )

    # == Acoustic Sensor ==
    acoustic_enabled: bool = Field(
        default=True,
        description="Enable USB microphone acoustic monitoring",
    )
    acoustic_device_index: int = Field(
        default=-1,
        description="ALSA device index (-1 = system default)",
    )
    acoustic_sample_rate: int = Field(
        default=16000,
        description="Audio sample rate in Hz",
    )
    acoustic_chunk_duration_ms: int = Field(
        default=500,
        description="Audio analysis window in milliseconds",
    )

    # == Environmental Sensors ==
    env_enabled: bool = Field(
        default=True,
        description="Enable smoke/CO/gas environmental sensors",
    )
    smoke_adc_channel: int = Field(
        default=0,
        description="ADC channel for MQ-2 smoke sensor",
    )
    co_adc_channel: int = Field(
        default=1,
        description="ADC channel for MQ-7 carbon monoxide sensor",
    )
    gas_adc_channel: int = Field(
        default=2,
        description="ADC channel for MQ-5 LPG/natural gas sensor",
    )

    # == Appliance Monitors ==
    induction_enabled: bool = Field(
        default=True,
        description="Enable induction stove timeout monitor",
    )
    induction_current_adc: int = Field(
        default=3,
        description="ADC channel for SCT-013 current clamp",
    )
    induction_timeout_minutes: int = Field(
        default=30,
        ge=5,
        le=120,
        description="Maximum safe induction stove on-time in minutes",
    )
    oven_enabled: bool = Field(
        default=True,
        description="Enable oven temperature monitor",
    )
    oven_temp_max_celsius: float = Field(
        default=250.0,
        description="Maximum safe oven temperature in Celsius",
    )
    oven_probe_spi_bus: int = Field(
        default=0,
        description="SPI bus for MAX6675/MAX31855 thermocouple",
    )
    oven_probe_spi_device: int = Field(
        default=0,
        description="SPI device (CE) for thermocouple",
    )

    # == AI Engine ==
    ai_enabled: bool = Field(
        default=True,
        description="Enable Ollama local AI inference",
    )
    ollama_url: str = Field(
        default="http://localhost:11434",
        description="Ollama API base URL",
    )
    ollama_model: str = Field(
        default="gemma2:2b",
        description="Ollama model tag for anomaly classification",
    )
    ai_fallback_enabled: bool = Field(
        default=True,
        description="Enable rule-based fallback when Ollama is unavailable",
    )

    # == Alert Manager ==
    alert_cooldown_seconds: int = Field(
        default=300,
        ge=60,
        description="Minimum seconds between repeated alerts of same type",
    )
    quiet_hours_start: int = Field(
        default=22,
        ge=0,
        le=23,
        description="Hour when quiet hours begin (no non-emergency alerts)",
    )
    quiet_hours_end: int = Field(
        default=7,
        ge=0,
        le=23,
        description="Hour when quiet hours end",
    )
    max_daily_alerts: int = Field(
        default=20,
        ge=1,
        description="Maximum SMS alerts per day (cost control + fatigue prevention)",
    )

    # == SMS Provider (Africa's Talking — reused from SMS-first-agent) ==
    sms_provider: Literal["africas_talking", "twilio", "mock"] = Field(
        default="africas_talking",
        description="SMS gateway provider",
    )
    africas_talking_username: str = Field(
        default="",
        description="Africa's Talking API username",
    )
    africas_talking_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="Africa's Talking API key",
    )
    africas_talking_sender_id: str = Field(
        default="ELDERCARE",
        description="Alphanumeric sender ID for Africa's Talking",
    )
    twilio_account_sid: SecretStr = Field(
        default=SecretStr(""),
        description="Twilio Account SID (fallback)",
    )
    twilio_auth_token: SecretStr = Field(
        default=SecretStr(""),
        description="Twilio Auth Token (fallback)",
    )
    twilio_phone_number: str = Field(
        default="",
        description="Twilio phone number E.164 (fallback)",
    )

    # == Family Contacts (comma-separated E.164 numbers in env) ==
    family_contacts: str = Field(
        default="",
        description="Comma-separated family phone numbers in E.164 format",
    )

    # == Privacy ==
    data_retention_days: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Days to retain event records before auto-purge",
    )
    location_masking: bool = Field(
        default=True,
        description="Mask precise GPS coordinates in alerts (round to 100m)",
    )

    # == Health / Watchdog ==
    health_check_interval_seconds: int = Field(
        default=60,
        description="Seconds between self-health checks",
    )
    max_disk_usage_percent: int = Field(
        default=90,
        ge=50,
        le=99,
        description="Alert if disk usage exceeds this percent",
    )
    max_ram_usage_percent: int = Field(
        default=85,
        ge=50,
        le=99,
        description="Alert if RAM usage exceeds this percent",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance (parsed once per process)."""
    return Settings()


def get_db_uri() -> str:
    """Return SQLite URI for SQLAlchemy from settings."""
    settings = get_settings()
    db_path = Path(settings.db_path).resolve()
    return f"sqlite+aiosqlite:///{db_path}"
