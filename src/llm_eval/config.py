import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    anthropic_model: str = "claude-sonnet-4-20250514"
    mlflow_tracking_uri: str = "file:./mlruns"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"),
        )
