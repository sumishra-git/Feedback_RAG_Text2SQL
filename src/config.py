"""
Central configuration loader.

Loads config/config.yaml plus environment variables (.env) into a single,
typed, importable object so every module reads settings the same way
instead of re-parsing YAML or re-reading env vars independently.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

load_dotenv(PROJECT_ROOT / ".env")


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class Settings:
    raw: dict[str, Any] = field(repr=False)

    # --- paths -------------------------------------------------------
    @property
    def bird_root(self) -> Path:
        return PROJECT_ROOT / self.raw["paths"]["bird_root"]

    @property
    def processed_schema_dir(self) -> Path:
        p = PROJECT_ROOT / self.raw["paths"]["processed_schema_dir"]
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def faiss_index_dir(self) -> Path:
        p = PROJECT_ROOT / self.raw["paths"]["faiss_index_dir"]
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def results_dir(self) -> Path:
        p = PROJECT_ROOT / self.raw["paths"]["results_dir"]
        p.mkdir(parents=True, exist_ok=True)
        return p

    # --- selected databases -------------------------------------------
    @property
    def selected_databases(self) -> list[dict[str, str]]:
        return self.raw["databases"]["selected"]

    # --- embedding -----------------------------------------------------
    @property
    def embedding_model_name(self) -> str:
        return self.raw["embedding"]["model_name"]

    @property
    def embedding_use_fp16(self) -> bool:
        return self.raw["embedding"]["use_fp16"]

    # --- retrieval -------------------------------------------------------
    @property
    def top_k(self) -> int:
        return self.raw["retrieval"]["top_k"]

    @property
    def k_increment(self) -> int:
        return self.raw["retrieval"].get("k_increment", 0)

    # --- linking -----------------------------------------------------------
    @property
    def alpha(self) -> float:
        return self.raw["linking"]["alpha"]

    @property
    def tau(self) -> float:
        return self.raw["linking"]["tau"]

    # --- generation --------------------------------------------------------
    @property
    def llm_model(self) -> str:
        return os.getenv("GPT_MODEL", self.raw["generation"]["llm_model"])

    @property
    def temperature(self) -> float:
        return self.raw["generation"]["temperature"]

    @property
    def num_few_shot_examples(self) -> int:
        return self.raw["generation"]["num_few_shot_examples"]

    @property
    def few_shot_train_path(self) -> Path:
        return self.bird_root / self.raw["generation"].get("few_shot_train_file", "train.json")

    # --- execution -----------------------------------------------------------
    @property
    def execution_timeout_seconds(self) -> int:
        return self.raw["execution"]["timeout_seconds"]

    # --- feedback loop -----------------------------------------------------
    @property
    def max_iterations(self) -> int:
        return self.raw["feedback_loop"]["max_iterations"]

    # --- secrets -------------------------------------------------------------
    @property
    def openai_api_key(self) -> str | None:
        return os.getenv("OPENAI_API_KEY")


def load_settings(path: Path = DEFAULT_CONFIG_PATH) -> Settings:
    return Settings(raw=_load_yaml(path))


# Module-level singleton for convenient `from src.config import settings`
settings = load_settings()
