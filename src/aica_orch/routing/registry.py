"""Validated external model configuration."""
from __future__ import annotations

from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, ConfigDict, Field, AliasChoices


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    name: str = Field(min_length=1)
    provider: Literal["ollama", "openai_compat", "fake", "litellm"]
    model_id: str = Field(min_length=1, validation_alias=AliasChoices("model_id", "model"))
    tier: Literal["local", "cloud"] = "local"
    cost_per_1k_input: float = Field(default=0.0, ge=0)
    cost_per_1k_output: float = Field(default=0.0, ge=0)
    base_url: str | None = None
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=60.0, gt=0)
    enabled: bool = True
    task_types: tuple[str, ...] = ()


class ModelRegistry:
    def __init__(self, models: list[ModelSpec]):
        if len({model.name for model in models}) != len(models):
            raise ValueError("Model names must be unique")
        self.models = {model.name: model for model in models}

    @classmethod
    def from_dict(cls, data: dict) -> ModelRegistry:
        models = data.get("models", data)
        if isinstance(models, dict):
            entries = []
            for name, spec in models.items():
                if "name" in spec and spec["name"] != name:
                    raise ValueError("Model name conflicts with mapping key")
                entries.append(ModelSpec.model_validate({**spec, "name": name}))
        elif isinstance(models, list):
            entries = [ModelSpec.model_validate(spec) for spec in models]
        else:
            raise ValueError("Models must be a mapping or list")
        return cls(entries)

    @classmethod
    def from_yaml(cls, path: Path | str) -> ModelRegistry:
        with Path(path).open(encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
        if not isinstance(data, dict):
            raise ValueError("Model configuration must be a mapping")
        return cls.from_dict(data)
