import re
import secrets
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .pipeline import MODELS


class Status(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"


ACTIVE = (Status.QUEUED, Status.RUNNING)
TERMINAL = tuple(status for status in Status if status not in ACTIVE)
BLOCKED_PROMPT = re.compile(r"\b(?:child pornography|child sexual abuse material|sexualized minors?)\b", re.I)


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    prompt: Annotated[str, Field(min_length=1, max_length=1000)]
    negative: Annotated[str, Field(max_length=500)] = ""
    width: int = 512
    height: int = 512
    steps: Annotated[int, Field(ge=1, le=40)] | None = None
    cfg: Annotated[float, Field(ge=0, le=12)] | None = None
    seed: Annotated[int, Field(ge=0, lt=2**32)] | None = None
    batch: Annotated[int, Field(ge=1, le=4)] = 1
    model: str = "sd-turbo"

    @model_validator(mode="after")
    def validate_model_settings(self):
        if self.model not in MODELS:
            raise ValueError("Unknown model")
        model = MODELS[self.model]
        if [self.width, self.height] not in model["sizes"]:
            raise ValueError(f"Unsupported dimensions for {self.model}")
        if self.steps is None:
            self.steps = model["default_steps"]
        if not model["min_steps"] <= self.steps <= model["max_steps"]:
            raise ValueError(f"{self.model} requires {model['min_steps']}–{model['max_steps']} steps")
        if self.cfg is None:
            self.cfg = model["guidance_scale"]
        if self.seed is None:
            self.seed = secrets.randbits(32)
        return self
