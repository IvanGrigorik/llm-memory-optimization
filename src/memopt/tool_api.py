"""Explicit native function-tool definitions with strict argument validation."""
from dataclasses import dataclass
from typing import Callable
from pydantic import BaseModel, ConfigDict, Field


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class RoundNumber(Arguments):
    round: int = Field(ge=0, description="Round number from the rounds table; 0 is the original kernel.")


class Submission(Arguments):
    kernel: str = Field(description="The complete kernel file.")
    summary: str = Field(description="Short plain-text summary: strategies applied, key parameters, expected effect.")
    strategies: list[str] = Field(description="Catalog strategy names this kernel applies, in priority order.")


class FreeSubmission(Submission):
    strategies: list[str] = Field(description="Short names (a few words each) of the optimizations this kernel "
                                              "applies, in priority order.")


@dataclass
class Tool:
    name: str
    description: str
    arguments: type[BaseModel]
    function: Callable

    @property
    def schema(self):
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                  "parameters": self.arguments.model_json_schema()}}

    def __call__(self, **kwargs):
        return self.function(**self.arguments.model_validate(kwargs).model_dump())
