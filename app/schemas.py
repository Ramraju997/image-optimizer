"""Data contracts.

EditPlan is what the VLM must produce. It is deliberately flat and enum-heavy
so it compiles to a tight JSON-schema grammar (Ollama `format`, llama.cpp
`json_schema`) and small models can fill it reliably. Everything downstream
(ground -> edit -> verify -> finalize) is deterministic code driven by it.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PLAN_VERSION = "1.0"


# --------------------------------------------------------------------------- #
# EditPlan
# --------------------------------------------------------------------------- #
class OpType(str, Enum):
    global_adjust = "global_adjust"        # exposure/contrast/saturation/temperature, no model
    local_edit = "local_edit"              # change something inside a mask (diffusion)
    remove_object = "remove_object"        # erase + inpaint
    replace_background = "replace_background"
    face_retouch = "face_retouch"          # skin, blemishes, eyes, teeth
    restyle = "restyle"                    # whole-image style change
    relight = "relight"
    add_object = "add_object"


class TargetKind(str, Enum):
    whole_image = "whole_image"
    person = "person"
    face = "face"
    face_part = "face_part"
    object = "object"
    background = "background"


class FacePart(str, Enum):
    skin = "skin"
    hair = "hair"
    eyes = "eyes"
    eyebrows = "eyebrows"
    nose = "nose"
    lips = "lips"
    teeth = "teeth"
    ears = "ears"
    neck = "neck"


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: TargetKind
    label: str | None = Field(
        None, max_length=80,
        description="Short noun phrase for open-vocabulary grounding, e.g. 'red car', 'man on the left'.",
    )
    face_part: FacePart | None = None
    instance: int | None = Field(
        None, ge=0, le=20,
        description="0-based index when several matches exist, left-to-right.",
    )

    @model_validator(mode="after")
    def _check(self) -> "Target":
        if self.kind == TargetKind.face_part and self.face_part is None:
            raise ValueError("face_part is required when kind is 'face_part'")
        if self.kind in (TargetKind.object, TargetKind.person) and not self.label:
            raise ValueError(f"label is required when kind is '{self.kind.value}'")
        return self


class GlobalAdjustments(BaseModel):
    """Deterministic photo adjustments, each in [-1, 1] (0 = unchanged)."""

    model_config = ConfigDict(extra="forbid")

    exposure: float = Field(0.0, ge=-1, le=1)
    contrast: float = Field(0.0, ge=-1, le=1)
    saturation: float = Field(0.0, ge=-1, le=1)
    temperature: float = Field(0.0, ge=-1, le=1, description="negative = cooler, positive = warmer")
    sharpness: float = Field(0.0, ge=-1, le=1)


class EditOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: OpType
    target: Target
    instruction: str = Field(
        ..., min_length=1, max_length=400,
        description="Imperative prompt for the editor model, in English.",
    )
    strength: float = Field(0.6, ge=0.0, le=1.0, description="How strongly to apply the edit.")
    preserve_identity: bool = Field(
        False, description="True when a real person's face must stay recognisable."
    )
    adjustments: GlobalAdjustments | None = Field(
        None, description="Only for op 'global_adjust'."
    )

    @model_validator(mode="after")
    def _check(self) -> "EditOperation":
        if self.op == OpType.global_adjust and self.adjustments is None:
            raise ValueError("global_adjust requires 'adjustments'")
        if self.op == OpType.replace_background and self.target.kind != TargetKind.background:
            raise ValueError("replace_background must target 'background'")
        return self


class Verification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_identity_similarity: float = Field(0.6, ge=0.0, le=1.0, description="ArcFace cosine")
    max_lpips_outside_mask: float = Field(0.08, ge=0.0, le=1.0)
    max_retries: int = Field(2, ge=0, le=5)


class OutputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    upscale: Literal[1, 2, 4] = 1
    format: Literal["png", "jpeg", "webp"] = "png"
    match_color: bool = True


class EditPlan(BaseModel):
    """Schema-validated plan produced by the VLM planner."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = PLAN_VERSION
    summary: str = Field(..., min_length=1, max_length=300,
                         description="One sentence: what the user wants.")
    image_description: str = Field("", max_length=600,
                                   description="Brief description of what is in the image.")
    operations: list[EditOperation] = Field(..., min_length=1, max_length=6)
    verification: Verification = Field(default_factory=Verification)
    output: OutputSpec = Field(default_factory=OutputSpec)
    refused: bool = Field(False, description="True if the request cannot or should not be done.")
    refusal_reason: str | None = Field(None, max_length=300)

    @model_validator(mode="after")
    def _identity_defaults(self) -> "EditPlan":
        if self.refused and not self.refusal_reason:
            raise ValueError("refusal_reason is required when refused is true")
        return self

    @property
    def needs_faces(self) -> bool:
        return any(
            o.preserve_identity or o.target.kind in (TargetKind.face, TargetKind.face_part)
            for o in self.operations
        )


# --------------------------------------------------------------------------- #
# Jobs / API
# --------------------------------------------------------------------------- #
class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


class Stage(str, Enum):
    ingest = "ingest"
    plan = "plan"
    ground = "ground"
    edit = "edit"
    verify = "verify"
    finalize = "finalize"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ProgressEvent(BaseModel):
    job_id: str
    status: JobStatus
    stage: Stage | None = None
    progress: float = Field(0.0, ge=0.0, le=1.0)  # overall 0..1
    message: str = ""
    data: dict | None = None
    ts: datetime = Field(default_factory=utcnow)


class JobInfo(BaseModel):
    id: str
    status: JobStatus
    prompt: str
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    stage: Stage | None = None
    progress: float = 0.0
    error: str | None = None
    plan: EditPlan | None = None
    report: dict | None = None
    output_url: str | None = None
    queue_position: int | None = None
