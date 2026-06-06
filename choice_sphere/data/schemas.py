"""Pydantic schemas for Parallel Fork Decoding outputs."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


class ChoiceCategory(str, Enum):
    NAVIGATION = "navigation"
    INTERACTION = "interaction"
    DIALOGUE = "dialogue"
    MORAL = "moral"
    STRATEGIC = "strategic"
    AESTHETIC = "aesthetic"
    ECONOMIC = "economic"
    UNKNOWN = "unknown"


class DecodeMode(str, Enum):
    FAST = "fast"
    SLOW = "slow"
    HYBRID = "hybrid"


class VisualEvidence(BaseModel):
    """Spatial grounding of a choice moment — PBD boxes become temporal regions."""

    frame_index: int
    timestamp_sec: float
    bbox: Tuple[float, float, float, float] = Field(
        description="Normalized (x1, y1, x2, y2) evidence region"
    )
    saliency: float = Field(ge=0.0, le=1.0)
    description: str = ""


class ForkOption(BaseModel):
    label: str
    description: str = ""
    probability: float = Field(ge=0.0, le=1.0, default=0.0)
    consequence_hint: str = ""
    ethical_score: Optional[float] = Field(default=None, ge=-1.0, le=1.0)


class ChoiceFork(BaseModel):
    """
    Atomic decision unit — analogue of a bounding box in LocateAnything PBD.

    Instead of (x1,y1,x2,y2) decoded in parallel, we decode:
    (t_start, t_end, category, options[], selected, confidence, evidence)
    """

    fork_id: str
    timestamp_start: float
    timestamp_end: float
    category: ChoiceCategory = ChoiceCategory.UNKNOWN
    context_summary: str
    options: List[ForkOption]
    selected_option: str
    confidence: float = Field(ge=0.0, le=1.0)
    ambiguity: float = Field(ge=0.0, le=1.0, default=0.0)
    visual_evidence: List[VisualEvidence] = Field(default_factory=list)
    audio_cue: Optional[str] = None
    decode_mode_used: DecodeMode = DecodeMode.FAST
    causal_parents: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CounterfactualBranch(BaseModel):
    """What-if analysis for a detected fork."""

    fork_id: str
    alternative_option: str
    predicted_outcome: str
    outcome_probability: float = Field(ge=0.0, le=1.0)
    narrative_delta: str
    risk_score: float = Field(ge=0.0, le=1.0, default=0.5)


class DecisionGraph(BaseModel):
    """DAG of choices and their causal dependencies."""

    nodes: List[ChoiceFork]
    edges: List[Tuple[str, str]] = Field(
        description="(parent_fork_id, child_fork_id) causal links"
    )
    root_forks: List[str] = Field(default_factory=list)
    terminal_forks: List[str] = Field(default_factory=list)
    narrative_arc: str = ""
    total_decision_entropy: float = 0.0


class AnalysisReport(BaseModel):
    """Full ChoiceSphere analysis output."""

    video_path: str
    duration_sec: float
    total_forks: int
    decode_mode: DecodeMode
    model_stack: List[str]
    forks: List[ChoiceFork]
    graph: DecisionGraph
    counterfactuals: List[CounterfactualBranch]
    summary: str
    processing_time_sec: float
    throughput_forks_per_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()
