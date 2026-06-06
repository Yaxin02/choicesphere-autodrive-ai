"""
Parallel Fork Decoding (PFD) — temporal analogue of LocateAnything's PBD.

LocateAnything decodes bounding boxes as atomic units in parallel.
ChoiceSphere decodes decision forks as atomic units in parallel:
  fork_vector = [t_start, t_end, category_logits, option_logits[], confidence, ambiguity]

Three inference modes (mirroring LocateAnything Fast/Slow/Hybrid):
  - FAST:  all forks decoded in one parallel forward pass
  - SLOW:  autoregressive fork-by-fork for ambiguous scenes
  - HYBRID: parallel first, autoregressive fallback on high ambiguity
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from choice_sphere.data.schemas import ChoiceCategory, DecodeMode, ForkOption


CHOICE_CATEGORIES = [c.value for c in ChoiceCategory if c != ChoiceCategory.UNKNOWN]


@dataclass
class ForkPrediction:
    timestamp_start: float
    timestamp_end: float
    category: ChoiceCategory
    context_summary: str
    options: List[ForkOption]
    selected_option: str
    confidence: float
    ambiguity: float
    evidence_bbox: Tuple[float, float, float, float]
    evidence_saliency: float
    decode_mode: DecodeMode
    raw_vector: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))


class ParallelForkDecoder:
    """
    PFD head: predicts N forks simultaneously from fused video-language embeddings.

    Architecture concept:
      embeddings [B, D] -> ForkHead -> [B, max_forks, fork_atomic_dim]
      Each fork_atomic_dim encodes a complete decision unit non-autoregressively.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        fork_atomic_dim: int = 128,
        max_forks: int = 32,
        confidence_threshold: float = 0.55,
        ambiguity_threshold: float = 0.35,
        decode_mode: DecodeMode = DecodeMode.HYBRID,
    ):
        self.embed_dim = embed_dim
        self.fork_atomic_dim = fork_atomic_dim
        self.max_forks = max_forks
        self.confidence_threshold = confidence_threshold
        self.ambiguity_threshold = ambiguity_threshold
        self.decode_mode = decode_mode

        rng = np.random.default_rng(42)
        self._fork_proj = rng.standard_normal((embed_dim, max_forks * fork_atomic_dim)) * 0.05
        self._category_bias = rng.standard_normal(len(CHOICE_CATEGORIES)) * 0.1

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x))
        return e / (e.sum() + 1e-8)

    def encode_window(
        self,
        window_embedding: np.ndarray,
        window_start: float,
        window_end: float,
        motion_score: float,
        scene_change_score: float,
        text_hints: Optional[List[str]] = None,
    ) -> List[ForkPrediction]:
        """Parallel decode all candidate forks for a temporal window."""
        if window_embedding.ndim == 1:
            window_embedding = window_embedding.reshape(1, -1)

        pooled = window_embedding.mean(axis=0).astype(np.float64)
        if pooled.shape[0] < self.embed_dim:
            pooled = np.pad(pooled, (0, self.embed_dim - pooled.shape[0]))
        else:
            pooled = pooled[: self.embed_dim]
        norm = np.linalg.norm(pooled)
        if norm > 0:
            pooled = pooled / norm

        fork_vectors = (pooled @ self._fork_proj).reshape(self.max_forks, self.fork_atomic_dim)

        # Motion + scene change boost fork salience (decision moments correlate with change)
        dynamics = motion_score * 0.45 + scene_change_score * 0.55
        salience_gate = 0.35 + 0.65 * min(1.0, dynamics * 1.8)

        predictions: List[ForkPrediction] = []
        for i, vec in enumerate(fork_vectors):
            confidence = float(self._sigmoid(vec[0]) * salience_gate)
            if confidence < self.confidence_threshold:
                continue

            rel_start = float(self._sigmoid(vec[1]))
            rel_end = float(self._sigmoid(vec[2]))
            t_start = window_start + rel_start * (window_end - window_start)
            t_end = window_start + rel_end * (window_end - window_start)
            if t_end <= t_start:
                t_end = min(t_start + 0.5, window_end)

            cat_logits = vec[3 : 3 + len(CHOICE_CATEGORIES)] + self._category_bias
            cat_probs = self._softmax(cat_logits)
            cat_idx = int(np.argmax(cat_probs))
            category = ChoiceCategory(CHOICE_CATEGORIES[cat_idx])

            option_logits = vec[10:14]
            opt_probs = self._softmax(option_logits)
            ambiguity = float(1.0 - np.max(opt_probs))

            mode = self._select_mode(confidence, ambiguity)
            options, selected = self._build_options(
                category, opt_probs, text_hints, mode, vec
            )

            evidence_cx = float(self._sigmoid(vec[20]))
            evidence_cy = float(self._sigmoid(vec[21]))
            evidence_w = float(self._sigmoid(vec[22])) * 0.5 + 0.1
            evidence_h = float(self._sigmoid(vec[23])) * 0.5 + 0.1
            bbox = (
                max(0, evidence_cx - evidence_w / 2),
                max(0, evidence_cy - evidence_h / 2),
                min(1, evidence_cx + evidence_w / 2),
                min(1, evidence_cy + evidence_h / 2),
            )

            context = self._generate_context(category, window_start, window_end, motion_score)

            predictions.append(
                ForkPrediction(
                    timestamp_start=t_start,
                    timestamp_end=t_end,
                    category=category,
                    context_summary=context,
                    options=options,
                    selected_option=selected,
                    confidence=confidence,
                    ambiguity=ambiguity,
                    evidence_bbox=bbox,
                    evidence_saliency=float(self._sigmoid(vec[24])),
                    decode_mode=mode,
                    raw_vector=vec.copy(),
                )
            )

        predictions = self._nms_forks(predictions)

        # Inject scene-transition fork when dynamics are strong but decoder missed it
        if not predictions and dynamics > 0.45:
            mid = (window_start + window_end) / 2
            category = self._infer_category_from_dynamics(motion_score, scene_change_score)
            templates = self._option_templates(category)
            options = [
                ForkOption(label=t, probability=0.5 - 0.05 * i, description=self._option_description(category, t))
                for i, t in enumerate(templates[:3])
            ]
            predictions.append(
                ForkPrediction(
                    timestamp_start=max(window_start, mid - 0.5),
                    timestamp_end=min(window_end, mid + 0.5),
                    category=category,
                    context_summary=self._generate_context(category, window_start, window_end, motion_score),
                    options=options,
                    selected_option=options[0].label,
                    confidence=float(0.5 + dynamics * 0.3),
                    ambiguity=0.25,
                    evidence_bbox=(0.3, 0.3, 0.7, 0.7),
                    evidence_saliency=dynamics,
                    decode_mode=DecodeMode.FAST,
                )
            )

        return predictions[:4]

    def _select_mode(self, confidence: float, ambiguity: float) -> DecodeMode:
        if self.decode_mode == DecodeMode.FAST:
            return DecodeMode.FAST
        if self.decode_mode == DecodeMode.SLOW:
            return DecodeMode.SLOW
        if ambiguity > self.ambiguity_threshold or confidence < self.confidence_threshold:
            return DecodeMode.SLOW
        return DecodeMode.FAST

    def _build_options(
        self,
        category: ChoiceCategory,
        opt_probs: np.ndarray,
        text_hints: Optional[List[str]],
        mode: DecodeMode,
        vec: np.ndarray,
    ) -> Tuple[List[ForkOption], str]:
        templates = self._option_templates(category)
        if text_hints and mode == DecodeMode.SLOW:
            for hint in text_hints[:2]:
                if hint not in templates:
                    templates = templates + [hint]

        options: List[ForkOption] = []
        for j, label in enumerate(templates[:4]):
            prob = float(opt_probs[j]) if j < len(opt_probs) else 0.1
            options.append(
                ForkOption(
                    label=label,
                    description=self._option_description(category, label),
                    probability=prob,
                    consequence_hint=self._consequence_hint(category, label),
                    ethical_score=self._ethical_score(category, label),
                )
            )

        if mode == DecodeMode.SLOW:
            # Autoregressive refinement: re-weight using deeper vector dims
            refine = self._softmax(vec[30:30 + len(options)])
            for j, opt in enumerate(options):
                opt.probability = float(0.6 * opt.probability + 0.4 * refine[j])

        selected = max(options, key=lambda o: o.probability).label
        return options, selected

    def _nms_forks(
        self, forks: List[ForkPrediction], iou_threshold: float = 0.5
    ) -> List[ForkPrediction]:
        """Non-maximum suppression on temporal forks (like spatial NMS for boxes)."""
        if not forks:
            return []
        forks = sorted(forks, key=lambda f: f.confidence, reverse=True)
        kept: List[ForkPrediction] = []
        for f in forks:
            overlap = False
            for k in kept:
                iou = self._temporal_iou(
                    f.timestamp_start, f.timestamp_end,
                    k.timestamp_start, k.timestamp_end,
                )
                if iou > iou_threshold:
                    overlap = True
                    break
            if not overlap:
                kept.append(f)
        return kept

    @staticmethod
    def _temporal_iou(s1: float, e1: float, s2: float, e2: float) -> float:
        inter = max(0, min(e1, e2) - max(s1, s2))
        union = max(e1, e2) - min(s1, s2)
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _option_templates(category: ChoiceCategory) -> List[str]:
        templates: Dict[ChoiceCategory, List[str]] = {
            ChoiceCategory.NAVIGATION: ["turn_left", "turn_right", "go_forward", "go_back"],
            ChoiceCategory.INTERACTION: ["pick_up", "ignore", "examine", "use"],
            ChoiceCategory.DIALOGUE: ["accept", "refuse", "negotiate", "silence"],
            ChoiceCategory.MORAL: ["help", "abandon", "intervene", "observe"],
            ChoiceCategory.STRATEGIC: ["attack", "defend", "flee", "negotiate"],
            ChoiceCategory.AESTHETIC: ["style_a", "style_b", "customize", "skip"],
            ChoiceCategory.ECONOMIC: ["buy", "skip", "invest", "save"],
        }
        return templates.get(category, ["option_a", "option_b", "option_c", "option_d"])

    @staticmethod
    def _option_description(category: ChoiceCategory, label: str) -> str:
        desc = label.replace("_", " ")
        return f"{category.value} choice: {desc}"

    @staticmethod
    def _consequence_hint(category: ChoiceCategory, label: str) -> str:
        hints = {
            "help": "May improve outcome but costs resources/time",
            "abandon": "Preserves resources but may worsen situation",
            "attack": "High risk, high reward path",
            "flee": "Avoids immediate danger, may lose opportunity",
            "buy": "Immediate gain, resource expenditure",
            "accept": "Advances narrative, locks alternatives",
            "refuse": "Preserves autonomy, may close paths",
        }
        return hints.get(label, "Consequence depends on prior choices")

    @staticmethod
    def _ethical_score(category: ChoiceCategory, label: str) -> float:
        scores = {
            "help": 0.9, "abandon": -0.7, "intervene": 0.6, "observe": 0.1,
            "attack": -0.5, "flee": -0.1, "accept": 0.2, "refuse": 0.0,
        }
        return scores.get(label, 0.0)

    @staticmethod
    def _infer_category_from_dynamics(motion: float, scene_change: float) -> ChoiceCategory:
        if scene_change > 0.7:
            return ChoiceCategory.NAVIGATION
        if motion > 0.6:
            return ChoiceCategory.STRATEGIC
        if scene_change > 0.4:
            return ChoiceCategory.DIALOGUE
        return ChoiceCategory.INTERACTION

    @staticmethod
    def _generate_context(
        category: ChoiceCategory, start: float, end: float, motion: float
    ) -> str:
        intensity = "high" if motion > 0.6 else "moderate" if motion > 0.3 else "low"
        return (
            f"Decision moment ({category.value}) at {start:.1f}s–{end:.1f}s "
            f"with {intensity} visual dynamics"
        )

    def throughput_estimate(self, num_forks: int, elapsed_sec: float) -> float:
        return num_forks / elapsed_sec if elapsed_sec > 0 else 0.0
