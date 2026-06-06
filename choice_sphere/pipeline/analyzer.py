"""Main ChoiceSphere video analysis orchestrator."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from choice_sphere.data.schemas import (
    AnalysisReport,
    ChoiceFork,
    DecodeMode,
    VisualEvidence,
)
from choice_sphere.data.video_loader import VideoLoader
from choice_sphere.models.causal_graph import CausalGraphBuilder
from choice_sphere.models.exotic_backbone import ExoticModelStack
from choice_sphere.models.fork_decoder import ParallelForkDecoder
from choice_sphere.pipeline.counterfactual import CounterfactualEngine

logger = logging.getLogger(__name__)


class ChoiceSphereAnalyzer:
    """
    End-to-end pipeline:
      Video → Exotic Backbone → Parallel Fork Decoding → Causal Graph → Counterfactuals
    """

    def __init__(self, config_path: Optional[str] = None):
        self.config = self._load_config(config_path)
        self.backbone = ExoticModelStack(self.config)
        inf = self.config.get("inference", {})
        self.decoder = ParallelForkDecoder(
            fork_atomic_dim=inf.get("fork_atomic_dim", 128),
            max_forks=inf.get("max_forks", 32),
            confidence_threshold=inf.get("confidence_threshold", 0.55),
            ambiguity_threshold=inf.get("ambiguity_threshold", 0.35),
            decode_mode=DecodeMode(inf.get("decode_mode", "hybrid")),
        )
        self.graph_builder = CausalGraphBuilder()
        self.counterfactual_engine = CounterfactualEngine()
        self._model_stack: List[str] = []

    @staticmethod
    def _load_config(config_path: Optional[str]) -> Dict[str, Any]:
        if config_path and Path(config_path).exists():
            with open(config_path) as f:
                return yaml.safe_load(f)
        default = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
        if default.exists():
            with open(default) as f:
                return yaml.safe_load(f)
        return {}

    def analyze(
        self,
        video_path: str,
        output_dir: Optional[str] = None,
        enable_audio: bool = True,
    ) -> AnalysisReport:
        t0 = time.perf_counter()
        self._model_stack = self.backbone.load()

        loader = VideoLoader(
            video_path,
            fps_sample=self.config.get("inference", {}).get("fps_sample", 2.0),
            window_seconds=self.config.get("inference", {}).get("window_seconds", 4.0),
            stride_seconds=self.config.get("inference", {}).get("stride_seconds", 1.0),
        )

        transcript = None
        if enable_audio:
            transcript = self.backbone.transcribe_audio(video_path)

        all_forks: List[dict] = []
        fork_idx = 0

        for window in loader.iter_windows():
            embedding, scores = self.backbone.embed_window(window.frames, transcript)
            text_hints = self.backbone.extract_text_hints(transcript)

            predictions = self.decoder.encode_window(
                window_embedding=embedding,
                window_start=window.start_sec,
                window_end=window.end_sec,
                motion_score=scores["motion_score"],
                scene_change_score=scores["scene_change_score"],
                text_hints=text_hints,
            )

            for pred in predictions:
                fork_dict = {
                    "fork_id": f"fork_{fork_idx:04d}",
                    "timestamp_start": pred.timestamp_start,
                    "timestamp_end": pred.timestamp_end,
                    "category": pred.category.value,
                    "context_summary": pred.context_summary,
                    "options": [o.model_dump() for o in pred.options],
                    "selected_option": pred.selected_option,
                    "confidence": pred.confidence,
                    "ambiguity": pred.ambiguity,
                    "visual_evidence": [
                        {
                            "frame_index": window.index,
                            "timestamp_sec": pred.timestamp_start,
                            "bbox": pred.evidence_bbox,
                            "saliency": pred.evidence_saliency,
                            "description": f"Evidence region for {pred.selected_option}",
                        }
                    ],
                    "audio_cue": transcript[:120] if transcript and scores.get("audio_choice_boost", 0) > 0 else None,
                    "decode_mode_used": pred.decode_mode.value,
                    "metadata": {
                        "window_index": window.index,
                        "motion_score": scores["motion_score"],
                        "scene_change_score": scores["scene_change_score"],
                    },
                }
                all_forks.append(fork_dict)
                fork_idx += 1

        graph = self.graph_builder.build(all_forks, loader.duration_sec)
        forks = graph.nodes

        counterfactuals = []
        if self.config.get("analysis", {}).get("enable_counterfactual", True):
            counterfactuals = self.counterfactual_engine.generate(graph, forks)

        elapsed = time.perf_counter() - t0
        throughput = self.decoder.throughput_estimate(len(forks), elapsed)

        report = AnalysisReport(
            video_path=str(video_path),
            duration_sec=loader.duration_sec,
            total_forks=len(forks),
            decode_mode=DecodeMode(self.config.get("inference", {}).get("decode_mode", "hybrid")),
            model_stack=self._model_stack,
            forks=forks,
            graph=graph,
            counterfactuals=counterfactuals,
            summary=self._build_summary(forks, graph, counterfactuals),
            processing_time_sec=elapsed,
            throughput_forks_per_sec=throughput,
        )

        if output_dir:
            self._save_outputs(report, output_dir)

        return report

    @staticmethod
    def _build_summary(forks, graph, counterfactuals) -> str:
        if not forks:
            return "No decision forks detected in this video."
        top = sorted(forks, key=lambda f: f.confidence, reverse=True)[:3]
        lines = [
            f"Detected {len(forks)} decision fork(s) across {len(graph.edges)} causal link(s).",
            f"Decision entropy: {graph.total_decision_entropy:.2f} bits.",
            f"Generated {len(counterfactuals)} counterfactual branch(es).",
            "Top choices:",
        ]
        for f in top:
            lines.append(
                f"  • [{f.timestamp_start:.1f}s] {f.category.value}: "
                f"'{f.selected_option}' (conf={f.confidence:.2f})"
            )
        return "\n".join(lines)

    def _save_outputs(self, report: AnalysisReport, output_dir: str) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        if self.config.get("output", {}).get("save_report", True):
            with open(out / "analysis_report.json", "w") as f:
                json.dump(report.to_dict(), f, indent=2, default=str)

        if self.config.get("output", {}).get("save_graph", True):
            try:
                from choice_sphere.viz.decision_graph import render_decision_graph
                render_decision_graph(report.graph, str(out / "decision_graph.png"))
            except Exception as exc:
                logger.warning("Graph viz failed: %s", exc)

        if self.config.get("output", {}).get("save_timeline", True):
            try:
                from choice_sphere.viz.timeline import render_timeline
                render_timeline(report.forks, report.duration_sec, str(out / "timeline.png"))
            except Exception as exc:
                logger.warning("Timeline viz failed: %s", exc)
