"""Build decision DAG from parallel-decoded forks."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import networkx as nx

from choice_sphere.data.schemas import (
    ChoiceFork,
    ChoiceCategory,
    DecisionGraph,
    DecodeMode,
    ForkOption,
    VisualEvidence,
)


class CausalGraphBuilder:
    """Construct causal decision graph linking forks across time."""

    def __init__(self, temporal_link_threshold: float = 8.0):
        self.temporal_link_threshold = temporal_link_threshold

    def build(
        self,
        raw_forks: List[dict],
        video_duration: float,
    ) -> DecisionGraph:
        nodes = [self._to_choice_fork(f, i) for i, f in enumerate(raw_forks)]
        edges = self._infer_edges(nodes)
        roots, terminals = self._find_roots_and_terminals(nodes, edges)
        narrative = self._synthesize_narrative(nodes)
        entropy = self._decision_entropy(nodes)

        return DecisionGraph(
            nodes=nodes,
            edges=edges,
            root_forks=roots,
            terminal_forks=terminals,
            narrative_arc=narrative,
            total_decision_entropy=entropy,
        )

    def _to_choice_fork(self, fork: dict, index: int) -> ChoiceFork:
        options = [
            ForkOption(**o) if isinstance(o, dict) else o
            for o in fork.get("options", [])
        ]
        evidence = [
            VisualEvidence(**e) if isinstance(e, dict) else e
            for e in fork.get("visual_evidence", [])
        ]
        return ChoiceFork(
            fork_id=fork.get("fork_id", f"fork_{index:04d}"),
            timestamp_start=fork["timestamp_start"],
            timestamp_end=fork["timestamp_end"],
            category=ChoiceCategory(fork.get("category", "unknown")),
            context_summary=fork.get("context_summary", ""),
            options=options,
            selected_option=fork.get("selected_option", ""),
            confidence=fork.get("confidence", 0.0),
            ambiguity=fork.get("ambiguity", 0.0),
            visual_evidence=evidence,
            audio_cue=fork.get("audio_cue"),
            decode_mode_used=DecodeMode(fork.get("decode_mode_used", "fast")),
            causal_parents=fork.get("causal_parents", []),
            metadata=fork.get("metadata", {}),
        )

    def _infer_edges(self, nodes: List[ChoiceFork]) -> List[Tuple[str, str]]:
        sorted_nodes = sorted(nodes, key=lambda n: n.timestamp_start)
        edges: List[Tuple[str, str]] = []

        for i, parent in enumerate(sorted_nodes):
            for child in sorted_nodes[i + 1 :]:
                dt = child.timestamp_start - parent.timestamp_end
                if dt < 0:
                    continue
                if dt > self.temporal_link_threshold:
                    break
                if self._causally_related(parent, child):
                    edges.append((parent.fork_id, child.fork_id))
                    child.causal_parents.append(parent.fork_id)

        return edges

    @staticmethod
    def _causally_related(parent: ChoiceFork, child: ChoiceFork) -> bool:
        # Category transitions that suggest causal chains
        chains = {
            (ChoiceCategory.DIALOGUE, ChoiceCategory.STRATEGIC),
            (ChoiceCategory.MORAL, ChoiceCategory.STRATEGIC),
            (ChoiceCategory.NAVIGATION, ChoiceCategory.INTERACTION),
            (ChoiceCategory.INTERACTION, ChoiceCategory.DIALOGUE),
            (ChoiceCategory.ECONOMIC, ChoiceCategory.STRATEGIC),
            (ChoiceCategory.AESTHETIC, ChoiceCategory.INTERACTION),
        }
        if (parent.category, child.category) in chains:
            return True
        if parent.category == child.category and child.confidence > 0.6:
            return True
        return child.confidence * parent.confidence > 0.35

    def _find_roots_and_terminals(
        self, nodes: List[ChoiceFork], edges: List[Tuple[str, str]]
    ) -> Tuple[List[str], List[str]]:
        g = nx.DiGraph()
        for n in nodes:
            g.add_node(n.fork_id)
        g.add_edges_from(edges)

        roots = [n for n in g.nodes if g.in_degree(n) == 0]
        terminals = [n for n in g.nodes if g.out_degree(n) == 0]
        return roots, terminals

    @staticmethod
    def _synthesize_narrative(nodes: List[ChoiceFork]) -> str:
        if not nodes:
            return "No decision forks detected."
        sorted_nodes = sorted(nodes, key=lambda n: n.timestamp_start)
        parts = [
            f"[{n.timestamp_start:.1f}s] {n.category.value}: chose '{n.selected_option}'"
            for n in sorted_nodes[:8]
        ]
        suffix = f" ... (+{len(sorted_nodes) - 8} more)" if len(sorted_nodes) > 8 else ""
        return " → ".join(parts) + suffix

    @staticmethod
    def _decision_entropy(nodes: List[ChoiceFork]) -> float:
        entropy = 0.0
        for node in nodes:
            probs = [o.probability for o in node.options if o.probability > 0]
            if not probs:
                continue
            total = sum(probs)
            probs = [p / total for p in probs]
            entropy -= sum(p * math.log2(p + 1e-12) for p in probs)
        return entropy / max(len(nodes), 1)
