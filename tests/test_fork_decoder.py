"""Tests for Parallel Fork Decoding."""

import numpy as np
import pytest

from choice_sphere.models.fork_decoder import ParallelForkDecoder, DecodeMode
from choice_sphere.data.schemas import ChoiceCategory
from choice_sphere.models.causal_graph import CausalGraphBuilder
from choice_sphere.pipeline.counterfactual import CounterfactualEngine


@pytest.fixture
def decoder():
    return ParallelForkDecoder(
        confidence_threshold=0.3,
        decode_mode=DecodeMode.HYBRID,
    )


def test_parallel_decode_returns_forks(decoder):
    embedding = np.random.default_rng(0).standard_normal(512)
    forks = decoder.encode_window(
        window_embedding=embedding,
        window_start=0.0,
        window_end=4.0,
        motion_score=0.8,
        scene_change_score=0.7,
    )
    assert isinstance(forks, list)
    for f in forks:
        assert f.timestamp_start >= 0.0
        assert f.timestamp_end > f.timestamp_start
        assert 0.0 <= f.confidence <= 1.0
        assert len(f.options) >= 2


def test_temporal_nms(decoder):
    forks = decoder._nms_forks([
        type("F", (), {"timestamp_start": 1.0, "timestamp_end": 2.0, "confidence": 0.9})(),
        type("F", (), {"timestamp_start": 1.2, "timestamp_end": 2.2, "confidence": 0.7})(),
        type("F", (), {"timestamp_start": 5.0, "timestamp_end": 6.0, "confidence": 0.8})(),
    ])
    assert len(forks) == 2


def test_causal_graph_builder():
    raw = [
        {
            "fork_id": "fork_0000",
            "timestamp_start": 1.0,
            "timestamp_end": 2.0,
            "category": "dialogue",
            "context_summary": "test",
            "options": [{"label": "accept", "probability": 0.7}, {"label": "refuse", "probability": 0.3}],
            "selected_option": "accept",
            "confidence": 0.8,
            "ambiguity": 0.2,
        },
        {
            "fork_id": "fork_0001",
            "timestamp_start": 3.0,
            "timestamp_end": 4.0,
            "category": "strategic",
            "context_summary": "test2",
            "options": [{"label": "attack", "probability": 0.6}, {"label": "flee", "probability": 0.4}],
            "selected_option": "attack",
            "confidence": 0.75,
            "ambiguity": 0.3,
        },
    ]
    graph = CausalGraphBuilder().build(raw, video_duration=10.0)
    assert len(graph.nodes) == 2
    assert graph.narrative_arc


def test_counterfactual_engine():
    from choice_sphere.data.schemas import ChoiceFork, ForkOption, DecisionGraph

    fork = ChoiceFork(
        fork_id="fork_0000",
        timestamp_start=1.0,
        timestamp_end=2.0,
        category=ChoiceCategory.MORAL,
        context_summary="moral choice",
        options=[
            ForkOption(label="help", probability=0.6),
            ForkOption(label="abandon", probability=0.4),
        ],
        selected_option="help",
        confidence=0.8,
    )
    graph = DecisionGraph(nodes=[fork], edges=[])
    branches = CounterfactualEngine().generate(graph, [fork])
    assert len(branches) >= 1
    assert branches[0].alternative_option == "abandon"
