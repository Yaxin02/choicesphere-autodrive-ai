"""Counterfactual reasoning engine for alternative choice paths."""

from __future__ import annotations

from typing import List

from choice_sphere.data.schemas import (
    ChoiceCategory,
    ChoiceFork,
    CounterfactualBranch,
    DecisionGraph,
)


class CounterfactualEngine:
    """
    Generates what-if branches for each detected fork.

    Goes beyond LocateAnything (spatial grounding) into narrative counterfactuals:
    "What if the actor chose X instead of Y at t=12.3s?"
    """

    def __init__(self, max_branches_per_fork: int = 2):
        self.max_branches_per_fork = max_branches_per_fork

    def generate(
        self, graph: DecisionGraph, forks: List[ChoiceFork]
    ) -> List[CounterfactualBranch]:
        branches: List[CounterfactualBranch] = []

        for fork in forks:
            alternatives = [
                o for o in fork.options
                if o.label != fork.selected_option and o.probability > 0.05
            ]
            alternatives.sort(key=lambda o: o.probability, reverse=True)

            for alt in alternatives[: self.max_branches_per_fork]:
                outcome, prob, risk = self._predict_outcome(fork, alt.label, graph)
                branches.append(
                    CounterfactualBranch(
                        fork_id=fork.fork_id,
                        alternative_option=alt.label,
                        predicted_outcome=outcome,
                        outcome_probability=prob,
                        narrative_delta=self._narrative_delta(fork, alt.label),
                        risk_score=risk,
                    )
                )

        return branches

    def _predict_outcome(
        self, fork: ChoiceFork, alternative: str, graph: DecisionGraph
    ) -> tuple[str, float, float]:
        templates = {
            ChoiceCategory.MORAL: {
                "help": ("Positive social outcome, delayed progress", 0.72, 0.25),
                "abandon": ("Faster exit, potential regret or backlash", 0.58, 0.65),
                "intervene": ("Mixed outcome, high visibility", 0.55, 0.45),
                "observe": ("Information gained, no immediate change", 0.80, 0.15),
            },
            ChoiceCategory.STRATEGIC: {
                "attack": ("Immediate confrontation, uncertain victory", 0.45, 0.85),
                "defend": ("Stable position, resource drain", 0.65, 0.40),
                "flee": ("Survival likely, opportunity cost", 0.75, 0.30),
                "negotiate": ("Diplomatic resolution possible", 0.60, 0.35),
            },
            ChoiceCategory.NAVIGATION: {
                "turn_left": ("Alternative environment discovered", 0.70, 0.20),
                "turn_right": ("Shortcut or hazard depending on context", 0.55, 0.40),
                "go_forward": ("Linear progression continues", 0.85, 0.15),
                "go_back": ("Retreat to prior state", 0.75, 0.20),
            },
            ChoiceCategory.ECONOMIC: {
                "buy": ("Resource spent, capability gained", 0.68, 0.35),
                "skip": ("Resources preserved, opportunity missed", 0.72, 0.25),
                "invest": ("Long-term gain, short-term cost", 0.55, 0.50),
                "save": ("Safety buffer maintained", 0.80, 0.15),
            },
        }

        cat_templates = templates.get(fork.category, {})
        if alternative in cat_templates:
            return cat_templates[alternative]

        downstream = len([e for e in graph.edges if e[0] == fork.fork_id])
        prob = 0.5 + 0.1 * downstream
        return (
            f"Alternative '{alternative}' would alter {downstream} downstream decision(s)",
            min(prob, 0.9),
            0.4,
        )

    @staticmethod
    def _narrative_delta(fork: ChoiceFork, alternative: str) -> str:
        selected = fork.selected_option.replace("_", " ")
        alt = alternative.replace("_", " ")
        return (
            f"At {fork.timestamp_start:.1f}s, instead of '{selected}', "
            f"choosing '{alt}' would branch the narrative differently"
        )
