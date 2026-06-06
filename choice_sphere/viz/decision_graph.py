"""Visualize decision DAG."""

from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx

from choice_sphere.data.schemas import DecisionGraph


def render_decision_graph(graph: DecisionGraph, output_path: str) -> None:
    g = nx.DiGraph()
    labels = {}

    for node in graph.nodes:
        g.add_node(node.fork_id)
        labels[node.fork_id] = (
            f"{node.fork_id}\n{node.category.value}\n"
            f"{node.selected_option}\n{node.timestamp_start:.1f}s"
        )

    g.add_edges_from(graph.edges)

    fig, ax = plt.subplots(figsize=(14, 8))
    pos = nx.spring_layout(g, seed=42, k=2.0)

    colors = []
    for nid in g.nodes:
        node = next(n for n in graph.nodes if n.fork_id == nid)
        colors.append(plt.cm.viridis(node.confidence))

    nx.draw_networkx_nodes(g, pos, node_color=colors, node_size=2200, ax=ax, alpha=0.9)
    nx.draw_networkx_edges(g, pos, edge_color="#555", arrows=True, arrowsize=20, ax=ax)
    nx.draw_networkx_labels(g, pos, labels, font_size=7, ax=ax)

    ax.set_title("ChoiceSphere — Decision Causal Graph", fontsize=14, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
