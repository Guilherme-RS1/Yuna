"""Grafo completo da Yuna."""

from __future__ import annotations

from langgraph.graph import StateGraph

# The GraphState TypedDict is defined in yuna.core.schemas. Adjust import accordingly.
from yuna.core.schemas import GraphState
from yuna.brain.nodes.perceive import perceive
from yuna.brain.nodes.emotion import emotion
from yuna.brain.nodes.recall import recall
from yuna.brain.nodes.think import think
from yuna.brain.nodes.persist import persist
from yuna.brain.nodes.identity_update import identity_update


def build_graph() -> StateGraph:
    graph = StateGraph(GraphState)

    graph.add_node("PERCEIVE", perceive)  # type: ignore
    graph.add_node("EMOTION", emotion)  # type: ignore
    graph.add_node("RECALL", recall)  # type: ignore
    graph.add_node("THINK", think)  # type: ignore
    graph.add_node("PERSIST", persist)  # type: ignore
    graph.add_node("IDENTITY_UPDATE", identity_update)  # type: ignore

    graph.set_entry_point("PERCEIVE")
    graph.add_edge("PERCEIVE", "EMOTION")
    graph.add_edge("EMOTION", "RECALL")
    graph.add_edge("RECALL", "THINK")
    graph.add_edge("THINK", "PERSIST")
    graph.add_edge("PERSIST", "IDENTITY_UPDATE")
    graph.set_finish_point("IDENTITY_UPDATE")

    return graph


graph = build_graph()