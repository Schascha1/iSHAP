"""Regression tests for IShapExplainer._find_partition_greedy.

Covers https://github.com/Schascha1/iSHAP/issues/1: after a coalition merge,
the interaction-graph edge check must use feature IDs, not partition
positions.
"""
import numpy as np
import pytest
import networkx as nx

import ishap.explainer as explainer_module
from ishap.explainer import IShapExplainer


class RecordingGraph(nx.Graph):
    """NetworkX graph that records every edge lookup."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lookups = []

    def has_edge(self, u, v):
        self.lookups.append((u, v))
        return super().has_edge(u, v)


def _make_explainer():
    """Build an IShapExplainer without running __init__ (no real model needed)."""
    explainer = IShapExplainer.__new__(IShapExplainer)
    explainer.average_prediction = 0.0
    explainer.background_data = np.zeros((1, 4))
    explainer.model = None
    explainer.is_classification = False
    explainer._predict = lambda data: np.zeros(len(data))
    return explainer


@pytest.fixture
def patched_value_functions(monkeypatch):
    # (2, 3) is deliberately negative so that, after (0, 1) merges first,
    # merging (2, 3) is the only remaining improving move. With the bug,
    # the (2, 3) edge is never checked and the invalid (0, 1, 2) coalition
    # is merged instead.
    coalition_values = {
        (0,): 0.0,
        (1,): 0.0,
        (2,): 0.0,
        (3,): 0.0,
        (0, 1): 1.0,
        (2, 3): -1.5,
    }

    def fake_compute_value_function(coal, *args, **kwargs):
        return coalition_values.get(tuple(sorted(coal)), 0.0)

    def fake_get_coalition_samples(coal, *args, **kwargs):
        return np.zeros((1, 4))

    monkeypatch.setattr(explainer_module, "compute_value_function", fake_compute_value_function)
    monkeypatch.setattr(explainer_module, "get_coalition_samples", fake_get_coalition_samples)


def test_greedy_partition_uses_feature_ids_for_edge_checks(patched_value_functions):
    """Graph has edges (0,1) and (2,3); expected partition is [(0,1),(2,3)].

    Before the fix, partition positions were used as feature IDs, which
    produced the invalid coalition (0, 1, 2) and never checked the real
    edge (2, 3) after the first merge.
    """
    G = RecordingGraph([(0, 1), (2, 3)])
    explainer = _make_explainer()

    result = explainer._find_partition_greedy(
        G,
        np.zeros(4),
        sampling_method="marginal",
        n_samples=1,
        max_size=4,
        lambd=0.0,
    )

    # The only valid merges are along real feature-ID edges.
    assert result == [(0, 1), (2, 3)]

    # The real edge (2, 3) between the two remaining singletons must be
    # checked after the first merge (previously only partition positions
    # like (1, 2) were checked).
    assert (2, 3) in [tuple(sorted(e)) for e in G.lookups]


def test_greedy_partition_no_graph_merges_anything(patched_value_functions):
    """With G=None all merges remain allowed (unchanged behavior)."""
    explainer = _make_explainer()

    result = explainer._find_partition_greedy(
        None,
        np.zeros(4),
        sampling_method="marginal",
        n_samples=1,
        max_size=4,
        lambd=0.0,
    )

    # Without a graph the edge check is skipped entirely; the result must
    # still be a valid partition covering every feature exactly once.
    assert sorted(f for coal in result for f in coal) == [0, 1, 2, 3]
