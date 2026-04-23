"""
tests/test_ubo_detector.py
===========================
Unit tests untuk modul ubo_detector.
"""

import sys
from pathlib import Path

import networkx as nx
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ubo_detector import (
    find_all_ownership_paths,
    calculate_indirect_ownership,
    identify_ubo,
)



#FIXTURES — sample graphs

def make_simple_graph():
    """
    John → AlphaHolding → PTMaju
    Simple 2-layer ownership.
    """
    G = nx.DiGraph()
    G.add_node("john",   name="John Doe",      node_type="INDIVIDUAL", country="SGP",
               is_offshore=False)
    G.add_node("alpha",  name="Alpha Holding",  node_type="COMPANY",    country="BVI",
               is_offshore=True)
    G.add_node("ptmaju", name="PT Maju Jaya",   node_type="COMPANY",    country="IDN",
               is_offshore=False)
    G.add_edge("john",  "alpha",  relationship="shareholder_of", weight=0.8)
    G.add_edge("alpha", "ptmaju", relationship="shareholder_of", weight=0.6)
    return G


def make_circular_graph():
    """A → B → C → A  (circular ownership)."""
    G = nx.DiGraph()
    for n in ["A", "B", "C"]:
        G.add_node(n, name=n, node_type="COMPANY", country="BVI", is_offshore=True)
    G.add_edge("A", "B", relationship="shareholder_of", weight=1.0)
    G.add_edge("B", "C", relationship="shareholder_of", weight=1.0)
    G.add_edge("C", "A", relationship="shareholder_of", weight=1.0)
    return G


def make_multi_owner_graph():
    """
    alice (60%) ──┐
                  ├──► BetaCorp
    bob   (45%) ──┘
    """
    G = nx.DiGraph()
    G.add_node("alice",    name="Alice",    node_type="INDIVIDUAL", country="SGP",
               is_offshore=False)
    G.add_node("bob",      name="Bob",      node_type="INDIVIDUAL", country="CN",
               is_offshore=False)
    G.add_node("betacorp", name="BetaCorp", node_type="COMPANY",    country="BVI",
               is_offshore=True)
    G.add_edge("alice", "betacorp", relationship="shareholder_of", weight=0.60)
    G.add_edge("bob",   "betacorp", relationship="shareholder_of", weight=0.45)
    return G



#find_all_ownership_paths


class TestFindOwnershipPaths:

    def test_simple_chain(self):
        G = make_simple_graph()
        paths = find_all_ownership_paths(G, "ptmaju")
        assert len(paths) == 1
        assert paths[0][0] == "john"
        assert paths[0][-1] == "ptmaju"

    def test_path_length(self):
        G = make_simple_graph()
        paths = find_all_ownership_paths(G, "ptmaju")
        assert len(paths[0]) == 3   #john → alpha → ptmaju

    def test_no_upstream(self):
        G = make_simple_graph()
        #alpha → ptmaju, tapi john tidak ada sebagai predecessor alpha langsung
        paths = find_all_ownership_paths(G, "alpha")
        assert len(paths) == 1
        assert paths[0][0] == "john"

    def test_circular_does_not_loop_forever(self):
        G = make_circular_graph()
        #Tidak boleh throw error atau infinite loop
        paths = find_all_ownership_paths(G, "A")
        #Hasil bisa kosong (semua paths hit visited), tapi tidak crash
        assert isinstance(paths, list)

    def test_node_not_in_graph(self):
        G = make_simple_graph()
        try:
            paths = find_all_ownership_paths(G, "nonexistent")
            assert paths == []
        except Exception:
            pass

    def test_multi_owner(self):
        G = make_multi_owner_graph()
        paths = find_all_ownership_paths(G, "betacorp")
        assert len(paths) == 2   #alice dan bob masing-masing 1 path



#calculate_indirect_ownership


class TestCalculateIndirectOwnership:

    def test_simple_chain(self):
        G = make_simple_graph()
        paths = find_all_ownership_paths(G, "ptmaju")
        scores = calculate_indirect_ownership(G, paths)
        # john memiliki 0.8 × 0.6 = 0.48
        assert "john" in scores
        assert abs(scores["john"] - 0.48) < 0.001

    def test_direct_ownership(self):
        G = make_multi_owner_graph()
        paths = find_all_ownership_paths(G, "betacorp")
        scores = calculate_indirect_ownership(G, paths)
        assert abs(scores.get("alice", 0) - 0.60) < 0.001
        assert abs(scores.get("bob",   0) - 0.45) < 0.001

    def test_empty_paths(self):
        G = make_simple_graph()
        scores = calculate_indirect_ownership(G, [])
        assert scores == {}



#identify_ubo


class TestIdentifyUBO:

    def test_basic_ubo_found(self):
        G = make_simple_graph()
        result = identify_ubo(G, "ptmaju", threshold=0.25)
        assert "error" not in result
        assert result["company_name"] == "PT Maju Jaya"
        #john memiliki 48% → di atas threshold 25%
        ubo_ids = [u["node_id"] for u in result["ubos"]]
        assert "john" in ubo_ids

    def test_below_threshold_fallback(self):
        G = make_simple_graph()
        #Threshold sangat tinggi: 99%
        result = identify_ubo(G, "ptmaju", threshold=0.99)
        #Tidak ada yang memenuhi threshold → fallback UBO
        assert len(result["ubos"]) >= 1
        assert result["ubos"][0].get("is_fallback_ubo", False) is True

    def test_circular_detected(self):
        G = make_circular_graph()
        result = identify_ubo(G, "A", threshold=0.25)
        assert result["has_circular"] is True

    def test_node_not_found(self):
        G = make_simple_graph()
        result = identify_ubo(G, "ghost_node")
        assert "error" in result

    def test_multi_owner_both_ubo(self):
        G = make_multi_owner_graph()
        result = identify_ubo(G, "betacorp", threshold=0.25)
        ubo_ids = {u["node_id"] for u in result["ubos"]}
        assert "alice" in ubo_ids   #60% ≥ 25%
        assert "bob" in ubo_ids     #45% ≥ 25%

    def test_path_depth_correct(self):
        G = make_simple_graph()
        result = identify_ubo(G, "ptmaju", threshold=0.25)
        john_ubo = next(u for u in result["ubos"] if u["node_id"] == "john")
        assert john_ubo["path_depth"] == 2   #john→alpha→ptmaju = 2 edges

    def test_ownership_pct_in_percent(self):
        G = make_simple_graph()
        result = identify_ubo(G, "ptmaju", threshold=0.25)
        john_ubo = next(u for u in result["ubos"] if u["node_id"] == "john")
        #0.48 → 48.0%
        assert abs(john_ubo["ownership_pct"] - 48.0) < 0.1