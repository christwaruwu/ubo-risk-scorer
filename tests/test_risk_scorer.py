"""
tests/test_risk_scorer.py
==========================
Unit tests untuk modul risk_scorer.
"""

import sys
from pathlib import Path

import networkx as nx
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from risk_scorer import (
    compute_risk_score,
    risk_label,
    RISK_WEIGHTS,
)


class TestRiskWeights:
    def test_weights_sum_to_one(self):
        total = sum(RISK_WEIGHTS.values())
        assert abs(total - 1.0) < 0.001

    def test_ubo_sanctioned_highest_weight(self):
        max_weight = max(RISK_WEIGHTS.values())
        assert RISK_WEIGHTS["ubo_sanctioned"] == max_weight


class TestComputeRiskScore:

    def _features(self, **overrides):
        base = {
            "node_id": "x",
            "name": "Test Corp",
            "node_type": "COMPANY",
            "country": "SGP",
            "f1_depth": 0.0,
            "f2_offshore": 0.0,
            "f3_circular": 0.0,
            "f4_high_risk": 0.0,
            "f5_sanctioned": 0.0,
            "f6_centrality": 0.0,
            "f7_name_match": 0.0,
        }
        base.update(overrides)
        return base

    def test_zero_features_gives_zero(self):
        score = compute_risk_score(self._features())
        assert score == 0.0

    def test_all_features_one_gives_hundred(self):
        feats = self._features(
            f1_depth=1.0, f2_offshore=1.0, f3_circular=1.0,
            f4_high_risk=1.0, f5_sanctioned=1.0,
            f6_centrality=1.0, f7_name_match=1.0,
        )
        score = compute_risk_score(feats)
        assert abs(score - 100.0) < 0.01

    def test_only_sanctioned_gives_35(self):
        score = compute_risk_score(self._features(f5_sanctioned=1.0))
        assert abs(score - 35.0) < 0.01   # weight = 0.35

    def test_only_circular_gives_20(self):
        score = compute_risk_score(self._features(f3_circular=1.0))
        assert abs(score - 20.0) < 0.01   # weight = 0.20

    def test_score_in_range(self):
        import random
        for _ in range(50):
            feats = self._features(**{
                f"f{i}_{k}": random.random()
                for i, k in enumerate([
                    "depth", "offshore", "circular",
                    "high_risk", "sanctioned", "centrality", "name_match"
                ], 1)
            })
            score = compute_risk_score(feats)
            assert 0.0 <= score <= 100.0


class TestRiskLabel:

    def test_critical(self):
        assert risk_label(70) == "CRITICAL"
        assert risk_label(99) == "CRITICAL"

    def test_high(self):
        assert risk_label(50) == "HIGH"
        assert risk_label(69) == "HIGH"

    def test_medium(self):
        assert risk_label(30) == "MEDIUM"
        assert risk_label(49) == "MEDIUM"

    def test_low(self):
        assert risk_label(0)  == "LOW"
        assert risk_label(29) == "LOW"