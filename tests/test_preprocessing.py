"""
tests/test_preprocessing.py
============================
Unit tests untuk modul preprocessing.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preprocessing import (
    normalize_entity_name,
    parse_sanctions,
    flag_offshore,
    flag_high_risk_country,
    build_master_nodes,
    build_master_edges,
)


#normalize_entity_name

class TestNormalizeEntityName:

    def test_basic_uppercase(self):
        assert normalize_entity_name("tiansheng") == "TIANSHENG"

    def test_strips_legal_suffixes(self):
        result = normalize_entity_name("Acme Corporation Ltd.")
        assert "ACME" in result
        assert "LTD" not in result
        assert "CORPORATION" not in result

    def test_removes_accents(self):
        result = normalize_entity_name("NÉSTOR ALFREDO DOMÍNGUEZ")
        assert "É" not in result
        assert "Í" not in result
        assert "NESTOR" in result

    def test_handles_none(self):
        assert normalize_entity_name(None) == ""

    def test_handles_nan(self):
        import numpy as np
        assert normalize_entity_name(np.nan) == ""

    def test_normalizes_whitespace(self):
        result = normalize_entity_name("  ACME   CORP  ")
        assert result == "ACME"  # CORP stripped as suffix



#parse_sanctions


class TestParseSanctions:

    def test_parse_full_string(self):
        s = "Cross Debarment: ADB - 2022-06-13 - 2999-12-31"
        result = parse_sanctions(s)
        assert result["program"] == "Cross Debarment: ADB"
        assert result["start_date"] == "2022-06-13"
        assert result["end_date"] == "2999-12-31"
        assert result["is_permanent"] is True

    def test_parse_non_permanent(self):
        s = "Debarment - 2020-01-01 - 2025-01-01"
        result = parse_sanctions(s)
        assert result["is_permanent"] is False

    def test_parse_nan(self):
        import numpy as np
        result = parse_sanctions(np.nan)
        assert result["program"] is None
        assert result["is_permanent"] is False

    def test_parse_partial_string(self):
        s = "Debarment"
        result = parse_sanctions(s)
        assert result["program"] == "Debarment"
        assert result["start_date"] is None



#flag_offshore / flag_high_risk


class TestRiskFlags:

    def test_offshore_bvi(self):
        assert flag_offshore("BVI") is True

    def test_offshore_samoa(self):
        assert flag_offshore("SAM") is True

    def test_not_offshore(self):
        assert flag_offshore("IDN") is False
        assert flag_offshore("USA") is False

    def test_high_risk_iran(self):
        assert flag_high_risk_country("IR") is True

    def test_high_risk_nigeria(self):
        assert flag_high_risk_country("NG") is True

    def test_not_high_risk(self):
        assert flag_high_risk_country("DE") is False
        assert flag_high_risk_country("JP") is False



#build_master_nodes


class TestBuildMasterNodes:

    def _sample_entities(self):
        return pd.DataFrame([
            {"node_id": 1, "name": "Shell Corp A", "jurisdiction": "SAM",
             "status": "Defaulted", "countries": "HKG", "sourceID": "Panama Papers"},
        ])

    def _sample_officers(self):
        return pd.DataFrame([
            {"node_id": 2, "name": "John Doe", "countries": "SGP", "sourceID": "Panama Papers"},
        ])

    def _sample_targets(self):
        return pd.DataFrame([
            {"id": "NK-001", "name": "Bad Corp", "countries": "cn",
             "dataset": "WorldBank", "sanctions": "Debarment - 2020-01-01 - 2025-01-01",
             "is_permanent_ban": False},
        ])

    def test_builds_correctly(self):
        empty = pd.DataFrame()
        nodes = build_master_nodes(
            self._sample_entities(),
            self._sample_officers(),
            empty, empty, empty,
            self._sample_targets(),
        )
        assert len(nodes) == 3   # 1 entity + 1 officer + 1 sanctioned
        types = set(nodes["node_type"].unique())
        assert "COMPANY" in types
        assert "INDIVIDUAL" in types
        assert "SANCTIONED_ENTITY" in types

    def test_node_id_is_string(self):
        empty = pd.DataFrame()
        nodes = build_master_nodes(
            self._sample_entities(), empty, empty, empty, empty, empty
        )
        assert str(nodes["node_id"].dtype) in ("object", "string", "str")  # fix Python 3.13

    def test_offshore_flag(self):
        empty = pd.DataFrame()
        nodes = build_master_nodes(
            self._sample_entities(), empty, empty, empty, empty, empty
        )
        # SAM = Samoa = offshore
        assert bool(nodes.iloc[0]["is_offshore"]) is True



#build_master_edges


class TestBuildMasterEdges:

    def _sample_rels(self):
        return pd.DataFrame([
            {"node_id_start": 10, "node_id_end": 20,
             "rel_type": "registered_address", "sourceID": "Panama Papers"},
        ])

    def test_builds_correctly(self):
        edges = build_master_edges(self._sample_rels())
        assert len(edges) == 1
        assert "source" in edges.columns
        assert "target" in edges.columns
        assert "relationship" in edges.columns

    def test_empty_input(self):
        edges = build_master_edges(pd.DataFrame())
        assert edges.empty

    def test_rel_label_mapped(self):
        edges = build_master_edges(self._sample_rels())
        assert edges.iloc[0]["rel_label"] == "HAS_ADDRESS"