"""
risk_scorer.py
==============
Weighted risk scoring model berbasis 7 fitur graph + atribut.

Risk Score = Σ (weight_i × feature_i) × 100
Range: 0 – 100
Labels: LOW | MEDIUM | HIGH | CRITICAL
"""

import logging
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# RISK CONSTANTS
# ──────────────────────────────────────────────

OFFSHORE_JURISDICTIONS = {
    "BVI", "VGB", "CYM", "KY", "BMU", "BM",
    "PAN", "PA", "BHS", "BS", "LIE", "LI",
    "MCO", "MC", "WSM", "WS", "SAM", "MHL",
    "NRU", "VUT", "ANT", "AW", "SC", "MU",
    "GGY", "JEY", "IMN",
}

HIGH_RISK_COUNTRIES = {
    "IR", "KP", "MM",                                  # FATF blacklist
    "NG", "PH", "PK", "ZA", "VN", "MN", "YE",
    "SO", "SY", "KG", "LA", "ML", "MZ", "NA",
    "NI", "TZ", "UG", "CN", "KH",                      # Greylist + high fraud
}

# Weights — harus sum = 1.0
RISK_WEIGHTS = {
    "ubo_sanctioned":       0.35,   # UBO ada di sanctions list
    "has_circular":         0.20,   # Circular ownership
    "is_offshore":          0.15,   # Yurisdiksi offshore/tax haven
    "depth_of_chain":       0.12,   # Kedalaman rantai kepemilikan
    "is_high_risk_country": 0.10,   # Negara risiko tinggi (FATF)
    "degree_centrality":    0.05,   # Hub indicator
    "sanctions_name_match": 0.03,   # Fuzzy match dengan nama di sanctions list
}

assert abs(sum(RISK_WEIGHTS.values()) - 1.0) < 0.001, \
    "RISK_WEIGHTS harus sum = 1.0"

# Threshold label
RISK_THRESHOLDS = {
    "CRITICAL": 70,
    "HIGH":     50,
    "MEDIUM":   30,
    "LOW":       0,
}


# ──────────────────────────────────────────────
# FEATURE COMPUTATION
# ──────────────────────────────────────────────

def compute_centrality(G: nx.DiGraph) -> dict:
    """Pre-compute degree centrality untuk seluruh graph (sekali saja)."""
    return nx.degree_centrality(G)


def _feature_depth(ubo_result: dict) -> float:
    """F1: Kedalaman rantai kepemilikan, dinormalisasi ke 0-1 (cap 10 lapisan)."""
    if not ubo_result or not ubo_result.get("ubos"):
        return 0.0
    max_depth = max(u.get("path_depth", 0) for u in ubo_result["ubos"])
    return min(max_depth / 10.0, 1.0)


def _feature_offshore(node_attrs: dict, ubo_result: dict) -> float:
    """F2: Apakah node atau UBO-nya berada di offshore jurisdiction."""
    country = str(node_attrs.get("country", "") or "").upper()
    extra   = str(node_attrs.get("extra_country", "") or "").upper()

    if country in OFFSHORE_JURISDICTIONS or extra in OFFSHORE_JURISDICTIONS:
        return 1.0

    if ubo_result:
        for u in ubo_result.get("ubos", []):
            if str(u.get("country", "")).upper() in OFFSHORE_JURISDICTIONS:
                return 1.0
    return 0.0


def _feature_circular(ubo_result: dict) -> float:
    """F3: Circular ownership detected."""
    if not ubo_result:
        return 0.0
    return float(ubo_result.get("has_circular", False))


def _feature_high_risk_country(node_attrs: dict, ubo_result: dict) -> float:
    """F4: Node atau UBO berada di negara high-risk (FATF)."""
    country = str(node_attrs.get("country", "") or "").upper()
    score = 1.0 if country in HIGH_RISK_COUNTRIES else 0.0

    if ubo_result and not score:
        for u in ubo_result.get("ubos", []):
            if str(u.get("country", "")).upper() in HIGH_RISK_COUNTRIES:
                score = max(score, 0.7)   # Partial: UBO high-risk tapi company tidak
    return score


def _feature_ubo_sanctioned(node_attrs: dict, ubo_result: dict) -> float:
    """F5: Node itu sendiri atau UBO-nya ada di sanctions list."""
    if node_attrs.get("node_type") == "SANCTIONED_ENTITY":
        return 1.0
    if node_attrs.get("status") == "SANCTIONED":
        return 1.0
    if ubo_result:
        for u in ubo_result.get("ubos", []):
            if u.get("is_sanctioned", False):
                return 1.0
    return 0.0


def _feature_degree_centrality(node_id: str, centrality: dict) -> float:
    """F6: Degree centrality (sudah 0-1 dari NetworkX)."""
    return float(centrality.get(node_id, 0.0))


def _feature_name_match(node_name: str, sanctions_names: list) -> float:
    """F7: Fuzzy match nama dengan sanctions list."""
    if not node_name or not sanctions_names:
        return 0.0
    try:
        from fuzzywuzzy import fuzz, process
        match, score = process.extractOne(
            node_name, sanctions_names[:500],
            scorer=fuzz.token_sort_ratio
        )
        return score / 100.0 if score > 70 else 0.0
    except ImportError:
        return 0.0


# ──────────────────────────────────────────────
# RISK SCORE CALCULATION
# ──────────────────────────────────────────────

def compute_risk_features(
    G: nx.DiGraph,
    node_id: str,
    ubo_result: dict,
    sanctions_names: list,
    centrality: dict,
) -> dict:
    """
    Hitung semua 7 fitur risiko untuk satu node.

    Returns dict berisi nilai fitur (0-1) dan metadata node.
    """
    attrs = G.nodes.get(node_id, {})
    name_norm = str(attrs.get("name_normalized", attrs.get("name", "")) or "")

    return {
        "node_id":        node_id,
        "name":           attrs.get("name", ""),
        "node_type":      attrs.get("node_type", "UNKNOWN"),
        "country":        attrs.get("country", ""),
        "f1_depth":       _feature_depth(ubo_result),
        "f2_offshore":    _feature_offshore(attrs, ubo_result),
        "f3_circular":    _feature_circular(ubo_result),
        "f4_high_risk":   _feature_high_risk_country(attrs, ubo_result),
        "f5_sanctioned":  _feature_ubo_sanctioned(attrs, ubo_result),
        "f6_centrality":  _feature_degree_centrality(node_id, centrality),
        "f7_name_match":  _feature_name_match(name_norm, sanctions_names),
    }


def compute_risk_score(features: dict) -> float:
    """
    Hitung composite risk score dari fitur-fitur.

    Formula: RiskScore = Σ (weight_i × feature_i) × 100
    Range  : 0 – 100
    """
    raw = (
        RISK_WEIGHTS["ubo_sanctioned"]       * features["f5_sanctioned"] +
        RISK_WEIGHTS["has_circular"]         * features["f3_circular"] +
        RISK_WEIGHTS["is_offshore"]          * features["f2_offshore"] +
        RISK_WEIGHTS["depth_of_chain"]       * features["f1_depth"] +
        RISK_WEIGHTS["is_high_risk_country"] * features["f4_high_risk"] +
        RISK_WEIGHTS["degree_centrality"]    * features["f6_centrality"] +
        RISK_WEIGHTS["sanctions_name_match"] * features["f7_name_match"]
    )
    return round(raw * 100, 2)


def risk_label(score: float) -> str:
    """Map score 0-100 ke label kategoris."""
    if score >= RISK_THRESHOLDS["CRITICAL"]:
        return "CRITICAL"
    elif score >= RISK_THRESHOLDS["HIGH"]:
        return "HIGH"
    elif score >= RISK_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    else:
        return "LOW"


# ──────────────────────────────────────────────
# BATCH RISK SCORING PIPELINE
# ──────────────────────────────────────────────

def run_risk_scoring_pipeline(
    G: nx.DiGraph,
    nodes_df: pd.DataFrame,
    ubo_df: pd.DataFrame,
    targets_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Jalankan risk scoring untuk semua entitas (company + sanctioned).

    Parameters
    ----------
    G         : Knowledge graph
    nodes_df  : Master node list (dari preprocessing)
    ubo_df    : Hasil UBO detection (dari ubo_detector)
    targets_df: Sanctions dataset (untuk fuzzy name matching)

    Returns
    -------
    pd.DataFrame sorted by risk_score descending.
    """
    logger.info("=== RISK SCORING PIPELINE START ===")

    # Persiapan
    sanctions_names = (
        targets_df["name_normalized"].dropna().tolist()
        if "name_normalized" in targets_df.columns
        else targets_df["name"].apply(lambda x: str(x).upper()).tolist()
    )

    logger.info("Computing centrality measures...")
    centrality = compute_centrality(G)

    company_types = {"COMPANY", "SANCTIONED_ENTITY"}
    companies = nodes_df[nodes_df["node_type"].isin(company_types)]

    all_records = []
    total = len(companies)

    for i, (_, row) in enumerate(companies.iterrows(), 1):
        node_id = str(row["node_id"])

        if i % 200 == 0 or i == total:
            logger.info(f"  Risk scoring: {i}/{total}")

        # Ambil UBO result untuk company ini
        ubo_rows = ubo_df[ubo_df["company_id"] == node_id] if len(ubo_df) > 0 else pd.DataFrame()

        ubo_result = {
            "has_circular": bool(ubo_rows["has_circular"].any()) if len(ubo_rows) > 0 else False,
            "ubos": [
                {
                    "path_depth":   r.get("path_depth", 0),
                    "is_sanctioned": r.get("is_sanctioned", False),
                    "country":      r.get("ubo_country", ""),
                    "is_offshore":  r.get("is_offshore", False),
                }
                for r in ubo_rows.to_dict("records")
            ]
        }

        features = compute_risk_features(
            G, node_id, ubo_result, sanctions_names, centrality
        )

        score = compute_risk_score(features)
        label = risk_label(score)

        all_records.append({**features, "risk_score": score, "risk_label": label})

    risk_df = pd.DataFrame(all_records)
    risk_df = risk_df.sort_values("risk_score", ascending=False).reset_index(drop=True)

    logger.info(f"Risk scoring complete: {len(risk_df):,} entities scored")
    logger.info(f"  Distribution:\n{risk_df['risk_label'].value_counts().to_string()}")
    logger.info("=== RISK SCORING PIPELINE DONE ===")

    return risk_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from graph_builder import load_graph_from_csv

    G = load_graph_from_csv(
        "../../data/processed/processed_nodes.csv",
        "../../data/processed/processed_edges.csv",
    )
    nodes_df  = pd.read_csv("../../data/processed/processed_nodes.csv")
    ubo_df    = pd.read_csv("../../data/processed/ubo_detection_results.csv")
    targets   = pd.read_csv("../../data/raw/targets_simple.csv")
    targets["name_normalized"] = targets["name"].str.upper().str.strip()

    risk_df = run_risk_scoring_pipeline(G, nodes_df, ubo_df, targets)
    risk_df.to_csv("../../data/processed/risk_scores.csv", index=False)
    print(f"\nSaved risk_scores.csv: {len(risk_df)} rows")
    print(risk_df[["name", "risk_score", "risk_label"]].head(10).to_string())