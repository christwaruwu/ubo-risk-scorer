"""
ubo_detector.py
===============
Algoritma deteksi UBO (Ultimate Beneficial Owner) berbasis graph traversal.

Metode:
  - DFS untuk menemukan semua path kepemilikan dari root ke target company
  - Indirect ownership = product of edge weights sepanjang path
  - Threshold default = 25% (sesuai regulasi EU AMLD5 / POJK Indonesia)
"""

import logging
from collections import defaultdict

import networkx as nx
import pandas as pd

logger = logging.getLogger(__name__)

# Relasi yang dianggap sebagai "kepemilikan"
OWNERSHIP_RELS = {
    "shareholder_of",
    "IS_SHAREHOLDER_OF",
    "officer_of",
    "IS_OFFICER_OF",
}


# ──────────────────────────────────────────────
# PATH FINDING
# ──────────────────────────────────────────────

def find_all_ownership_paths(
    G: nx.DiGraph,
    target_company: str,
    ownership_rels: set = None,
    max_depth: int = 10,
) -> list:
    """
    Temukan semua path dari root owners ke target_company menggunakan DFS.

    DFS berjalan *mundur* dari target ke atas (ke predecessor).
    Stop ketika tidak ada lagi predecessor dengan ownership edge.

    Parameters
    ----------
    G              : Knowledge graph
    target_company : node_id perusahaan yang dicari UBO-nya
    ownership_rels : set tipe relasi yang dianggap kepemilikan
    max_depth      : batas kedalaman DFS untuk mencegah infinite loop

    Returns
    -------
    list of paths, setiap path = [root_owner, ..., target_company]
    """
    if ownership_rels is None:
        ownership_rels = OWNERSHIP_RELS

    all_paths = []

    def _dfs(current: str, path: list, visited: set, depth: int):
        if depth > max_depth:
            return
        if current in visited:
            return  # Cycle detected — stop

        visited = visited | {current}
        path = path + [current]

        # Cari predecessor via ownership edges
        predecessors = [
            pred for pred in G.predecessors(current)
            if G.edges[pred, current].get("relationship", "") in ownership_rels
        ]

        if not predecessors:
            # Root node — simpan path jika lebih dari 1 node
            if len(path) > 1:
                all_paths.append(list(reversed(path)))
        else:
            for pred in predecessors:
                _dfs(pred, path, visited, depth + 1)

    _dfs(target_company, [], set(), 0)
    return all_paths


# ──────────────────────────────────────────────
# INDIRECT OWNERSHIP CALCULATION
# ──────────────────────────────────────────────

def calculate_indirect_ownership(
    G: nx.DiGraph,
    paths: list,
) -> dict:
    """
    Hitung indirect ownership untuk setiap root owner.

    Formula:
      indirect_ownership(owner → company) = Π weight(edge_i) for all edges in path

    Jika ada multiple paths dari owner yang sama, ambil nilai MAXIMUM.

    Returns
    -------
    dict: {owner_node_id: ownership_fraction (0.0 – 1.0)}
    """
    owner_scores = defaultdict(float)

    for path in paths:
        if len(path) < 2:
            continue

        root_owner = path[0]

        path_weight = 1.0
        for i in range(len(path) - 1):
            edge_data = G.edges.get((path[i], path[i + 1]), {})
            w = float(edge_data.get("weight", 1.0))
            path_weight *= w

        # MAX aggregation untuk multiple paths
        owner_scores[root_owner] = max(owner_scores[root_owner], path_weight)

    return dict(owner_scores)


# ──────────────────────────────────────────────
# MAIN UBO IDENTIFIER
# ──────────────────────────────────────────────

def identify_ubo(
    G: nx.DiGraph,
    company_node_id: str,
    threshold: float = 0.25,
) -> dict:
    """
    Identifikasi UBO dari sebuah perusahaan.

    Parameters
    ----------
    G               : Knowledge graph
    company_node_id : node_id perusahaan target
    threshold       : minimum indirect ownership untuk dianggap UBO (default 25%)

    Returns
    -------
    dict dengan keys:
      company_id, company_name,
      ubos            : list of UBO info dicts
      all_owners      : semua pemilik termasuk < threshold
      ownership_chains: semua path yang ditemukan
      has_circular    : bool
      total_paths     : int
    """
    if company_node_id not in G:
        return {"error": f"Node {company_node_id} tidak ditemukan dalam graph."}

    # Cek circular ownership
    has_circular = False
    try:
        nx.find_cycle(G, company_node_id)
        has_circular = True
    except nx.NetworkXNoCycle:
        pass

    # Temukan semua path kepemilikan
    paths = find_all_ownership_paths(G, company_node_id)

    # Hitung indirect ownership
    ownership_scores = calculate_indirect_ownership(G, paths)

    # Klasifikasi UBO vs owner biasa
    ubos = []
    all_owners = []

    for owner_id, score in ownership_scores.items():
        attrs = G.nodes.get(owner_id, {})

        # Hitung path depth minimum untuk owner ini
        owner_paths = [p for p in paths if len(p) > 0 and p[0] == owner_id]
        min_depth = min((len(p) - 1 for p in owner_paths), default=0)

        info = {
            "node_id":      owner_id,
            "name":         attrs.get("name", "Unknown"),
            "node_type":    attrs.get("node_type", "UNKNOWN"),
            "country":      attrs.get("country", "Unknown"),
            "ownership_pct": round(score * 100, 2),
            "path_depth":   min_depth,
            "is_sanctioned": attrs.get("node_type") == "SANCTIONED_ENTITY"
                             or bool(attrs.get("status") == "SANCTIONED"),
            "is_offshore":  bool(attrs.get("is_offshore", False)),
        }

        all_owners.append(info)
        if score >= threshold:
            ubos.append(info)

    # Fallback: jika tidak ada yang memenuhi threshold, ambil pemilik terbesar
    if not ubos and all_owners:
        best = max(all_owners, key=lambda x: x["ownership_pct"])
        best["is_fallback_ubo"] = True
        ubos = [best]

    company_attrs = G.nodes.get(company_node_id, {})

    return {
        "company_id":      company_node_id,
        "company_name":    company_attrs.get("name", company_node_id),
        "ubos":            ubos,
        "all_owners":      all_owners,
        "ownership_chains": paths,
        "has_circular":    has_circular,
        "total_paths":     len(paths),
    }


# ──────────────────────────────────────────────
# BATCH UBO DETECTION
# ──────────────────────────────────────────────

def run_ubo_detection_all(
    G: nx.DiGraph,
    nodes_df: pd.DataFrame,
    threshold: float = 0.25,
) -> pd.DataFrame:
    """
    Jalankan UBO detection untuk semua perusahaan dalam nodes_df.

    Returns
    -------
    pd.DataFrame dengan satu baris per (company, UBO) pair.
    """
    company_types = {"COMPANY", "SANCTIONED_ENTITY"}
    companies = nodes_df[nodes_df["node_type"].isin(company_types)]

    results = []
    total = len(companies)

    for i, (_, row) in enumerate(companies.iterrows(), 1):
        company_id = str(row["node_id"])

        if i % 100 == 0 or i == total:
            logger.info(f"  UBO detection: {i}/{total} companies processed")

        result = identify_ubo(G, company_id, threshold=threshold)

        if "error" in result:
            continue

        for ubo in result.get("ubos", []):
            results.append(
                {
                    "company_id":     result["company_id"],
                    "company_name":   result["company_name"],
                    "ubo_id":         ubo["node_id"],
                    "ubo_name":       ubo["name"],
                    "ubo_type":       ubo["node_type"],
                    "ubo_country":    ubo["country"],
                    "ownership_pct":  ubo["ownership_pct"],
                    "path_depth":     ubo["path_depth"],
                    "is_sanctioned":  ubo["is_sanctioned"],
                    "is_offshore":    ubo["is_offshore"],
                    "has_circular":   result["has_circular"],
                }
            )

    df = pd.DataFrame(results)
    logger.info(f"UBO detection complete: {len(df):,} UBO relationships found")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from graph_builder import load_graph_from_csv

    G = load_graph_from_csv(
        "../../data/processed/processed_nodes.csv",
        "../../data/processed/processed_edges.csv",
    )

    nodes_df = pd.read_csv("../../data/processed/processed_nodes.csv")
    ubo_df = run_ubo_detection_all(G, nodes_df)
    ubo_df.to_csv("../../data/processed/ubo_detection_results.csv", index=False)
    print(f"\nSaved ubo_detection_results.csv: {len(ubo_df)} rows")
    print(ubo_df.head())