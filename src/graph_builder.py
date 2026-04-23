"""
graph_builder.py
================
Membangun Knowledge Graph (NetworkX DiGraph) dari master node & edge list.
"""

import logging
from pathlib import Path

import networkx as nx
import pandas as pd

logger = logging.getLogger(__name__)


def build_knowledge_graph(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
) -> nx.DiGraph:
    """
    Bangun directed graph dari node list dan edge list.

    Setiap node menyimpan semua atribut dari nodes_df sebagai metadata.
    Setiap edge menyimpan: relationship, weight, source_data.

    Returns
    -------
    G : nx.DiGraph
    """
    G = nx.DiGraph()

    # ── Add nodes ──
    for _, row in nodes_df.iterrows():
        attrs = row.to_dict()
        node_id = str(attrs.pop("node_id"))
        # Bersihkan NaN agar PyVis/Matplotlib tidak complaint
        attrs = {k: ("" if pd.isna(v) else v) for k, v in attrs.items()}
        G.add_node(node_id, **attrs)

    logger.info(f"Nodes added: {G.number_of_nodes():,}")

    # ── Add edges ──
    added = 0
    for _, row in edges_df.iterrows():
        src = str(row["source"])
        tgt = str(row["target"])

        # Auto-create ghost nodes jika belum ada
        if src not in G:
            G.add_node(src, name=f"Unknown-{src}", node_type="UNKNOWN")
        if tgt not in G:
            G.add_node(tgt, name=f"Unknown-{tgt}", node_type="UNKNOWN")

        G.add_edge(
            src, tgt,
            relationship=row.get("relationship", "UNKNOWN"),
            rel_label=row.get("rel_label", "UNKNOWN"),
            weight=float(row.get("weight", 1.0)),
            source_data=str(row.get("source_data", "")),
        )
        added += 1

    logger.info(f"Edges added: {added:,}")

    _log_graph_stats(G)
    return G


def _log_graph_stats(G: nx.DiGraph) -> None:
    """Log statistik dasar graph."""
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    is_dag  = nx.is_directed_acyclic_graph(G)
    wcc     = nx.number_weakly_connected_components(G)
    isolated = len(list(nx.isolates(G)))
    self_loops = len(list(nx.selfloop_edges(G)))

    logger.info("=== GRAPH STATS ===")
    logger.info(f"  Nodes     : {n_nodes:,}")
    logger.info(f"  Edges     : {n_edges:,}")
    logger.info(f"  Is DAG    : {is_dag}")
    logger.info(f"  WCC       : {wcc:,}")
    logger.info(f"  Isolated  : {isolated:,}")
    logger.info(f"  Self-loops: {self_loops}")


def load_graph_from_csv(nodes_csv: str, edges_csv: str) -> nx.DiGraph:
    """
    Helper: load processed CSV langsung → graph.
    Berguna di app.py / pipeline.py tanpa re-run preprocessing.
    """
    nodes_df = pd.read_csv(nodes_csv, low_memory=False)
    edges_df = pd.read_csv(edges_csv, low_memory=False)
    logger.info(f"Loaded {nodes_csv} → {len(nodes_df):,} rows")
    logger.info(f"Loaded {edges_csv} → {len(edges_df):,} rows")
    return build_knowledge_graph(nodes_df, edges_df)


def get_subgraph_for_entity(G: nx.DiGraph, node_id: str, depth: int = 3) -> nx.DiGraph:
    """
    Ambil subgraph di sekitar node_id sampai kedalaman `depth`.
    Berguna untuk visualisasi satu perusahaan secara terfokus.
    """
    if node_id not in G:
        logger.warning(f"Node {node_id} tidak ditemukan dalam graph.")
        return G.subgraph([])

    # Ego graph: semua node dalam radius `depth` dari node_id
    ego = nx.ego_graph(G.to_undirected(), node_id, radius=depth)
    subgraph = G.subgraph(ego.nodes())
    logger.info(
        f"Subgraph for {node_id}: "
        f"{subgraph.number_of_nodes()} nodes, "
        f"{subgraph.number_of_edges()} edges"
    )
    return subgraph


def detect_cycles(G: nx.DiGraph) -> list:
    """
    Temukan semua siklus (circular ownership) dalam graph.
    Returns list of cycles (setiap cycle adalah list node_ids).
    """
    try:
        cycles = list(nx.simple_cycles(G))
        logger.info(f"Cycles found: {len(cycles)}")
        return cycles
    except Exception as e:
        logger.warning(f"Cycle detection error: {e}")
        return []


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    G = load_graph_from_csv(
        "../../data/processed/processed_nodes.csv",
        "../../data/processed/processed_edges.csv",
    )
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")