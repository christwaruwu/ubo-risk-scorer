"""
visualizer.py
=============
Visualisasi Knowledge Graph — static (matplotlib) dan interaktif (PyVis).
"""

import logging
from pathlib import Path
from typing import Optional

import networkx as nx
import pandas as pd

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# COLOR & SHAPE MAPS
# ──────────────────────────────────────────────

NODE_COLORS = {
    "COMPANY":           "#4A90D9",   # Biru
    "INDIVIDUAL":        "#27AE60",   # Hijau
    "INTERMEDIARY":      "#F39C12",   # Oranye
    "ADDRESS":           "#95A5A6",   # Abu-abu
    "SANCTIONED_ENTITY": "#E74C3C",   # Merah
    "OTHER":             "#9B59B6",   # Ungu
    "UNKNOWN":           "#BDC3C7",   # Abu terang
}

NODE_SHAPES_PYVIS = {
    "COMPANY":           "box",
    "INDIVIDUAL":        "circle",
    "INTERMEDIARY":      "triangle",
    "ADDRESS":           "dot",
    "SANCTIONED_ENTITY": "star",
    "OTHER":             "diamond",
    "UNKNOWN":           "dot",
}


# ──────────────────────────────────────────────
# STATIC — MATPLOTLIB
# ──────────────────────────────────────────────

def plot_graph_static(
    G: nx.DiGraph,
    output_path: str = "assets/knowledge_graph.png",
    max_nodes: int = 150,
    title: str = "UBO Knowledge Graph",
    figsize: tuple = (18, 13),
):
    """
    Visualisasi graph statis menggunakan matplotlib.

    Cocok untuk: laporan, README, screenshot portfolio.
    Warna node berdasarkan node_type.
    Ukuran node berdasarkan degree (hub = lebih besar).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    # Subgraph jika terlalu besar
    if G.number_of_nodes() > max_nodes:
        # Ambil komponen terbesar
        wcc = max(nx.weakly_connected_components(G), key=len)
        nodes_sample = list(wcc)[:max_nodes]
        G_viz = G.subgraph(nodes_sample).copy()
        logger.info(f"Subgraph taken: {G_viz.number_of_nodes()} nodes")
    else:
        G_viz = G

    # Node attributes
    node_colors = []
    node_sizes  = []
    for node in G_viz.nodes():
        ntype = G_viz.nodes[node].get("node_type", "UNKNOWN")
        node_colors.append(NODE_COLORS.get(ntype, "#BDC3C7"))
        deg = G_viz.degree(node)
        node_sizes.append(max(80, deg * 60))

    # Layout
    pos = nx.spring_layout(G_viz, seed=42, k=2.5)

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0F1923")
    ax.set_facecolor("#0F1923")

    # Edges
    nx.draw_networkx_edges(
        G_viz, pos, ax=ax,
        edge_color="rgba(200,200,200,0.2)" if hasattr(ax, "_set_edgecolor") else "gray",
        alpha=0.25, arrows=True, arrowsize=8,
        connectionstyle="arc3,rad=0.1",
    )

    # Nodes
    nx.draw_networkx_nodes(
        G_viz, pos, ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        alpha=0.85,
    )

    # Labels (hanya node dengan degree ≥ 2)
    labels = {
        n: str(G_viz.nodes[n].get("name", n))[:18]
        for n in G_viz.nodes()
        if G_viz.degree(n) >= 2
    }
    nx.draw_networkx_labels(
        G_viz, pos, labels=labels,
        font_size=6, font_color="white", ax=ax,
    )

    # Legend
    legend_elements = [
        Patch(facecolor=color, label=ntype)
        for ntype, color in NODE_COLORS.items()
        if ntype != "UNKNOWN"
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper left",
        fontsize=8,
        facecolor="#1a2636",
        edgecolor="white",
        labelcolor="white",
    )

    ax.set_title(title, fontsize=14, fontweight="bold", color="white", pad=15)
    ax.axis("off")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Static graph saved: {output_path}")


# ──────────────────────────────────────────────
# INTERACTIVE — PYVIS
# ──────────────────────────────────────────────

def plot_graph_interactive(
    G: nx.DiGraph,
    output_path: str = "assets/graph_interactive.html",
    max_nodes: int = 300,
):
    """
    Buat visualisasi interaktif menggunakan PyVis.
    Output: HTML file yang bisa dibuka di browser.
    Fitur: zoom, drag, hover tooltip, filter.
    """
    try:
        from pyvis.network import Network
    except ImportError:
        logger.error("pyvis tidak terinstall. Jalankan: pip install pyvis")
        return

    if G.number_of_nodes() > max_nodes:
        wcc = max(nx.weakly_connected_components(G), key=len)
        nodes_sample = list(wcc)[:max_nodes]
        G_viz = G.subgraph(nodes_sample).copy()
    else:
        G_viz = G

    net = Network(
        height="820px", width="100%",
        directed=True, bgcolor="#1a1a2e",
        font_color="white",
        select_menu=True,
        filter_menu=True,
    )

    net.set_options("""
    var options = {
      "nodes": { "borderWidth": 2, "shadow": true },
      "edges": {
        "color": {"color": "rgba(255,255,255,0.25)"},
        "smooth": {"type": "continuous"},
        "arrows": {"to": {"enabled": true, "scaleFactor": 0.4}}
      },
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -60,
          "centralGravity": 0.01,
          "springLength": 120
        },
        "solver": "forceAtlas2Based",
        "stabilization": {"iterations": 200}
      },
      "interaction": { "hover": true, "tooltipDelay": 100 }
    }
    """)

    for node_id in G_viz.nodes():
        attrs    = G_viz.nodes[node_id]
        ntype    = attrs.get("node_type", "UNKNOWN")
        name     = str(attrs.get("name", node_id) or node_id)
        country  = attrs.get("country", "N/A")
        status   = attrs.get("status", "N/A")
        source   = attrs.get("sourceID", "N/A")
        deg      = G_viz.degree(node_id)

        tooltip = (
            f"<b>{name}</b><br>"
            f"Type: {ntype}<br>"
            f"Country: {country}<br>"
            f"Status: {status}<br>"
            f"Source: {source}<br>"
            f"Connections: {deg}"
        )

        net.add_node(
            node_id,
            label=name[:25],
            title=tooltip,
            color=NODE_COLORS.get(ntype, "#BDC3C7"),
            shape=NODE_SHAPES_PYVIS.get(ntype, "dot"),
            size=max(12, deg * 5),
        )

    for src, tgt, data in G_viz.edges(data=True):
        rel    = data.get("relationship", "")
        weight = data.get("weight", 1.0)
        net.add_edge(
            src, tgt,
            title=f"{rel} (w={weight:.2f})",
            width=max(1, weight * 2),
        )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    net.write_html(output_path)
    logger.info(f"Interactive graph saved: {output_path}")
    logger.info(f"  → Open in browser: file://{Path(output_path).resolve()}")


# ──────────────────────────────────────────────
# RISK SCORE DISTRIBUTION PLOT
# ──────────────────────────────────────────────

def plot_risk_distribution(
    risk_df: pd.DataFrame,
    output_path: str = "assets/risk_distribution.png",
):
    """Histogram distribusi risk score + bar chart label."""
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=(14, 5), facecolor="#0F1923")
    gs  = gridspec.GridSpec(1, 2, figure=fig)

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    for ax in [ax1, ax2]:
        ax.set_facecolor("#1a2636")
        ax.tick_params(colors="white")
        ax.spines["bottom"].set_color("white")
        ax.spines["left"].set_color("white")
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    # Histogram
    ax1.hist(risk_df["risk_score"], bins=30, color="#4A90D9",
             edgecolor="#0F1923", alpha=0.85)
    ax1.set_title("Risk Score Distribution", color="white", fontsize=12)
    ax1.set_xlabel("Risk Score (0–100)", color="white")
    ax1.set_ylabel("Count", color="white")
    ax1.axvline(70, color="#E74C3C", linestyle="--", label="CRITICAL (70)")
    ax1.axvline(50, color="#E67E22", linestyle="--", label="HIGH (50)")
    ax1.axvline(30, color="#F1C40F", linestyle="--", label="MEDIUM (30)")
    ax1.legend(fontsize=8, facecolor="#1a2636", labelcolor="white")

    # Bar chart labels
    label_colors = {
        "CRITICAL": "#E74C3C",
        "HIGH":     "#E67E22",
        "MEDIUM":   "#F1C40F",
        "LOW":      "#27AE60",
    }
    counts = risk_df["risk_label"].value_counts().reindex(
        ["CRITICAL", "HIGH", "MEDIUM", "LOW"], fill_value=0
    )
    bars = ax2.bar(
        counts.index, counts.values,
        color=[label_colors[l] for l in counts.index],
        edgecolor="#0F1923", alpha=0.85,
    )
    for bar, val in zip(bars, counts.values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            str(val), ha="center", va="bottom",
            color="white", fontsize=10,
        )
    ax2.set_title("Risk Label Distribution", color="white", fontsize=12)
    ax2.set_xlabel("Risk Level", color="white")
    ax2.set_ylabel("Count", color="white")

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Risk distribution plot saved: {output_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from graph_builder import load_graph_from_csv

    G = load_graph_from_csv(
        "../../data/processed/processed_nodes.csv",
        "../../data/processed/processed_edges.csv",
    )
    plot_graph_static(G, "../../assets/knowledge_graph.png")
    plot_graph_interactive(G, "../../assets/graph_interactive.html")

    risk_df = pd.read_csv("../../data/processed/risk_scores.csv")
    plot_risk_distribution(risk_df, "../../assets/risk_distribution.png")