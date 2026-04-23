#paste code app.py di sini
"""
app.py
======
UBO Risk Scorer — Streamlit Dashboard
Run: streamlit run app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st


#PATH CONFIG

BASE_DIR      = Path('/Users/christbastianwaruwu/ubo-risk-scorer')
PROCESSED_DIR = BASE_DIR / 'data' / 'processed'
RAW_DIR       = BASE_DIR / 'data' / 'raw'
ASSETS_DIR    = BASE_DIR / 'assets'


#PAGE CONFIG

st.set_page_config(
    page_title="UBO Risk Scorer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


#CUSTOM CSS

st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #0f1923; }
  [data-testid="stSidebar"] * { color: #cfd8e3 !important; }
  .kpi-card {
    background: #1a2636;
    border-radius: 10px;
    padding: 18px 20px;
    text-align: center;
    border-left: 4px solid #4A90D9;
    margin-bottom: 10px;
  }
  .kpi-title { font-size: 0.75rem; color: #8fa3b1; text-transform: uppercase; letter-spacing: 1px; }
  .kpi-value { font-size: 2rem; font-weight: 700; color: #ffffff; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)

LABEL_COLOR = {
    "CRITICAL": "#E74C3C",
    "HIGH":     "#E67E22",
    "MEDIUM":   "#F1C40F",
    "LOW":      "#27AE60",
}


#DATA LOADING


@st.cache_data(show_spinner="Loading data...")
def load_data():
    nodes  = pd.read_csv(PROCESSED_DIR / 'processed_nodes.csv',        low_memory=False) \
             if (PROCESSED_DIR / 'processed_nodes.csv').exists() else pd.DataFrame()
    risk   = pd.read_csv(PROCESSED_DIR / 'risk_scores.csv',            low_memory=False) \
             if (PROCESSED_DIR / 'risk_scores.csv').exists() else pd.DataFrame()
    ubo    = pd.read_csv(PROCESSED_DIR / 'ubo_detection_results.csv',  low_memory=False) \
             if (PROCESSED_DIR / 'ubo_detection_results.csv').exists() else pd.DataFrame()
    targets = pd.read_csv(RAW_DIR / 'targets_simple.csv',              low_memory=False) \
              if (RAW_DIR / 'targets_simple.csv').exists() else pd.DataFrame()
    hubs   = pd.read_csv(PROCESSED_DIR / 'intermediary_hubs.csv',      low_memory=False) \
             if (PROCESSED_DIR / 'intermediary_hubs.csv').exists() else pd.DataFrame()
    addr   = pd.read_csv(PROCESSED_DIR / 'shared_addresses.csv',       low_memory=False) \
             if (PROCESSED_DIR / 'shared_addresses.csv').exists() else pd.DataFrame()
    return nodes, risk, ubo, targets, hubs, addr

nodes_df, risk_df, ubo_df, targets_df, hubs_df, addr_df = load_data()
DATA_READY = not risk_df.empty


#SIDEBAR

with st.sidebar:
    st.markdown("## 🔍 UBO Risk Scorer")
    st.markdown("**Knowledge Graph–based KYB / AML Tool**")
    st.markdown("---")
    st.markdown("**Data Sources:**")
    st.markdown("- 🗂 ICIJ Panama Papers")
    st.markdown("- 🗂 Bahamas Leaks")
    st.markdown("- 🗂 Paradise Papers")
    st.markdown("- ⛔ World Bank Debarred")
    st.markdown("---")

    page = st.radio("Navigasi", [
        "📊 Overview",
        "🏢 Cari Entitas",
        "⚠️ High Risk",
        "🔗 UBO Explorer",
        "🚨 Fraud Patterns",
        "📈 Analytics",
    ])

    st.markdown("---")
    if DATA_READY:
        st.success(
            f"✅ Data loaded\n\n"
            f"**{len(nodes_df):,}** nodes\n\n"
            f"**{len(risk_df):,}** scored\n\n"
            f"**{len(ubo_df):,}** UBO pairs"
        )
    else:
        st.warning("⚠️ Data belum ada.\n\nJalankan notebook 01–06 terlebih dahulu.")



#HELPER

def kpi(title, value, color="#4A90D9"):
    st.markdown(
        f'<div class="kpi-card" style="border-left-color:{color}">'
        f'<div class="kpi-title">{title}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )



#PAGE: OVERVIEW

if page == "📊 Overview":
    st.title("🔍 UBO Risk Scorer — Dashboard")
    st.markdown(
        "Sistem identifikasi **Ultimate Beneficial Owner (UBO)** dan penilaian risiko "
        "berbasis Knowledge Graph dari data Panama Papers, Bahamas Leaks, Paradise Papers, "
        "dan World Bank Debarred Providers."
    )
    st.markdown("---")

    #KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi("Total Entities", f"{len(nodes_df):,}" if not nodes_df.empty else "—")
    with c2:
        n = int(risk_df["risk_label"].eq("CRITICAL").sum()) if DATA_READY else 0
        kpi("🔴 Critical", n, "#E74C3C")
    with c3:
        n = int(risk_df["risk_label"].eq("HIGH").sum()) if DATA_READY else 0
        kpi("🟠 High Risk", n, "#E67E22")
    with c4:
        n = int((nodes_df["node_type"] == "SANCTIONED_ENTITY").sum()) if not nodes_df.empty else 0
        kpi("⛔ Sanctioned", n, "#9B59B6")
    with c5:
        n = int(ubo_df["ubo_id"].nunique()) if not ubo_df.empty else 0
        kpi("👤 UBOs Found", n, "#27AE60")

    st.markdown("---")

    if DATA_READY:
        col_l, col_r = st.columns(2)

        with col_l:
            st.subheader("Risk Distribution")
            label_counts = risk_df["risk_label"].value_counts().reindex(
                ["CRITICAL", "HIGH", "MEDIUM", "LOW"], fill_value=0
            )
            st.bar_chart(label_counts)

        with col_r:
            st.subheader("Top 10 Highest Risk Entities")
            top10 = risk_df[["name", "risk_score", "risk_label", "country"]].head(10)
            st.dataframe(top10, use_container_width=True, height=320)

        st.markdown("---")
        st.subheader("Node Type Distribution")
        if not nodes_df.empty:
            type_counts = nodes_df["node_type"].value_counts()
            st.bar_chart(type_counts)



#PAGE: CARI ENTITAS

elif page == "🏢 Cari Entitas":
    st.title("🏢 Cari & Analisis Entitas")

    search = st.text_input(
        "Masukkan nama perusahaan atau individu:",
        placeholder="Contoh: TIANSHENG, MOSSACK, Morning Star"
    )

    if search and not nodes_df.empty:
        mask = nodes_df["name"].astype(str).str.upper().str.contains(
            search.upper(), na=False
        )
        results = nodes_df[mask].head(30)

        if results.empty:
            st.warning("Tidak ditemukan. Coba kata kunci lain.")
        else:
            st.info(f"Ditemukan **{len(results)}** entitas.")
            sel_name = st.selectbox(
                "Pilih entitas:",
                results["name"].fillna("Unknown").tolist()
            )

            if sel_name:
                entity = results[results["name"] == sel_name].iloc[0]
                eid = str(entity["node_id"])

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("#### ℹ️ Informasi Entitas")
                    st.write(f"**Nama**     : {entity.get('name', '—')}")
                    st.write(f"**Tipe**     : {entity.get('node_type', '—')}")
                    st.write(f"**Negara**   : {entity.get('country', '—')}")
                    st.write(f"**Status**   : {entity.get('status', '—')}")
                    st.write(f"**Offshore** : {'✅ Ya' if entity.get('is_offshore') else '❌ Tidak'}")
                    st.write(f"**High-Risk**: {'⚠️ Ya' if entity.get('is_high_risk_country') else '❌ Tidak'}")
                    st.write(f"**Sumber**   : {entity.get('sourceID', '—')}")

                with col2:
                    if DATA_READY:
                        ri = risk_df[risk_df["node_id"] == eid]
                        if not ri.empty:
                            ri = ri.iloc[0]
                            score = ri["risk_score"]
                            label = ri["risk_label"]
                            color = LABEL_COLOR.get(label, "gray")

                            st.markdown("#### ⚠️ Risk Score")
                            st.markdown(
                                f'<h1 style="color:{color}">{score:.1f}'
                                f'<span style="font-size:1rem"> / 100 — {label}</span></h1>',
                                unsafe_allow_html=True
                            )

                            feat_df = pd.DataFrame({
                                "Fitur": [
                                    "Depth of Chain", "Offshore",
                                    "Circular Ownership", "High-Risk Country",
                                    "UBO Sanctioned", "Centrality", "Name Match"
                                ],
                                "Nilai": [
                                    ri["f1_depth"], ri["f2_offshore"],
                                    ri["f3_circular"], ri["f4_high_risk"],
                                    ri["f5_sanctioned"], ri["f6_centrality"],
                                    ri["f7_name_match"],
                                ]
                            })
                            st.bar_chart(feat_df.set_index("Fitur"))

                #UBO Section
                st.markdown("---")
                st.markdown("#### 👤 Ultimate Beneficial Owners")
                if not ubo_df.empty:
                    ubo_info = ubo_df[ubo_df["company_id"] == eid]
                    if not ubo_info.empty:
                        st.dataframe(
                            ubo_info[[
                                "ubo_name", "ubo_type", "ubo_country",
                                "ownership_pct", "path_depth",
                                "is_sanctioned", "has_circular"
                            ]],
                            use_container_width=True,
                        )
                    else:
                        st.info("Tidak ditemukan UBO untuk entitas ini.")

    elif not search:
        st.info("Ketik nama entitas di kolom pencarian di atas.")



#PAGE: HIGH RISK

elif page == "⚠️ High Risk":
    st.title("⚠️ Entitas Berisiko Tinggi")

    if not DATA_READY:
        st.warning("Data belum tersedia. Jalankan semua notebook terlebih dahulu.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            risk_filter = st.multiselect(
                "Filter Risk Level:",
                ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                default=["CRITICAL", "HIGH"],
            )
        with col2:
            country_filter = st.text_input(
                "Filter Negara (kode 2-huruf):",
                placeholder="cn, ng, id, pa ..."
            )

        filtered = risk_df[risk_df["risk_label"].isin(risk_filter)].copy()

        if country_filter:
            filtered = filtered[
                filtered["country"].str.lower() == country_filter.lower()
            ]

        filtered = filtered.sort_values("risk_score", ascending=False)
        st.write(f"**{len(filtered):,}** entitas ditemukan.")

        display_cols = [
            "name", "risk_score", "risk_label", "country", "node_type",
            "f5_sanctioned", "f2_offshore", "f3_circular", "f4_high_risk",
        ]
        avail = [c for c in display_cols if c in filtered.columns]
        st.dataframe(filtered[avail], use_container_width=True, height=500)

        csv = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name="high_risk_entities.csv",
            mime="text/csv",
        )



#PAGE: UBO EXPLORER

elif page == "🔗 UBO Explorer":
    st.title("🔗 UBO Explorer")

    if ubo_df.empty:
        st.warning("UBO data belum tersedia. Jalankan notebook 04 terlebih dahulu.")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi("Companies Analyzed", f"{ubo_df['company_id'].nunique():,}")
        with c2:
            kpi("Unique UBOs", f"{ubo_df['ubo_id'].nunique():,}", "#27AE60")
        with c3:
            circ = int(ubo_df["has_circular"].sum())
            kpi("Circular Ownership", circ, "#E74C3C")

        st.markdown("---")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Top 10 UBO — Perusahaan Terbanyak")
            top_ubo = ubo_df["ubo_name"].value_counts().head(10).reset_index()
            top_ubo.columns = ["UBO Name", "Count"]
            st.dataframe(top_ubo, use_container_width=True)

        with col2:
            st.subheader("UBO by Country")
            ubo_country = ubo_df["ubo_country"].value_counts().head(10)
            st.bar_chart(ubo_country)

        st.markdown("---")
        st.subheader("UBO Relationships Table")
        sanctioned_only = st.checkbox("Hanya tampilkan UBO yang sanctioned")
        disp = ubo_df[ubo_df["is_sanctioned"] == True] if sanctioned_only else ubo_df
        st.dataframe(disp, use_container_width=True, height=400)



#PAGE: FRAUD PATTERNS

elif page == "🚨 Fraud Patterns":
    st.title("🚨 Fraud Pattern Detection")

    tab1, tab2 = st.tabs(["🏢 Intermediary Hubs", "📍 Shared Addresses"])

    with tab1:
        st.subheader("Intermediary Hubs — Satu Entitas Mengurus Banyak Perusahaan")
        if not hubs_df.empty:
            st.info(f"Ditemukan **{len(hubs_df):,}** intermediary hubs (≥100 perusahaan)")
            st.dataframe(
                hubs_df.sort_values("companies_managed", ascending=False),
                use_container_width=True, height=400
            )
            st.bar_chart(
                hubs_df.set_index("name")["companies_managed"].head(15)
            )
        else:
            st.info("Data intermediary hubs belum tersedia.")

    with tab2:
        st.subheader("Shared Addresses — Satu Alamat Dipakai Banyak Perusahaan")
        if not addr_df.empty:
            st.info(f"Ditemukan **{len(addr_df):,}** shared addresses (≥50 perusahaan)")
            st.dataframe(
                addr_df.sort_values("companies_count", ascending=False),
                use_container_width=True, height=400
            )
        else:
            st.info("Data shared addresses belum tersedia.")



#PAGE: ANALYTICS

elif page == "📈 Analytics":
    st.title("📈 Analytics & Insights")

    tab1, tab2, tab3 = st.tabs([
        "Risk Distribution", "Country Analysis", "Sanction Programs"
    ])

    with tab1:
        if DATA_READY:
            st.subheader("Risk Score Distribution")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            #Histogram
            axes[0].hist(risk_df["risk_score"], bins=30,
                         color="#4A90D9", edgecolor="white", alpha=0.85)
            axes[0].axvline(70, color="#E74C3C", linestyle="--", label="CRITICAL")
            axes[0].axvline(50, color="#E67E22", linestyle="--", label="HIGH")
            axes[0].axvline(30, color="#F1C40F", linestyle="--", label="MEDIUM")
            axes[0].set_title("Risk Score Distribution")
            axes[0].set_xlabel("Risk Score (0-100)")
            axes[0].set_ylabel("Count")
            axes[0].legend()

            #Bar chart label
            label_counts = risk_df["risk_label"].value_counts().reindex(
                ["CRITICAL", "HIGH", "MEDIUM", "LOW"], fill_value=0
            )
            colors = ["#E74C3C", "#E67E22", "#F1C40F", "#27AE60"]
            axes[1].bar(label_counts.index, label_counts.values,
                        color=colors, edgecolor="white", alpha=0.85)
            for i, (label, val) in enumerate(label_counts.items()):
                axes[1].text(i, val + 0.5, str(val), ha="center", fontsize=10)
            axes[1].set_title("Risk Label Distribution")

            plt.tight_layout()
            st.pyplot(fig)

            st.markdown("**Statistik Risk Score:**")
            st.dataframe(
                risk_df["risk_score"].describe().rename("Risk Score").to_frame(),
                use_container_width=False
            )

    with tab2:
        if not targets_df.empty:
            st.subheader("Sanctioned Entities by Country (Top 20)")
            country_data = (
                targets_df["countries"].value_counts().head(20)
                .reset_index()
            )
            country_data.columns = ["Country", "Count"]
            st.bar_chart(country_data.set_index("Country"))

            st.markdown("---")
            st.subheader("🇮🇩 Indonesia — Entitas Terdebar World Bank")
            id_df = targets_df[targets_df["countries"] == "id"]
            st.info(f"Total: **{len(id_df)}** entitas Indonesia")
            if not id_df.empty:
                st.dataframe(
                    id_df[["name", "sanctions", "first_seen"]].reset_index(drop=True),
                    use_container_width=True
                )

    with tab3:
        if not targets_df.empty:
            #Parse sanctions program
            targets_df["sanction_program"] = targets_df["sanctions"].apply(
                lambda x: str(x).split(" - ")[0] if pd.notna(x) else "Unknown"
            )
            st.subheader("Distribusi Program Sanksi")
            prog_data = (
                targets_df["sanction_program"].value_counts().head(10)
                .reset_index()
            )
            prog_data.columns = ["Program", "Count"]
            st.dataframe(prog_data, use_container_width=True)
            st.bar_chart(prog_data.set_index("Program"))