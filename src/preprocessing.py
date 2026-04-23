"""
preprocessing.py
================
Data cleaning, normalisasi nama, entity resolution,
handling missing values, dan transformasi ke format graph.
"""

import re
import unicodedata
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


#CONSTANTS


OFFSHORE_JURISDICTIONS = {
    "BVI", "VGB",   #British Virgin Islands
    "CYM", "KY",    #Cayman Islands
    "BMU", "BM",    #Bermuda
    "PAN", "PA",    #Panama
    "BHS", "BS",    #Bahamas
    "LIE", "LI",    #Liechtenstein
    "MCO", "MC",    #Monaco
    "WSM", "WS",    #Samoa
    "SAM",           #Samoa (ICIJ code)
    "MHL",           #Marshall Islands
    "NRU",           #Nauru
    "VUT",           #Vanuatu
    "ANT",           #Netherlands Antilles
    "AW",            #Aruba
    "SC",            #Seychelles
    "MU",            #Mauritius
    "GGY",           #Guernsey
    "JEY",           #Jersey
    "IMN",           #Isle of Man
}

HIGH_RISK_COUNTRIES = {
    #FATF blacklist 2024
    "IR", "KP", "MM",
    #FATF greylist 2024
    "NG", "PH", "PK", "ZA", "VN", "MN", "YE", "SO", "SY",
    "KG", "LA", "ML", "MZ", "NA", "NI", "TZ", "UG",
    #High fraud risk
    "CN", "KH",
}

LEGAL_SUFFIXES = [
    r"\bCO\.\s*LTD\.?\b", r"\bCORPORATION\b", r"\bCORP\.?\b",
    r"\bINC\.?\b", r"\bLIMITED\b", r"\bLTD\.?\b", r"\bLLC\.?\b",
    r"\bPTE\.?\b", r"\bSA\.?\b", r"\bNV\.?\b", r"\bBV\.?\b",
    r"\bPT\.?\b", r"\bCV\.?\b", r"\bTBK\.?\b", r"\bPERSERO\b",
    r"\bGMBH\.?\b", r"\bAG\.?\b", r"\bSRL\.?\b", r"\bSPA\.?\b",
]



#NAME NORMALIZATION


def normalize_entity_name(name) -> str:
    """
    Normalisasi nama entitas untuk entity resolution.

    Steps:
      1. Handle NaN/None → empty string
      2. Uppercase
      3. Remove unicode accents (é→E, ñ→N)
      4. Strip legal suffixes (LTD, INC, dll)
      5. Remove punctuation
      6. Normalize whitespace
    """
    if pd.isna(name) or name is None:
        return ""

    name = str(name).upper().strip()

    #Remove unicode combining chars (accents)
    name = unicodedata.normalize("NFD", name)
    name = "".join(c for c in name if unicodedata.category(c) != "Mn")

    #Strip legal suffixes (untuk fuzzy matching lebih akurat)
    for suffix in LEGAL_SUFFIXES:
        name = re.sub(suffix, " ", name)

    #Remove non-alphanumeric
    name = re.sub(r"[^\w\s]", " ", name)

    #Collapse whitespace
    name = re.sub(r"\s+", " ", name).strip()

    return name



#SANCTIONS PARSING


def parse_sanctions(sanction_str) -> dict:
    """
    Parse string sanksi seperti:
    'Cross Debarment: ADB - 2022-06-13 - 2999-12-31'

    Returns dict: program, start_date, end_date, is_permanent
    """
    if pd.isna(sanction_str):
        return {
            "program": None,
            "start_date": None,
            "end_date": None,
            "is_permanent": False,
        }

    parts = str(sanction_str).split(" - ")
    program    = parts[0].strip() if len(parts) > 0 else None
    start_date = parts[1].strip() if len(parts) > 1 else None
    end_date   = parts[2].strip() if len(parts) > 2 else None
    is_permanent = end_date == "2999-12-31" if end_date else False

    return {
        "program": program,
        "start_date": start_date,
        "end_date": end_date,
        "is_permanent": is_permanent,
    }


def expand_sanctions_columns(df: pd.DataFrame, col: str = "sanctions") -> pd.DataFrame:
    """Expand kolom sanksi menjadi 4 kolom terpisah."""
    parsed = df[col].apply(parse_sanctions)
    df["sanction_program"]  = parsed.apply(lambda x: x["program"])
    df["sanction_start"]    = pd.to_datetime(
        parsed.apply(lambda x: x["start_date"]), errors="coerce"
    )
    df["sanction_end"]      = parsed.apply(lambda x: x["end_date"])
    df["is_permanent_ban"]  = parsed.apply(lambda x: x["is_permanent"])
    return df



#MISSING VALUE HANDLERS


def fill_missing_values(df: pd.DataFrame, schema: str) -> pd.DataFrame:
    """
    Strategi filling missing values per schema type.

    schema: 'targets' | 'entities' | 'officers' | 'others'
    """
    df = df.copy()

    if schema == "targets":
        df["aliases"]   = df["aliases"].fillna("")
        df["addresses"] = df["addresses"].fillna("UNKNOWN")
        if "phones" in df.columns:
            df["phones"] = df["phones"].fillna("")
        if "emails" in df.columns:
            df["emails"] = df["emails"].fillna("")

    elif schema == "entities":
        if "status" in df.columns:
            df["status"] = df["status"].fillna("UNKNOWN")
        if "company_type" in df.columns:
            df["company_type"] = df["company_type"].fillna("UNKNOWN")
        if "jurisdiction" in df.columns:
            df["jurisdiction"] = df.apply(
                lambda r: r["country_codes"] if pd.isna(r.get("jurisdiction")) else r["jurisdiction"],
                axis=1,
            )

    elif schema in ("officers", "intermediaries", "others"):
        if "status" in df.columns:
            df["status"] = df["status"].fillna("UNKNOWN")
        if "address" in df.columns:
            df["address"] = df["address"].fillna("UNKNOWN")

    return df



#RISK FLAG HELPERS


def flag_offshore(country_code: str, jurisdiction: str = "") -> bool:
    """Return True jika negara/yurisdiksi termasuk offshore."""
    c = str(country_code or "").upper()
    j = str(jurisdiction or "").upper()
    return c in OFFSHORE_JURISDICTIONS or j in OFFSHORE_JURISDICTIONS


def flag_high_risk_country(country_code: str) -> bool:
    """Return True jika negara masuk FATF blacklist/greylist."""
    c = str(country_code or "").upper()
    return c in HIGH_RISK_COUNTRIES



#BUILD MASTER NODE LIST


def build_master_nodes(
    entities:       pd.DataFrame,
    officers:       pd.DataFrame,
    intermediaries: pd.DataFrame,
    addresses:      pd.DataFrame,
    others:         pd.DataFrame,
    targets:        pd.DataFrame,
) -> pd.DataFrame:
    """
    Gabungkan semua sumber node menjadi satu master DataFrame.

    Kolom output standar:
      node_id, name, node_type, country, status,
      sourceID, is_offshore, is_high_risk_country, name_normalized
    """
    frames = []

    #1. Shell companies
    if not entities.empty:
        ent = entities[["node_id", "name", "jurisdiction", "status",
                         "countries", "sourceID"]].copy()
        ent.rename(columns={"countries": "country",
                             "jurisdiction": "extra_country"}, inplace=True)
        ent["node_type"] = "COMPANY"
        frames.append(ent)

    #2. Individuals
    if not officers.empty:
        off = officers[["node_id", "name", "countries", "sourceID"]].copy()
        off.rename(columns={"countries": "country"}, inplace=True)
        off["node_type"] = "INDIVIDUAL"
        off["status"] = "ACTIVE"
        frames.append(off)

    #3. Intermediaries
    if not intermediaries.empty:
        inter = intermediaries[["node_id", "name", "countries",
                                 "sourceID", "status"]].copy()
        inter.rename(columns={"countries": "country"}, inplace=True)
        inter["node_type"] = "INTERMEDIARY"
        frames.append(inter)

    #4. Addresses
    if not addresses.empty:
        addr = addresses[["node_id", "address", "countries", "sourceID"]].copy()
        addr.rename(columns={"address": "name", "countries": "country"}, inplace=True)
        addr["node_type"] = "ADDRESS"
        addr["status"] = "UNKNOWN"
        frames.append(addr)

    #5. Others (trusts, foundations)
    if not others.empty:
        oth = others[["node_id", "name", "countries", "sourceID"]].copy()
        oth.rename(columns={"countries": "country"}, inplace=True)
        oth["node_type"] = "OTHER"
        oth["status"] = "UNKNOWN"
        frames.append(oth)

    #6. Sanctioned entities
    if not targets.empty:
        sanc = targets[["id", "name", "countries", "dataset",
                         "sanctions", "is_permanent_ban"]].copy()
        sanc.rename(columns={"id": "node_id",
                              "countries": "country",
                              "dataset": "sourceID"}, inplace=True)
        sanc["node_type"] = "SANCTIONED_ENTITY"
        sanc["status"] = "SANCTIONED"
        frames.append(sanc)

    master = pd.concat(frames, ignore_index=True, sort=False)
    master["node_id"] = master["node_id"].astype(str)

    #Risk flags
    master["is_offshore"] = master.apply(
        lambda r: flag_offshore(r.get("country", ""),
                                r.get("extra_country", "")), axis=1
    )
    master["is_high_risk_country"] = master["country"].apply(
        lambda c: flag_high_risk_country(str(c or ""))
    )

    #Name normalization
    master["name_normalized"] = master["name"].apply(normalize_entity_name)

    logger.info(f"Master node list built: {len(master):,} nodes")
    logger.info(f"  Types: {master['node_type'].value_counts().to_dict()}")
    return master



#BUILD MASTER EDGE LIST


REL_TYPE_MAP = {
    "registered_address":  "HAS_ADDRESS",
    "officer_of":          "IS_OFFICER_OF",
    "shareholder_of":      "IS_SHAREHOLDER_OF",
    "intermediary_of":     "IS_INTERMEDIARY_OF",
    "same_name_as":        "SAME_AS",
    "similar_name_as":     "SIMILAR_TO",
}


def build_master_edges(relationships: pd.DataFrame) -> pd.DataFrame:
    """
    Buat edge list dari relationships.csv.

    Output kolom: source, target, relationship, rel_label, weight, source_data
    """
    if relationships.empty:
        return pd.DataFrame(columns=["source", "target", "relationship",
                                     "rel_label", "weight", "source_data"])

    edges = relationships[["node_id_start", "node_id_end",
                            "rel_type", "sourceID"]].copy()
    edges.columns = ["source", "target", "relationship", "source_data"]

    edges["source"] = edges["source"].astype(str)
    edges["target"] = edges["target"].astype(str)

    #Bobot default = 1.0 (dataset ICIJ tidak menyertakan % ownership)
    edges["weight"] = 1.0

    #Label semantik
    edges["rel_label"] = edges["relationship"].map(REL_TYPE_MAP).fillna(
        edges["relationship"]
    )

    logger.info(f"Master edge list built: {len(edges):,} edges")
    return edges



#ENTITY RESOLUTION (FUZZY MATCHING)


def find_entity_overlaps(
    df_source: pd.DataFrame,
    df_target: pd.DataFrame,
    name_col: str = "name_normalized",
    threshold: int = 85,
    limit: int = 500,
) -> pd.DataFrame:
    """
    Temukan entitas yang mungkin sama antara dua dataset
    menggunakan fuzzy matching pada nama yang sudah dinormalisasi.

    threshold: minimum similarity score (0-100)
    limit    : maksimum records dari df_target yang di-match (speed)
    """
    try:
        from fuzzywuzzy import fuzz, process
    except ImportError:
        logger.warning("fuzzywuzzy tidak terinstall. Jalankan: pip install fuzzywuzzy")
        return pd.DataFrame()

    names_source = df_source[name_col].dropna().tolist()
    names_target = df_target[name_col].dropna().tolist()[:limit]

    results = []
    for name in names_source:
        if not name:
            continue
        match, score = process.extractOne(
            name, names_target, scorer=fuzz.token_sort_ratio
        )
        if score >= threshold:
            results.append({
                "name_source": name,
                "name_match": match,
                "similarity": score,
            })

    df_result = pd.DataFrame(results)
    logger.info(f"Entity overlaps found: {len(df_result)} (threshold={threshold})")
    return df_result



#FULL PREPROCESSING PIPELINE


def run_preprocessing_pipeline(datasets: dict, output_dir: str = "data/processed"):
    """
    Jalankan full preprocessing pipeline.

    Input : dict dari data_loader.load_all_datasets()
    Output: processed_nodes.csv, processed_edges.csv (di output_dir)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    logger.info("=== PREPROCESSING PIPELINE START ===")

    #Step 1: Fill missing values
    targets = fill_missing_values(datasets["targets"].copy(), "targets")
    if not targets.empty and "sanctions" in targets.columns:
        targets = expand_sanctions_columns(targets, "sanctions")
    else:
        targets["is_permanent_ban"] = False

    entities       = fill_missing_values(datasets["entities"].copy(), "entities")
    officers       = fill_missing_values(datasets["officers"].copy(), "officers")
    intermediaries = fill_missing_values(datasets["intermediaries"].copy(), "intermediaries")
    others         = fill_missing_values(datasets["others"].copy(), "others")
    addresses      = datasets["addresses"].copy()

    #Step 2: Build master nodes
    master_nodes = build_master_nodes(
        entities, officers, intermediaries, addresses, others, targets
    )

    #Step 3: Build master edges
    master_edges = build_master_edges(datasets["relationships"].copy())

    #Step 4: Simpan
    nodes_path = out / "processed_nodes.csv"
    edges_path = out / "processed_edges.csv"
    master_nodes.to_csv(nodes_path, index=False)
    master_edges.to_csv(edges_path, index=False)

    logger.info(f"Saved: {nodes_path}")
    logger.info(f"Saved: {edges_path}")
    logger.info("=== PREPROCESSING PIPELINE DONE ===")

    return master_nodes, master_edges


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from data_loader import load_all_datasets

    datasets = load_all_datasets("../../data/raw")
    nodes, edges = run_preprocessing_pipeline(datasets, "../../data/processed")
    print(f"\nNodes: {len(nodes):,}")
    print(f"Edges: {len(edges):,}")
    print(nodes["node_type"].value_counts())