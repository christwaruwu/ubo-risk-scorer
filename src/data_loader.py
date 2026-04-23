"""
data_loader.py
==============
Load dan validasi semua dataset (ICIJ Panama Papers + World Bank Debarred).
"""

import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)



#ICIJ CSV LOADERS


def load_icij_csv(filepath, sep: str = ";") -> pd.DataFrame:
    """Load CSV dari ICIJ Offshore Leaks (separator semicolon, BOM encoding)."""
    path = Path(filepath)
    if not path.exists():
        logger.warning(f"File tidak ditemukan: {filepath}")
        return pd.DataFrame()
    df = pd.read_csv(filepath, sep=sep, encoding="utf-8-sig", low_memory=False)
    logger.info(f"Loaded {path.name}: {df.shape[0]:,} rows, {df.shape[1]} cols")
    return df


def load_node_entities(filepath) -> pd.DataFrame:
    """Load node-entities.csv — Shell companies dari Panama/Paradise Papers."""
    df = load_icij_csv(filepath)
    if df.empty:
        return df
    #Pastikan node_id integer
    df["node_id"] = pd.to_numeric(df["node_id"], errors="coerce").astype("Int64")
    return df


def load_nodes_officers(filepath) -> pd.DataFrame:
    """Load nodes-officers.csv — Individu: direktur, pemegang saham."""
    df = load_icij_csv(filepath)
    if df.empty:
        return df
    df["node_id"] = pd.to_numeric(df["node_id"], errors="coerce").astype("Int64")
    return df


def load_nodes_intermediaries(filepath) -> pd.DataFrame:
    """Load nodes-intermediaries.csv — Law firm & agen pembentuk."""
    df = load_icij_csv(filepath)
    if df.empty:
        return df
    df["node_id"] = pd.to_numeric(df["node_id"], errors="coerce").astype("Int64")
    return df


def load_nodes_addresses(filepath) -> pd.DataFrame:
    """Load nodes-addresses.csv — Alamat terdaftar."""
    df = load_icij_csv(filepath)
    if df.empty:
        return df
    df["node_id"] = pd.to_numeric(df["node_id"], errors="coerce").astype("Int64")
    return df


def load_nodes_others(filepath) -> pd.DataFrame:
    """Load nodes-others.csv — Trust, yayasan, dan entitas lain."""
    df = load_icij_csv(filepath)
    if df.empty:
        return df
    df["node_id"] = pd.to_numeric(df["node_id"], errors="coerce").astype("Int64")
    return df


def load_relationships(filepath) -> pd.DataFrame:
    """
    Load relationships.csv — Relasi antar node (ownership, address, dll).
    Fix otomatis bug nama kolom yang mengandung semicolon.
    """
    path = Path(filepath)
    if not path.exists():
        logger.warning(f"File tidak ditemukan: {filepath}")
        return pd.DataFrame()

    df = pd.read_csv(filepath, encoding="utf-8-sig", low_memory=False)

    #Fix bug: nama kolom mengandung semicolon dan non-breaking space
    df.columns = [
        col.replace(";", "").replace("\xa0", "").strip()
        for col in df.columns
    ]

    #Fix nilai sourceID yang mengandung semicolon dan NBSP
    if "sourceID" in df.columns:
        df["sourceID"] = (
            df["sourceID"]
            .astype(str)
            .str.replace(";", "", regex=False)
            .str.replace("\xa0", " ", regex=False)
            .str.strip()
        )

    #Fix nilai kolom link
    if "link" in df.columns:
        df["link"] = df["link"].astype(str).str.replace(";", " ", regex=False)

    #Pastikan node IDs adalah integer
    for col in ["node_id_start", "node_id_end"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    logger.info(f"Loaded relationships: {df.shape[0]:,} rows")
    logger.info(f"  Relation types: {df['rel_type'].value_counts().to_dict() if 'rel_type' in df.columns else 'N/A'}")
    return df



#SANCTIONS / OPENSANCTIONS LOADERS


def load_targets_simple(filepath) -> pd.DataFrame:
    """Load targets_simple.csv — Flat sanctions list (1.273 records)."""
    path = Path(filepath)
    if not path.exists():
        logger.warning(f"File tidak ditemukan: {filepath}")
        return pd.DataFrame()
    df = pd.read_csv(filepath, low_memory=False)
    logger.info(f"Loaded targets_simple: {df.shape[0]:,} sanctioned entities")
    return df


def load_ndjson(filepath) -> list:
    """
    Load Newline-Delimited JSON (NDJSON) file.
    Setiap baris adalah satu JSON object yang valid.
    """
    path = Path(filepath)
    if not path.exists():
        logger.warning(f"File tidak ditemukan: {filepath}")
        return []

    records = []
    errors = 0
    with open(filepath, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                errors += 1
                if errors <= 3:
                    logger.warning(f"  Line {line_num} parse error: {e}")

    logger.info(f"Loaded {path.name}: {len(records):,} records ({errors} errors)")
    return records


def load_targets_nested(filepath) -> list:
    """Load targets_nested.json — Format nested per entitas."""
    return load_ndjson(filepath)


def load_senzing(filepath) -> list:
    """Load senzing.json — Format Senzing G2 entity resolution."""
    return load_ndjson(filepath)


def load_ftm_entities(filepath) -> dict:
    """
    Load entities_ftm.json — Format FollowTheMoney.
    Return dict terpisah per schema type: LegalEntity, Sanction, Address.
    """
    records = load_ndjson(filepath)

    result = {
        "LegalEntity": [],
        "Sanction": [],
        "Address": [],
        "Other": [],
    }

    for rec in records:
        schema = rec.get("schema", "Other")
        if schema in result:
            result[schema].append(rec)
        else:
            result["Other"].append(rec)

    for schema, items in result.items():
        if items:
            logger.info(f"  FTM {schema}: {len(items):,} records")

    return result


def load_names_txt(filepath) -> list:
    """Load names.txt — Daftar nama entitas saja."""
    path = Path(filepath)
    if not path.exists():
        logger.warning(f"File tidak ditemukan: {filepath}")
        return []
    with open(filepath, encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]
    logger.info(f"Loaded names.txt: {len(names):,} names")
    return names



#MAIN LOADER — load semua sekaligus


def load_all_datasets(data_dir: str = "data/raw") -> dict:
    """
    Load seluruh dataset dari direktori data/raw/.

    Returns dict dengan key:
      entities, officers, intermediaries, addresses, others,
      relationships, targets, ftm, senzing, names
    """
    d = Path(data_dir)

    datasets = {
        "entities":       load_node_entities(d / "node-entities.csv"),
        "officers":       load_nodes_officers(d / "nodes-officers.csv"),
        "intermediaries": load_nodes_intermediaries(d / "nodes-intermediaries.csv"),
        "addresses":      load_nodes_addresses(d / "nodes-addresses.csv"),
        "others":         load_nodes_others(d / "nodes-others.csv"),
        "relationships":  load_relationships(d / "relationships.csv"),
        "targets":        load_targets_simple(d / "targets_simple.csv"),
        "ftm":            load_ftm_entities(d / "entities_ftm.json"),
        "senzing":        load_senzing(d / "senzing.json"),
        "names":          load_names_txt(d / "names.txt"),
    }

    logger.info("=== All datasets loaded ===")
    return datasets


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ds = load_all_datasets("../../data/raw")
    print(f"Entities:      {len(ds['entities'])} rows")
    print(f"Officers:      {len(ds['officers'])} rows")
    print(f"Relationships: {len(ds['relationships'])} rows")
    print(f"Targets:       {len(ds['targets'])} rows")
    print(f"FTM Legal:     {len(ds['ftm']['LegalEntity'])} records")
    print(f"Senzing:       {len(ds['senzing'])} records")
    print(f"Names:         {len(ds['names'])} entries")