import argparse
import re
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from tqdm import tqdm

ALLOWED_TOKENS = {
    "metabolism",
    "clearance",
    "absorption",
    "exposure",
    "bioavailability",
    "half",
    "life",
    "half_life",
    "auc",
    "cmax",
    "tmax",
    "serum",
    "concentration",
    "plasma",
    "levels",
    "cns",
    "depression",
    "qt",
    "prolongation",
    "arrhythmia",
    "arrhythmogenic",
    "bleeding",
    "hypoglycemia",
    "hyperglycemia",
    "hyperkalemia",
    "hypokalemia",
    "hypertension",
    "hypotension",
    "serotonergic",
    "cholinergic",
    "anticholinergic",
    "respiratory",
    "seizure",
    "neurotoxicity",
    "toxicity",
    "efficacy",
    "therapeutic",
    "effect",
    "effects",
    "adverse",
    "activity",
    "activities",
    "blocking",
    "neuromuscular",
    "excretion",
    "sedative",
    "myopathy",
    "weakness",
    "gastrointestinal",
    "motility",
    "neuropsychiatric",
    "constipation",
    "sedation",
    "myalgia",
    "agent",
    "diagnostic",
    "somnolence",
    "death",
    "bradycardic",
    "anticoagulant",
    "bleeding",
    "hemorrhage",
    "QTc",
    "prolongation",
    "QTc_prolongation",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source_file",
        type=str,
        default="src/data/processed/drugbank_extracted_human_targets.parquet",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="src/data/processed/drugbank_extracted_human_targets_with_triplet.parquet",
    )
    parser.add_argument(
        "--n_workers",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--debug",
        default="False",
        type=str,
    )
    parser.add_argument(
        "--drug_name",
        type=str,
        default="Cisatracurium",
    )
    return parser.parse_args()


def explode_df(df):
    # 1) Explode aligned interaction lists to one row per interaction
    cols = [
        "dg_id",
        "dg_name",
        "dg_interactions",
        "dg_interactions_name",
        "dg_interactions_description",
    ]
    df_exploded = (
        df[cols]
        .explode(
            [
                "dg_interactions",
                "dg_interactions_name",
                "dg_interactions_description",
            ]
        )
        .dropna(subset=["dg_interactions_description"])
    )
    return df_exploded


TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)


def _build_row_stopwords(drug_a: str, drug_b: str, base_stop: set[str]) -> set[str]:
    row_stop = set(base_stop)
    if isinstance(drug_a, str) and drug_a:
        row_stop.update(TOKEN_RE.findall(drug_a.lower()))
    if isinstance(drug_b, str) and drug_b:
        row_stop.update(TOKEN_RE.findall(drug_b.lower()))
    return row_stop


def _relation_from_text(description: str, row_stop: set[str]) -> str:
    if not isinstance(description, str) or not description:
        return ""

    desc_lower = description.lower()

    # Canonical phrase patterns mapped to normalized relation tokens
    phrase_patterns = [
        (re.compile(r"\bcns\s+depression\b", re.IGNORECASE), "cns_depression"),
        (
            re.compile(
                r"\bneuromuscular\s+blocking\s+activit(?:y|ies)\b", re.IGNORECASE
            ),
            "neuromuscular_blocking_activities",
        ),
        (
            re.compile(r"\bbradycardic\s+activities\b", re.IGNORECASE),
            "bradycardic_activities",
        ),
        (
            re.compile(r"\bQTc\s+prolongation\b", re.IGNORECASE),
            "qtc_prolongation",
        ),
        (
            re.compile(r"\bbleeding\s+and\s+hemorrhage\b", re.IGNORECASE),
            "bleeding_and_hemorrhage",
        ),
        (
            re.compile(r"\bserum\s+concentration(s)?\b", re.IGNORECASE),
            "serum_concentration",
        ),
        (
            re.compile(r"\bplasma\s+concentration(s)?\b", re.IGNORECASE),
            "plasma_concentration",
        ),
        (
            re.compile(r"\btherapeutic\s+efficacy\b", re.IGNORECASE),
            "therapeutic_efficacy",
        ),
        (re.compile(r"\badverse\s+effect(s)?\b", re.IGNORECASE), "adverse_effects"),
        (re.compile(r"\bbleeding\b", re.IGNORECASE), "bleeding"),
        (re.compile(r"\bhemorrhage\b", re.IGNORECASE), "hemorrhage"),
        # broader hemorrhage variants (US/UK, present participles)
        (re.compile(r"\bhemorrhag\w*\b", re.IGNORECASE), "hemorrhage"),
        (re.compile(r"\bhaemorrhag\w*\b", re.IGNORECASE), "hemorrhage"),
        (re.compile(r"\bhypoglyc(?:a|e)mi\w*\b", re.IGNORECASE), "hypoglycemia"),
        (re.compile(r"\bhyperkalemi\w*\b", re.IGNORECASE), "hyperkalemia"),
        (re.compile(r"\bhypokalemi\w*\b", re.IGNORECASE), "hypokalemia"),
        (re.compile(r"\bqt\s+prolongation\b", re.IGNORECASE), "qt_prolongation"),
        (re.compile(r"\bneurotoxic\w*\b", re.IGNORECASE), "neurotoxicity"),
        (
            re.compile(r"\brespiratory\s+depression\b", re.IGNORECASE),
            "respiratory_depression",
        ),
        # anticoagulant variants
        (
            re.compile(r"\banticoagulant\s+activit(?:y|ies)\b", re.IGNORECASE),
            "anticoagulant_activities",
        ),
        (
            re.compile(r"\banticoagulant\s+effect(s)?\b", re.IGNORECASE),
            "anticoagulant_effects",
        ),
        (re.compile(r"\bmetaboli[sz]\w*\b", re.IGNORECASE), "metabolism"),
        (re.compile(r"\bclearance\b", re.IGNORECASE), "clearance"),
        (re.compile(r"\bexposure\b", re.IGNORECASE), "exposure"),
        (
            re.compile(r"\bneuropsychiatric\s+effect(s)?\b", re.IGNORECASE),
            "neuropsychiatric_effects",
        ),
        (
            re.compile(r"\bgastrointestinal\s+motility\b", re.IGNORECASE),
            "gastrointestinal_motility",
        ),
        (
            re.compile(r"\bmyopathy\s+and\s+weakness\b", re.IGNORECASE),
            "myopathy_weakness",
        ),
        (
            re.compile(r"\bsedative\s+activities\b", re.IGNORECASE),
            "sedative_activities",
        ),
        (
            re.compile(r"\bdiagnostic\s+agent\b", re.IGNORECASE),
            "diagnostic_agent",
        ),
        (
            re.compile(r"\bconstipation\b", re.IGNORECASE),
            "constipation",
        ),
        (
            re.compile(r"\bsedation\b", re.IGNORECASE),
            "sedation",
        ),
        (
            re.compile(r"\bmyalgia\b", re.IGNORECASE),
            "myalgia",
        ),
        (re.compile(r"\bhypotension\b", re.IGNORECASE), "hypotension"),
        (re.compile(r"\bsomnolence\b", re.IGNORECASE), "somnolence"),
        (re.compile(r"\bdeath\b", re.IGNORECASE), "death"),
    ]

    # Determine direction
    direction = None
    if any(
        w in desc_lower for w in ["increase", "increases", "increasing", "increased"]
    ):
        direction = "increased"
    elif any(
        w in desc_lower for w in ["decrease", "decreases", "decreasing", "decreased"]
    ):
        direction = "decreased"

    # Extract canonical phrases
    found = []
    seen_phrases = set()
    for pattern, canonical in phrase_patterns:
        if pattern.search(desc_lower) and canonical not in seen_phrases:
            seen_phrases.add(canonical)
            found.append(canonical)

    # Fallback to token-level allowlist if no phrase matched
    if not found:
        tokens = [t.lower() for t in TOKEN_RE.findall(description)]
        tokens = [w for w in tokens if w not in row_stop]

        normalized = []
        for w in tokens:
            if w in {"increase", "increases", "increasing", "increased"}:
                normalized.append("increased")
            elif w in {"decrease", "decreases", "decreasing", "decreased"}:
                normalized.append("decreased")
            else:
                normalized.append(w)

        # Avoid generic tokens that can combine into 'adverse_effects'
        found = [
            w
            for w in normalized
            if w in ALLOWED_TOKENS and w not in {"adverse", "effect", "effects"}
        ]
    else:
        # Merge in allowed single-word effects even when phrases matched

        tokens = [t.lower() for t in TOKEN_RE.findall(description)]
        tokens = [w for w in tokens if w not in row_stop]
        normalized = []
        for w in tokens:
            if w in {"increase", "increases", "increasing", "increased"}:
                normalized.append("increased")
            elif w in {"decrease", "decreases", "decreasing", "decreased"}:
                normalized.append("decreased")
            else:
                normalized.append(w)
        covered = set()
        for p in found:
            covered.update(p.split("_"))
        # Avoid re-introducing generic 'adverse_effects' via separate 'adverse' and 'effects' tokens
        singles = [
            w
            for w in normalized
            if w in ALLOWED_TOKENS
            and w not in covered
            and w not in {"adverse", "effect", "effects"}
        ]
        for w in singles:
            if w not in found:
                found.append(w)

    if not found and not direction:
        return ""

    parts = [direction] if direction else []
    parts.extend(found)

    # If any specific token beyond generic labels exists, drop 'adverse_effects'
    if "adverse_effects" in parts:
        has_specific = any(
            tok not in {"increased", "decreased", "adverse_effects"} for tok in parts
        )
        if has_specific:
            parts = [tok for tok in parts if tok != "adverse_effects"]

    # Deduplicate while preserving order
    seen = set()
    ordered = []
    for w in parts:
        if w and w not in seen:
            seen.add(w)
            ordered.append(w)

    return "_".join(ordered)


def _process_chunk(args):
    df_chunk, base_stop = args
    # compute per-row relations
    relations = []
    append_rel = relations.append
    for dg_name, partner_name, desc in zip(
        df_chunk["dg_name"].values,
        df_chunk["dg_interactions_name"].values,
        df_chunk["dg_interactions_description"].values,
    ):
        row_stop = _build_row_stopwords(dg_name, partner_name, base_stop)
        rel = _relation_from_text(desc, row_stop)
        append_rel(rel)
    return pd.Series(relations, index=df_chunk.index, name="dg_interactions_relation")


def extract_relation(
    df: pd.DataFrame, base_stop: set[str], n_workers: int | None = None
) -> pd.Series:
    """Fast relation extraction.

    - Avoids NLTK tokenization; uses compiled regex
    - No per-row DataFrame appends
    - Optional multiprocessing across chunks
    """
    if n_workers is None:
        n_workers = max(1, min(cpu_count(), 8))

    if n_workers == 1 or len(df) < 200_000:
        # single-process path
        return _process_chunk((df, base_stop))

    # multi-process: split into chunks
    chunks = np.array_split(df, n_workers)
    with Pool(processes=n_workers) as pool:
        series_list = list(
            tqdm(
                pool.imap_unordered(
                    _process_chunk, ((chunk, base_stop) for chunk in chunks)
                ),
                total=len(chunks),
                desc="Extracting relations (parallel)",
            )
        )
    return pd.concat(series_list).sort_index()


def main(args):
    drugbank_extracted_human_targets_df = pd.read_parquet(args.source_file)

    # DEBUG
    if args.debug.lower() == "true":
        drugbank_extracted_human_targets_df = drugbank_extracted_human_targets_df[
            drugbank_extracted_human_targets_df["dg_name"] == args.drug_name
        ]

    print(f"Total rows before exploding: {len(drugbank_extracted_human_targets_df):,}")
    df_exploded = explode_df(drugbank_extracted_human_targets_df)
    print(f"Total rows after exploding: {len(df_exploded):,}")

    # Base stopwords (read-only set). Avoid mutating per-row
    base_stop_words = set(stopwords.words("english"))
    base_stop_words.update(
        {"risk", "severity", "combined", "may", "used", "combination"}
    )

    # extract relation (choose workers automatically)
    relations = extract_relation(df_exploded, base_stop_words, args.n_workers)
    df_exploded["dg_interactions_relation"] = relations

    df_exploded["triplet"] = (
        df_exploded["dg_name"]
        + ","
        + df_exploded["dg_interactions_relation"]
        + ","
        + df_exploded["dg_interactions_name"]
    )

    # Save the new dataframe to a csv file
    df_exploded.to_csv(
        args.output_file.replace(".parquet", ".csv"),
        index=False,
    )

    # save the new dataframe
    df_exploded.to_parquet(args.output_file)


if __name__ == "__main__":
    args = parse_args()
    main(args)
