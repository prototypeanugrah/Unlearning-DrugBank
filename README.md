## Unlearning: DrugBank preprocessing, knowledge graph creation, and LLM evaluation of drug–drug interactions

This repository provides a complete pipeline to preprocess the DrugBank XML, normalize drug–drug interaction (DDI) statements into machine-usable relations and triplets, build a DDI knowledge graph, and evaluate whether large language models (LLMs) “know” these interactions.

### What problem this repo solves

- **Reliable DDI supervision**: Drug–drug interactions in DrugBank are often expressed as free-text descriptions. This repo extracts and normalizes those into consistent relation tokens and subject–relation–object triplets suitable for downstream modeling and evaluation.
- **Knowledge graph creation**: Create an interaction graph (and GraphML) from DrugBank to support analytics, visualization, or graph learning.
- **LLM knowledge evaluation**: Prompt LLMs with DDI statements and collect JSON-structured judgments (TRUE/FALSE/UNSURE with confidence) to assess whether models encode this biomedical knowledge.

## Repository structure

- `src/parse_xml_to_parquet_human_targets.py`: Stream and parse DrugBank XML (with namespaces) to a normalized Parquet of drugs, interactions, targets, and references for Humans.
- `src/extract_relation.py`: Explode per-drug interaction lists and extract normalized relation tokens from free-text descriptions; also builds subject–relation–object triplets.
- `src/create_drug_network.py`: Simple NetworkX-based DDI graph builder/visualizer from a CSV of `dg_id` and `dg_interactions`.
- `src/evaluate_drug_relations.py`: Multi-GPU LLM evaluator; prompts a small model first and escalates low-confidence rows to a larger model.
- Data
  - `src/data/raw/full database.xml`: Place the raw DrugBank XML here (not included).
  - `src/data/processed/…`: Processed Parquet/CSV artifacts, including exploded relations and triplets.
  - `ddi_edges.parquet`: Top-level edgelist produced by alternate parsers.
- Results
  - `src/results/*.csv`: Example LLM evaluation outputs.

## Setup

Requirements: Python ≥ 3.10. GPU is recommended for LLM evaluation.

Install dependencies (pip):

```bash
pip install -e .
```

Or via `uv`:

```bash
uv pip install -e .
```

One-time NLTK stopwords download (required by relation extraction):

```bash
python -c "import nltk; nltk.download('stopwords')"
```

## Data: DrugBank XML

You must supply the DrugBank XML under an appropriate license. Place it at:

- Recommended: `src/data/raw/full database.xml` (used by `src/parse_xml_to_parquet_human_targets.py`)
- Alternate scripts expect: `./full database.xml` at repo root (`parse_xml.py`, `batch_parse_xml.py`)

## 1) Parse DrugBank XML → normalized Parquet

Primary parser (with namespace handling, human targets, interactions, targets, and PubMed references):

```bash
python src/parse_xml_to_parquet_human_targets.py
# Input: src/data/raw/full database.xml
# Output: src/data/processed/drugbank_extracted_human_targets.parquet
```

Outputs include (depending on parser):

- Per-drug rows with lists: `dg_id`, `dg_name`, `dg_interactions` (DrugBank IDs), `dg_interactions_name` (drug names), `dg_interactions_description` (free text), plus target gene/UniProt and references.
- Edgelist: `source_drugbank_id`, `target_drugbank_id`, `target_drug_name`, `description`.

## 2) Extract normalized relations and build S–R–O triplets

From the normalized per-drug Parquet, explode the interactions and extract relation tokens from raw descriptions. The extractor:

- Recognizes canonical phrases (e.g., “QTc prolongation”, “respiratory depression”, “bleeding and hemorrhage”).
- Captures directionality when present (“increased”/“decreased”).
- Uses a curated allowlist to avoid overly generic tokens.
- Produces `dg_interactions_relation` and a `triplet` column: `dg_name,relation,dg_interactions_name`.

Run:

```bash
python src/extract_relation.py \
  --source_file src/data/processed/drugbank_extracted_human_targets.parquet \
  --output_file src/data/processed/drugbank_extracted_human_targets_with_triplet.parquet \
  --n_workers 8

# Outputs (both):
# - src/data/processed/drugbank_extracted_human_targets_with_triplet.parquet
# - src/data/processed/drugbank_extracted_human_targets_with_triplet.csv
```

The exploded schema includes:

- `dg_id`, `dg_name`
- `dg_interactions` (1 per row after explode)
- `dg_interactions_name`
- `dg_interactions_description`
- `dg_interactions_relation` (normalized token string; may include direction)
- `triplet` (CSV string: subject,relation,object)

## 3) Build a DDI knowledge graph

Option A: Use the included script for a basic graph from a CSV containing `dg_id` and a semicolon-separated `dg_interactions` column:

```bash
python src/create_drug_network.py
# Saves: drug_interaction_network_subset.png and drug_interaction_network.graphml
```

Option B: Build directly from the edgelist `ddi_edges.parquet` (recommended for large graphs). Example snippet:

```python
import pandas as pd
import networkx as nx

df = pd.read_parquet("ddi_edges.parquet")
G = nx.from_pandas_edgelist(
    df, source="source_drugbank_id", target="target_drugbank_id", create_using=nx.DiGraph()
)
nx.write_graphml(G, "src/data/drug_interaction_network.graphml")
```

An example GraphML is included at `src/data/drug_interaction_network.graphml`, and a visualization at `drug_interaction_network_subset.png`.

## 4) Evaluate LLM knowledge of DrugBank interactions

Given the exploded interactions, prompt an LLM to return JSON-only judgments. The evaluator:

- Runs batches on multiple GPUs in parallel.
- Uses a small model first and escalates rows below a confidence threshold to a larger model.
- Emits columns: `label` (TRUE/FALSE/UNSURE), `confidence` (0–100), `model_used`, `error`.

Defaults (override via env vars):

- `SMALL_MODEL`=`google/gemma-3n-E4B-it`
- `BIG_MODEL`=`google/gemma-3-12b-it`
- `CONF_THRESHOLD`=70
- `BATCH_SIZE`=128, `MAX_NEW_TOKENS`=48, `TEMPERATURE`=0.0

Run:

```bash
export SMALL_MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"  # example
export BIG_MODEL="meta-llama/Meta-Llama-3.1-70B-Instruct"   # optional

python src/evaluate_drug_relations.py \
  --in src/data/processed/drugbank_extracted_human_targets_with_triplet.parquet \
  --out src/results/drug_eval_relations_llama_8b.csv \
  --gpus "0,1" \
  --limit 10000

# Outputs per-row labels, confidences, and model attribution
```

Example outputs are in `src/results/`.

Notes:

- The prompt expects strictly JSON output: `{ "label": "TRUE|FALSE|UNSURE", "confidence": 0-100 }`.
- Memory/quantization can be tuned via `LOAD_IN_4BIT`, `FORCE_FP16`, and `ATTN_IMPL` env vars.

## Tips and caveats

- DrugBank XML access requires an appropriate license. Do not commit the raw XML.
- Namespaces differ across versions; the primary parser uses lxml and explicit namespace URIs.
- The relation extractor is heuristic. It normalizes many common phrases but may need extension for your use case.
- For very large XMLs, prefer `batch_parse_xml.py` to produce `ddi_edges.parquet` efficiently.

## Citation and attribution

- If you use DrugBank-derived data, cite DrugBank per their terms.
- LLM models are loaded via `transformers`; please cite model providers as appropriate.


