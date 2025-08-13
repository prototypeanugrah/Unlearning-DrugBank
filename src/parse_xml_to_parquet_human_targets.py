"""
TITLE :parsing_DrugBank
AUTHOR :
DESCRIPTION : Parsing full database of DrugBank to extract information
                about drugs that affects a specific organism.
                Information retrieved:
                    - name
                    - synonyms
                    - classification (kingdom and superfamily)
                    - drug-interactions (with other drugs)
                    - drug-interactions description
                    - external-identifiers (to connect to other sources)
                    - pathways
                    - targets (if polypeptides)
                        - target_name
                        - target_uniprot
                        - target_gene_name
                        - action (of the drug over the target)
                        - cell_loc (cell localitation)
                    - references (PubMed IDs)
            To get the tree structure of the xml file,
                see drugBank_tree_structure.txt
LICENSE : GPL-v3
TIME TAKEN: 48 seconds
"""

from time import time

import pandas as pd
from lxml import etree as ET

# Parameters and required variables #
dB_file = "./src/data/raw/full database.xml"
organism = "Humans"
saveFile = "./src/data/processed/drugbank_extracted_human_targets.parquet"

# Main script #
start_time = time()
NS = "http://www.drugbank.ca"
DRUG = f"{{{NS}}}drug"
context = ET.iterparse(dB_file, events=("end",), tag=DRUG, huge_tree=True)


drug_targets = []
for _, drug in context:
    # drugbank id
    idDB = drug.findtext(f"{{{NS}}}drugbank-id[@primary='true']")

    # drug name
    drug_name = drug.findtext(f"{{{NS}}}name")
    
    # CAS number
    drug_cas = drug.findtext(f".//{{{NS}}}cas-number")

    # synonyms
    drug_synm = [
        e.text.strip()
        for e in drug.findall(
            f".//{{{NS}}}synonyms/{{{NS}}}synonym",
        )
        if e.text
    ]

    # classification
    drug_class_kingdom = drug.findtext(f".//{{{NS}}}classification/{{{NS}}}kingdom")
    drug_class_superclass = drug.findtext(
        f".//{{{NS}}}classification/{{{NS}}}superclass"
    )

    # drug-interactions
    drug_interaction = [
        e.text.strip()
        for e in drug.findall(
            f".//{{{NS}}}drug-interactions/{{{NS}}}drug-interaction/{{{NS}}}drugbank-id",
        )
        if e.text
    ]
    
    drug_interaction_name = [
        e.text.strip()
        for e in drug.findall(
            f".//{{{NS}}}drug-interactions/{{{NS}}}drug-interaction/{{{NS}}}name",
        )
        if e.text
    ]

    # drug-interactions description
    drug_interaction_description = [
        e.text.strip()
        for e in drug.findall(
            f".//{{{NS}}}drug-interactions/{{{NS}}}drug-interaction/{{{NS}}}description",
        )
        if e.text
    ]

    # external-identifiers
    drug_external_id = [
        e.text.strip()
        for e in drug.findall(
            f".//{{{NS}}}external-identifiers/{{{NS}}}external-identifier/{{{NS}}}identifier",
        )
        if e.text
    ]

    # pathways
    drug_pathway = [
        e.text.strip()
        for e in drug.findall(f".//{{{NS}}}pathways/{{{NS}}}pathway/{{{NS}}}name")
        if e.text
    ]

    # targets
    targets = drug.findall(f".//{{{NS}}}targets/{{{NS}}}target")

    # collect all PubMed IDs under general-references/articles/article/pubmed-id as an integer
    drug_references = [
        e.text.strip()
        for e in drug.findall(
            f".//{{{NS}}}general-references/{{{NS}}}articles/{{{NS}}}article/{{{NS}}}pubmed-id",
        )
        if e.text
    ]

    # Aggregate information across all polypeptide targets for this drug
    if len(targets) > 0:
        target_names: list[str] = []
        target_gene_names: list[str] = []
        target_actions: list[str] = []
        cell_locs: list[str] = []
        target_uniprots: list[str] = []

        for target in targets:
            idx_pep = None
            # get indexes
            for idx, feature in enumerate(target):  # check features of targets
                if "organism" in str(feature):
                    idx_org = idx
                if "name" in str(feature):
                    idx_name = idx
                if "actions" in str(feature):
                    idx_act = idx
                if "polypeptide" in str(feature):
                    idx_pep = idx

            # Only keep targets for the desired organism
            if target[idx_org].text == organism:
                # target name
                target_names.append(
                    target[idx_name].text if target[idx_name].text else ""
                )

                # actions for this target (semi-colon join inside a target), then aggregate later by comma
                actions_for_target = ";".join(
                    [
                        action.text
                        for action in list(target[idx_act])
                        if action is not None and action.text
                    ]
                )
                target_actions.append(actions_for_target)

                gene_name = None
                cell_loc = None
                uniprot = None

                # polypeptide subfields
                if idx_pep is not None:
                    for polypeptide_idx, polypeptide_feature in enumerate(
                        target[idx_pep]
                    ):
                        if "gene-name" in str(polypeptide_feature):
                            gene_name = target[idx_pep][polypeptide_idx].text
                        if "cellular-location" in str(polypeptide_feature):
                            cell_loc = target[idx_pep][polypeptide_idx].text
                        if "external-identifiers" in str(polypeptide_feature):
                            for ext_id in list(target[idx_pep][polypeptide_idx]):
                                if ext_id[0].text == "UniProtKB":
                                    uniprot = ext_id[1].text

                target_gene_names.append(gene_name or "")
                cell_locs.append(cell_loc or "")
                target_uniprots.append(uniprot or "")

        if target_names:
            row = {
                "dg_id": idDB,
                "dg_name": drug_name,
                "dg_cas": drug_cas,
                "dg_synm": drug_synm,
                "dg_kingdom": drug_class_kingdom,
                "dg_superclass": drug_class_superclass,
                "dg_interactions": drug_interaction,
                "dg_interactions_name": drug_interaction_name,
                "dg_interactions_description": drug_interaction_description,
                "dg_ext_id": drug_external_id,
                "dg_pathways": drug_pathway,
                "target_name": [t for t in target_names if t],
                "target_uniprot": [u for u in target_uniprots if u],
                "target_gene_name": [g for g in target_gene_names if g],
                "target_action": [a for a in target_actions if a],
                "cell_loc": [c for c in cell_locs if c],
                "dg_refs": drug_references,
            }

            drug_targets.append(row)

    # free memory for processed drug element
    drug.clear()
    while drug.getprevious() is not None:
        del drug.getparent()[0]


dt = pd.DataFrame.from_dict(drug_targets, orient="columns")
dt.to_parquet(saveFile)

print(f"Total time taken: {time() - start_time} seconds")
