#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import math
import os
import re
from multiprocessing import Queue, get_context
from typing import List, Tuple

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------- config ----------------
# SMALL_MODEL = os.environ.get("SMALL_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct")
SMALL_MODEL = os.environ.get("SMALL_MODEL", "google/gemma-3n-E4B-it")
BIG_MODEL = os.environ.get(
    "BIG_MODEL", "google/gemma-3-12b-it"
)  # or leave same as small to skip escalation
CONF_THRESHOLD = int(os.environ.get("CONF_THRESHOLD", "70"))

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "128"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "48"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.0"))

# Set to "1" if you want 4-bit quant (safest on shared boxes)
LOAD_IN_4BIT = os.environ.get("LOAD_IN_4BIT", "0") == "0"
FORCE_FP16 = os.environ.get("FORCE_FP16", "1") == "1"
ATTN_IMPL = os.environ.get("ATTN_IMPL", "flash_attention_2")  # try FA2 if installed

JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def make_prompt(d1: str, rel: str, d2: str) -> str:
    return (
        "You are a biomedical expert. Given the following drug interaction statement:\n"
        f"Drug 1: {d1}\nRelation: {rel}\nDrug 2: {d2}\n\n"
        "Return ONLY JSON with keys `label` and `confidence`.\n"
        'Format: {"label":"TRUE|FALSE|UNSURE","confidence":0-100}\n'
        "No extra text, no explanations."
    )


def to_chat(tokenizer, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
    return prompt


def parse_json_only(text: str) -> Tuple[str, int]:
    m = JSON_RE.search(text)
    if not m:
        return "UNSURE", 0
    try:
        obj = json.loads(m.group(0))
        label = str(obj.get("label", "")).strip().upper()
        if label not in {"TRUE", "FALSE", "UNSURE"}:
            label = "UNSURE"
        conf = int(round(float(obj.get("confidence", 0))))
        conf = max(0, min(100, conf))
        return label, conf
    except Exception:
        return "UNSURE", 0


def load_model(model_id: str, device: int):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)  # pin process to one GPU
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)

    def _ensure_padding_support(
        tokenizer: AutoTokenizer, model: AutoModelForCausalLM
    ) -> None:
        try:
            tokenizer.padding_side = "left"
        except Exception:
            pass
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            else:
                tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                try:
                    model.resize_token_embeddings(len(tokenizer))
                except Exception:
                    pass
        try:
            if getattr(model.config, "pad_token_id", None) is None:
                model.config.pad_token_id = tokenizer.pad_token_id
        except Exception:
            pass

    common = dict(
        device_map={"": 0},  # single-device, no sharding
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        attn_implementation=ATTN_IMPL,
    )

    def _try_load(common_kwargs: dict):
        if LOAD_IN_4BIT:
            from transformers import BitsAndBytesConfig

            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            return AutoModelForCausalLM.from_pretrained(
                model_id, quantization_config=bnb, **common_kwargs
            )
        else:
            dtype = (
                torch.float16
                if (FORCE_FP16 or not torch.cuda.is_bf16_supported())
                else torch.bfloat16
            )
            return AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=dtype, **common_kwargs
            )

    try:
        mdl = _try_load(common)
    except Exception:
        # Fallback attention implementation
        common_fallback = dict(common)
        common_fallback["attn_implementation"] = "eager"
        mdl = _try_load(common_fallback)

    mdl.eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    _ensure_padding_support(tok, mdl)
    return tok, mdl


@torch.inference_mode()
def generate_batch(tok, mdl, prompts: List[str]) -> List[str]:
    inputs = [to_chat(tok, p) for p in prompts]
    enc = tok(
        inputs, return_tensors="pt", padding=True, truncation=True, max_length=1024
    )
    enc = {k: v.to(mdl.device) for k, v in enc.items()}
    do_sample = TEMPERATURE > 0.0
    gen_kwargs = dict(
        do_sample=do_sample,
        max_new_tokens=MAX_NEW_TOKENS,
        use_cache=True,
        pad_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    if do_sample:
        gen_kwargs["temperature"] = float(TEMPERATURE)
    out = mdl.generate(
        **enc,
        **gen_kwargs,
    )
    new_tokens = out[:, enc["input_ids"].shape[1] :]
    return tok.batch_decode(new_tokens, skip_special_tokens=True)


def worker_small(gpu_id: int, shard: pd.DataFrame, out_q: Queue):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    tok, mdl = load_model(SMALL_MODEL, device=gpu_id)
    results = []
    total_batches = (len(shard) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in tqdm(
        range(0, len(shard), BATCH_SIZE),
        total=total_batches,
        desc=f"small gpu{gpu_id}",
        position=gpu_id,
    ):
        batch = shard.iloc[i : i + BATCH_SIZE]
        try:
            texts = generate_batch(
                tok,
                mdl,
                [
                    make_prompt(a, r, b)
                    for a, r, b in zip(
                        batch.dg_name,
                        batch.dg_interactions_name,
                        batch.dg_interactions_description,
                    )
                ],
            )
        except RuntimeError:
            # fallback to per-row on OOM
            texts = []
            for j in range(len(batch)):
                try:
                    t = generate_batch(
                        tok,
                        mdl,
                        [
                            make_prompt(
                                batch.dg_name.iloc[j],
                                batch.dg_interactions_name.iloc[j],
                                batch.dg_interactions_description.iloc[j],
                            )
                        ],
                    )[0]
                except Exception:
                    t = '{"label":"UNSURE","confidence":0}'
                texts.append(t)

        for idx, t in zip(batch.index, texts):
            lab, conf = parse_json_only(t)
            results.append((int(idx), lab, conf, SMALL_MODEL, ""))

    out_q.put(("small_done", gpu_id, results))


def worker_big(gpu_id: int, shard: pd.DataFrame, out_q: Queue):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    tok, mdl = load_model(BIG_MODEL, device=gpu_id)
    results = []
    total_batches = (len(shard) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in tqdm(
        range(0, len(shard), BATCH_SIZE),
        total=total_batches,
        desc=f"big gpu{gpu_id}",
        position=gpu_id,
    ):
        batch = shard.iloc[i : i + BATCH_SIZE]
        try:
            texts = generate_batch(
                tok,
                mdl,
                [
                    make_prompt(a, r, b)
                    for a, r, b in zip(
                        batch.dg_name,
                        batch.dg_interactions_name,
                        batch.dg_interactions_description,
                    )
                ],
            )
        except Exception:
            texts = ['{"label":"UNSURE","confidence":0}'] * len(batch)
        for idx, t in zip(batch.index, texts):
            lab, conf = parse_json_only(t)
            results.append((int(idx), lab, conf, BIG_MODEL, ""))

    out_q.put(("big_done", gpu_id, results))


def split_dataframe(df: pd.DataFrame, n: int) -> List[pd.DataFrame]:
    step = math.ceil(len(df) / n)
    return [df.iloc[i : i + step].copy() for i in range(0, len(df), step)]


def run_multi_gpu(df: pd.DataFrame, gpu_ids: List[int]) -> pd.DataFrame:
    ctx = get_context("spawn")
    q = ctx.Queue()

    # pass 1: small model on all GPUs (data parallel)
    shards = split_dataframe(df, len(gpu_ids))
    procs = []
    for gpu_id, shard in zip(gpu_ids, shards):
        p = ctx.Process(target=worker_small, args=(gpu_id, shard, q), daemon=True)
        p.start()
        procs.append(p)

    res_small = {}
    finished = 0
    while finished < len(procs):
        tag, gpu, results = q.get()
        if tag == "small_done":
            for idx, lab, conf, m, err in results:
                res_small[idx] = (lab, conf, m, err)
            finished += 1

    for p in procs:
        p.join()

    # Decide which rows to escalate
    to_escalate_idx = [
        i for i, (lab, conf, _, _) in res_small.items() if conf < CONF_THRESHOLD
    ]
    if not to_escalate_idx:
        out = df.copy()
        out["label"] = [res_small[i][0] for i in range(len(df))]
        out["confidence"] = [res_small[i][1] for i in range(len(df))]
        out["model_used"] = [res_small[i][2] for i in range(len(df))]
        out["error"] = [res_small[i][3] for i in range(len(df))]
        return out

    # pass 2: big model, reuse GPUs (or specify a different subset)
    df_big = df.loc[to_escalate_idx].copy()
    shards_big = split_dataframe(df_big, len(gpu_ids))
    procs = []
    for gpu_id, shard in zip(gpu_ids, shards_big):
        p = ctx.Process(target=worker_big, args=(gpu_id, shard, q), daemon=True)
        p.start()
        procs.append(p)

    res_big = {}
    finished = 0
    while finished < len(procs):
        tag, gpu, results = q.get()
        if tag == "big_done":
            for idx, lab, conf, m, err in results:
                res_big[idx] = (lab, conf, m, err)
            finished += 1
    for p in procs:
        p.join()

    # merge
    out = df.copy()
    labels, confs, models, errs = [], [], [], []
    for i in range(len(df)):
        if i in res_big:
            lab, conf, m, err = res_big[i]
        else:
            lab, conf, m, err = res_small[i]
        labels.append(lab)
        confs.append(conf)
        models.append(m)
        errs.append(err)

    out["label"] = labels
    out["confidence"] = confs
    out["model_used"] = models
    out["error"] = errs
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in",
        required=False,
        dest="inp",
        default="src/data/processed/drugbank_extracted_human_targets_with_triplet.parquet",
    )
    ap.add_argument(
        "--out",
        required=False,
        dest="outp",
        default="src/results/drug_eval_relations_llama_8b_10k.csv",
    )
    ap.add_argument(
        "--gpus",
        # default="0,4,5,6",
        default="3, 7",
        help="Comma-separated GPU ids to use (data parallel)",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=10000,
        required=False,
        help="Limit the number of rows to evaluate",
    )
    args = ap.parse_args()

    df = (
        pd.read_parquet(args.inp)
        if args.inp.endswith(".parquet")
        else pd.read_csv(args.inp)
    )
    df = df.head(args.limit) # TODO: remove this
    assert {"dg_name", "dg_interactions_name", "dg_interactions_description"}.issubset(
        df.columns
    )

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    result = run_multi_gpu(df.reset_index(drop=True), gpu_ids)

    if args.outp.endswith(".parquet"):
        result.to_parquet(args.outp, index=False)
    else:
        result.to_csv(args.outp, index=False)

    print("Model usage:\n", result["model_used"].value_counts(dropna=False))
    print("\nLabel counts:\n", result["label"].value_counts(dropna=False))
