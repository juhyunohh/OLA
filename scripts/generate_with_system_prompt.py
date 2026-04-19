"""
Generate model responses with zero-shot or few-shot system prompts for code-switching.

Usage:
    # Zero-shot prompting
    python -m scripts.generate_with_system_prompt \
        --input_path data/input.csv \
        --output_dir data/responses \
        --prompt_mode zero_shot \
        --backends gpt gemini qwen

    # Few-shot prompting with Korean-English examples
    python -m scripts.generate_with_system_prompt \
        --input_path data/input.csv \
        --output_dir data/responses \
        --prompt_mode few_shot \
        --language_pair ko_en \
        --setting simple \
        --backends gpt gemini qwen

    # Baseline (no system prompt)
    python -m scripts.generate_with_system_prompt \
        --input_path data/input.csv \
        --output_dir data/responses \
        --prompt_mode none \
        --backends gpt gemini qwen
"""

import argparse
import os
import time
from typing import List, Optional

import pandas as pd
from tqdm import tqdm

from utils.models import setup_model, generate_response
from utils.compute_metrics import langid
from utils.PROMPTS.zero_few_shot_prompts import ZERO_SHOT_SYSTEM_PROMPT, get_few_shot_prompt

QUERY_GROUPS = {
    "instr_content": ["InstrFirst", "ContentFirst"],
    "simple": ["codeswitch"],
    "explicit": ["codeswitch_explicit"],
    "cot": ["codeswitch_CoT"],
    "all_codeswitch": ["codeswitch", "codeswitch_explicit", "codeswitch_CoT"],
    "complex_all": [
        "InstrFirst",
        "ContentFirst",
        "ContentFirstWithDirective",
        "InstrFirst_CoT",
        "ContentFirst_CoT",
    ],
    "complex_basic": ["InstrFirst", "ContentFirst"],
    "complex_directive": ["InstrFirstWithDirective", "ContentFirstWithDirective"],
    "complex_cot": ["InstrFirst_CoT", "ContentFirst_CoT"],
}

BACKEND_CONFIGS = {
    "gpt": {"default_model": "gpt-4o-mini", "description": "OpenAI GPT models"},
    "gemini": {"default_model": "gemini-2.5-pro", "description": "Google Gemini models"},
    "qwen": {"default_model": "Qwen/Qwen2.5-32B-Instruct", "description": "Qwen models via vLLM"},
    "exaone": {"default_model": "LGAI-EXAONE/EXAONE-4.0.1-32B", "description": "EXAONE models via vLLM"},
    "deepseek": {"default_model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", "description": "DeepSeek models via vLLM"},
    "aya": {"default_model": "CohereLabs/aya-expanse-32b", "description": "Aya models via vLLM"},
    "qwq": {"default_model": "Qwen/QwQ-32B", "description": "Qwen QwQ models via vLLM"},
    "gemini3": {"default_model": "google/gemini-3-pro-preview", "description": "Google Gemini 3 Pro via OpenRouter"},
    "olmo": {"default_model": "allenai/OLMo-2-1124-32B-Instruct", "description": "OLMo models via vLLM"},
}


def parse_args():
    p = argparse.ArgumentParser(description="Generate responses with zero-shot or few-shot code-switching prompts")
    p.add_argument("--input_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--prompt_mode", choices=["none", "zero_shot", "few_shot"], default="zero_shot")
    p.add_argument("--language_pair", choices=["ko_en", "zh_en"], default="ko_en")
    p.add_argument("--setting", choices=["simple", "complex", "both"], default="simple")
    p.add_argument(
        "--query_group",
        choices=list(QUERY_GROUPS.keys()) + ["custom"],
        default="instr_content",
    )
    p.add_argument("--query_columns", nargs="+")
    p.add_argument(
        "--backends",
        nargs="+",
        default=["gpt", "gemini", "qwen", "exaone"],
        choices=list(BACKEND_CONFIGS.keys()),
    )
    p.add_argument("--models", nargs="+", default=[], help='Format: "backend:model_name"')
    p.add_argument("--api_key", default=os.getenv("OPENAI_API_KEY", ""))
    p.add_argument("--openrouter_api_key", default=os.getenv("OPENROUTER_API_KEY", ""))
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--gpu_ids", nargs="+", type=int, default=[0])
    p.add_argument("--rate_limit_sec", type=float, default=0.2)
    p.add_argument("--max_tokens", type=int, default=30000)
    p.add_argument("--test", action="store_true", help="Process only first 50 samples")
    return p.parse_args()


def _sanitize_filename(name: str) -> str:
    return name.replace(os.sep, "_").replace(" ", "_")


def get_model_configs(args) -> dict:
    model_map = {be: BACKEND_CONFIGS[be]["default_model"] for be in args.backends}
    for model_spec in args.models:
        if ":" not in model_spec:
            raise ValueError(f"Invalid model spec '{model_spec}'. Expected 'backend:model_name'")
        backend, model_name = model_spec.split(":", 1)
        if backend not in BACKEND_CONFIGS:
            raise ValueError(f"Unknown backend '{backend}'")
        if backend not in args.backends:
            args.backends.append(backend)
        model_map[backend] = model_name
    return model_map


def get_system_prompt(args) -> Optional[str]:
    if args.prompt_mode == "zero_shot":
        return ZERO_SHOT_SYSTEM_PROMPT
    elif args.prompt_mode == "few_shot":
        return get_few_shot_prompt(args.language_pair, args.setting)
    return None


def build_output_path(args, model_configs: dict) -> str:
    os.makedirs(args.output_dir, exist_ok=True)
    models_part = "+".join(_sanitize_filename(model_configs[be].split("/")[-1]) for be in args.backends)
    input_stem = os.path.splitext(os.path.basename(args.input_path))[0]
    prompt_suffix = f"_{args.prompt_mode}"
    if args.prompt_mode == "few_shot":
        prompt_suffix += f"_{args.language_pair}_{args.setting}"
    test_suffix = "_test" if args.test else ""
    return os.path.join(args.output_dir, f"{input_stem}_resps_{models_part}{prompt_suffix}{test_suffix}.csv")


def build_models(args, model_configs: dict):
    models = {}
    for be in args.backends:
        if be in ("gpt", "gemini", "gemini3"):
            models[be] = (None, None)
            continue
        args_dict = vars(args).copy()
        args_dict["backend"] = be
        args_dict["model_name"] = model_configs[be]
        models[be] = setup_model(argparse.Namespace(**args_dict))
    return models


def get_query_columns(df: pd.DataFrame, args) -> List[str]:
    cols = args.query_columns if args.query_group == "custom" else QUERY_GROUPS[args.query_group]
    if not cols:
        raise ValueError("When --query_group=custom you must supply --query_columns")
    for c in cols:
        if c not in df.columns:
            raise KeyError(f"Column '{c}' not found in input CSV")
    return cols


def expand_queries(df: pd.DataFrame, query_cols: List[str]) -> pd.DataFrame:
    rows = []
    for idx, r in df.iterrows():
        for qc in query_cols:
            q = str(r[qc]) if pd.notna(r[qc]) else ""
            if not q.strip():
                continue
            rows.append({
                **{k: r[k] for k in df.columns if k not in query_cols},
                "row_id": idx,
                "query_col": qc,
                "query": q.strip(),
            })
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    model_configs = get_model_configs(args)
    system_prompt = get_system_prompt(args)

    print(f"[INFO] Prompt mode: {args.prompt_mode}")
    if system_prompt:
        print(f"[INFO] System prompt length: {len(system_prompt)} chars")
    print("[INFO] Backends and models:")
    for be in args.backends:
        print(f"  - {be}: {model_configs[be]}")

    output_path = build_output_path(args, model_configs)
    print(f"[INFO] Output: {output_path}")

    raw_df = pd.read_csv(args.input_path)
    if args.test:
        raw_df = raw_df.head(50)
        print("[INFO] Test mode: using first 50 samples")

    query_cols = get_query_columns(raw_df, args)
    df_q = expand_queries(raw_df, query_cols)
    if df_q.empty:
        print("[WARN] No queries assembled. Exiting.")
        return

    # Resume from existing output
    file_exists = os.path.exists(output_path)
    if file_exists:
        try:
            prev = pd.read_csv(output_path)
            if {"row_id", "query_col"}.issubset(prev.columns):
                done = set(zip(prev["row_id"].astype(str), prev["query_col"].astype(str)))
                df_q = df_q[~df_q.apply(lambda r: (str(r["row_id"]), str(r["query_col"])) in done, axis=1)]
                print(f"[INFO] Resuming: {len(done)} done, {len(df_q)} remaining.")
        except pd.errors.EmptyDataError:
            pass

    if df_q.empty:
        print("[INFO] Nothing new to process.")
        return

    if args.gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, args.gpu_ids))
    models = build_models(args, model_configs)

    for be in args.backends:
        df_q[f"resp_{be}"] = ""
        df_q[f"resp_lang_{be}"] = ""

    meta_cols = [k for k in raw_df.columns if k not in query_cols]
    out_cols = meta_cols + ["row_id", "query_col", "query"]
    for be in args.backends:
        out_cols += [f"resp_{be}", f"resp_lang_{be}"]

    write_header = not file_exists

    for idx, row in tqdm(df_q.iterrows(), total=len(df_q)):
        query = row["query"]
        for be in args.backends:
            model, samp = models[be]
            be_args = argparse.Namespace(**{**vars(args), "backend": be, "model_name": model_configs[be]})
            resp = generate_response(query, be_args, model, samp, system_prompt=system_prompt).replace("\n", " ")
            if "</think>" in resp:
                resp = resp.split("</think>")[-1].strip()
            df_q.at[idx, f"resp_{be}"] = resp
            df_q.at[idx, f"resp_lang_{be}"] = langid(resp)
            time.sleep(args.rate_limit_sec)

        df_q.loc[[idx], out_cols].to_csv(
            output_path, mode="a" if file_exists else "w",
            header=write_header, index=False, encoding="utf-8", lineterminator="\n",
        )
        file_exists = True
        write_header = False

    print(f"[INFO] Done. Output: {output_path}")


if __name__ == "__main__":
    main()
