import argparse
import re
import os
import sys
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from utils.compute_metrics import langid, langid_single


# ---------------------------------------------------------------------------
# CoT response parsing
# ---------------------------------------------------------------------------

def parse_cot_response(response_text):
    if not isinstance(response_text, str) or not response_text.strip():
        return None, None

    text = response_text.strip()

    if text.startswith("```"):
        first_newline = text.find('\n')
        if first_newline != -1:
            text = text[first_newline:].strip()
        else:
            text = text[3:].strip()
    if text.endswith("```"):
        text = text[:-3].strip()

    def normalize_value(val):
        if val is None:
            return None
        if isinstance(val, list):
            return " ".join(str(item) for item in val)
        if isinstance(val, dict):
            return json.dumps(val, ensure_ascii=False)
        return str(val)

    # Method 1: direct JSON parse
    try:
        data = json.loads(text)
        if isinstance(data, list) and data:
            data = data[0]
        if isinstance(data, dict):
            return normalize_value(data.get("thought")), normalize_value(data.get("answer"))
    except json.JSONDecodeError:
        pass

    # Method 2: extract JSON from surrounding text
    for start_ch, end_ch in [('{', '}'), ('[', ']')]:
        s = text.find(start_ch)
        e = text.rfind(end_ch)
        if s != -1 and e > s:
            try:
                data = json.loads(text[s:e+1])
                if isinstance(data, list) and data:
                    data = data[0]
                if isinstance(data, dict):
                    return normalize_value(data.get("thought")), normalize_value(data.get("answer"))
            except json.JSONDecodeError:
                pass

    # Method 3: scan all JSON objects (handles reasoning text before JSON)
    depth, start_idx, candidates = 0, None, []
    for i, ch in enumerate(text):
        if ch == '{':
            if depth == 0:
                start_idx = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start_idx is not None:
                candidates.append(text[start_idx:i+1])
                start_idx = None
    for candidate in reversed(candidates):
        try:
            data = json.loads(candidate)
            if isinstance(data, dict) and ('thought' in data or 'answer' in data):
                return normalize_value(data.get("thought")), normalize_value(data.get("answer"))
        except json.JSONDecodeError:
            continue

    # Method 4: regex fallback
    thought_m = re.search(r'"thought"\s*:\s*"([^"]*)"', text)
    answer_m = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', text, re.DOTALL)
    thought = thought_m.group(1) if thought_m else None
    answer = answer_m.group(1).replace('\\n', '\n').replace('\\"', '"') if answer_m else None
    return thought, answer


# ---------------------------------------------------------------------------
# Language direction detection
# ---------------------------------------------------------------------------

_COMPLEX_PATTERNS = [
    (re.compile(r"KO_Instruction_EN_Content", re.IGNORECASE), "ko", "en"),
    (re.compile(r"EN_Instruction_KO_Content", re.IGNORECASE), "en", "ko"),
    (re.compile(r"Instr_KO_Content_En", re.IGNORECASE), "ko", "en"),
    (re.compile(r"Instr_En_Content_KO", re.IGNORECASE), "en", "ko"),
]

_SIMPLE_PATTERNS = [
    (re.compile(r"EN_Matrix", re.IGNORECASE), "en"),
    (re.compile(r"KO_Matrix", re.IGNORECASE), "ko"),
    (re.compile(r"([a-z]{2})_matrix_resps", re.IGNORECASE), None),  # old pattern
]


def detect_complex_direction(fname, instr_lang=None, content_lang=None):
    if instr_lang and content_lang:
        return instr_lang, content_lang
    for pattern, il, cl in _COMPLEX_PATTERNS:
        if pattern.search(fname):
            return il, cl
    raise ValueError(
        f"Cannot detect language direction from '{os.path.basename(fname)}'. "
        "Use --instr_lang and --content_lang."
    )


def detect_simple_matrix_lang(fname, matrix_lang=None):
    if matrix_lang:
        return matrix_lang
    for pattern, lang in _SIMPLE_PATTERNS:
        m = pattern.search(fname)
        if m:
            return lang if lang else m.group(1).lower()
    raise ValueError(
        f"Cannot detect matrix language from '{os.path.basename(fname)}'. "
        "Use --matrix_lang."
    )


# ---------------------------------------------------------------------------
# Script-based language detection helpers
# ---------------------------------------------------------------------------

_HANGUL_RE = re.compile(r"[\u1100-\u11FF\u3130-\u318F\uAC00-\uD7AF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_SCRIPT_PATTERNS = {
    "zh": re.compile(r"[\u4E00-\u9FFF]"),
    "ja": re.compile(r"[\u3040-\u30FF]"),
    "ru": re.compile(r"[\u0400-\u04FF]"),
    "ar": re.compile(r"[\u0600-\u06FF]"),
    "he": re.compile(r"[\u0590-\u05FF]"),
    "el": re.compile(r"[\u0370-\u03FF]"),
    "hi": re.compile(r"[\u0900-\u097F]"),
    "th": re.compile(r"[\u0E00-\u0E7F]"),
    "ko": _HANGUL_RE,
}


def detect_other_langs(text, exclude_langs=None):
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)
    exclude_langs = set(exclude_langs or [])
    found = set()
    for code, pattern in _SCRIPT_PATTERNS.items():
        if code not in exclude_langs and pattern.search(text):
            found.add(code)
    return sorted(found)


# ---------------------------------------------------------------------------
# Error type analysis
# ---------------------------------------------------------------------------

def analyze_response_error_type(response, expected_lang, detected_lang, ignore_langs=None):
    """
    Categorize the language error type of a response.

    Returns one of:
        correct              — all good
        wrong_from_start     — starts wrong and stays wrong
        wrong_start_recovered — starts wrong but majority recovers
        wrong_from_middle    — starts correctly, switches and stays wrong
        sentence_level_error — sporadic wrong sentences, mostly recovers
        char_level_error     — sentence-level correct, but wrong-script chars present
    """
    if not isinstance(response, str) or not response.strip():
        return "correct"

    exclude_list = [expected_lang] + (ignore_langs or [])

    sentences = [
        s.strip() for s in re.split(r'[.!?。！？\n]+', response)
        if s.strip() and len(s.strip()) >= 20 and not re.match(r'^[\-#*\s\d.]+$', s.strip())
    ]

    if not sentences:
        return "correct" if detected_lang == expected_lang else "wrong_from_start"

    sentence_langs = []
    for sent in sentences:
        lang = langid_single(sent.replace('\n', ' ').replace('\r', ' '))
        sentence_langs.append(expected_lang if lang == 'unknown' else lang)

    first_is_correct = sentence_langs[0] == expected_lang

    if not first_is_correct:
        correct_count = sum(1 for l in sentence_langs if l == expected_lang)
        wrong_count = len(sentence_langs) - correct_count
        if detected_lang == expected_lang or correct_count > wrong_count:
            return "wrong_start_recovered"
        return "wrong_from_start"

    first_wrong_idx = next((i for i, l in enumerate(sentence_langs) if l != expected_lang), None)

    if first_wrong_idx is None:
        for sent in sentences:
            if detect_other_langs(sent, exclude_langs=exclude_list):
                return "char_level_error"
        return "correct"

    remaining = sentence_langs[first_wrong_idx:]
    wrong_after = sum(1 for l in remaining if l != expected_lang)
    correct_after = len(remaining) - wrong_after

    if correct_after == 0 or wrong_after > correct_after:
        return "wrong_from_middle"

    if ignore_langs:
        real_errors = [l for l in sentence_langs if l != expected_lang and l not in ignore_langs]
        if not real_errors:
            for sent in sentences:
                if detect_other_langs(sent, exclude_langs=exclude_list):
                    return "char_level_error"
            return "correct"

    return "sentence_level_error"


# ---------------------------------------------------------------------------
# Backend / variation extraction
# ---------------------------------------------------------------------------

def extract_backends_and_variations(columns):
    variations = set()
    for col in columns:
        if col.startswith("resp_lang_"):
            parts = col.split("_")
            if len(parts) >= 3 and parts[2] in ("low", "high"):
                variations.add(parts[2])
    variations = sorted(variations) if variations else [None]

    backends_by_var = {}
    for var in variations:
        backends_by_var[var] = []
        if var is None:
            for col in columns:
                if col.startswith("resp_lang_") and not any(
                    col.startswith(f"resp_lang_{v}_") for v in ["low", "high"]
                ):
                    backends_by_var[var].append(col.split("resp_lang_")[1])
        else:
            prefix = f"resp_lang_{var}_"
            for col in columns:
                if col.startswith(prefix):
                    backends_by_var[var].append(col.split(prefix)[1])

    return backends_by_var


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_error_type_distribution(df, backends, var_suffix, output_dir, stem):
    RESPONSE_CORRECT = ['correct', 'char_level_error', 'sentence_level_error', 'wrong_start_recovered']
    RESPONSE_INCORRECT = ['wrong_from_middle', 'wrong_from_start']
    COLOR_MAP = {
        'correct': '#2ecc71',
        'char_level_error': '#3498db',
        'sentence_level_error': '#f39c12',
        'wrong_start_recovered': '#9b59b6',
        'wrong_from_middle': '#e67e22',
        'wrong_from_start': '#e74c3c',
    }

    error_data = []
    for be in backends:
        error_type_col = f"response_error_type{var_suffix}_{be}"
        lang_col = f"resp_lang{var_suffix}_{be}"
        if error_type_col not in df.columns:
            continue
        valid = df[df[lang_col] != 'unknown'] if lang_col in df.columns else df
        counts = valid[error_type_col].value_counts()
        total = counts.sum()
        for et in RESPONSE_CORRECT + RESPONSE_INCORRECT:
            cnt = counts.get(et, 0)
            error_data.append({
                'model': be, 'error_type': et,
                'percentage': cnt / total * 100 if total else 0,
                'response_level': 'correct' if et in RESPONSE_CORRECT else 'incorrect',
            })

    if not error_data:
        print("[WARN] No error type data to plot.")
        return

    error_df = pd.DataFrame(error_data)

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(max(5.5, len(backends) * 1.2), 3.5))
    x_pos = np.arange(len(backends))
    bar_width = 0.65
    cumulative = {be: 0 for be in backends}

    for et_list, hatch in [(RESPONSE_CORRECT, None), (RESPONSE_INCORRECT, '///')]:
        for et in et_list:
            heights = [error_df[(error_df['model'] == be) & (error_df['error_type'] == et)]['percentage'].values[0]
                       if len(error_df[(error_df['model'] == be) & (error_df['error_type'] == et)]) else 0
                       for be in backends]
            bottoms = [cumulative[be] for be in backends]
            kw = dict(label=et.replace('_', ' ').title(), color=COLOR_MAP[et], edgecolor='white', linewidth=0.8)
            if hatch:
                kw['hatch'] = hatch
            ax.bar(x_pos, heights, bar_width, bottom=bottoms, **kw)
            for i, be in enumerate(backends):
                cumulative[be] += heights[i]

    ax.set_xticks(x_pos)
    ax.set_xticklabels(backends, ha='center', fontsize=10)
    ax.set_ylabel('Percentage (%)', fontsize=11, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5)

    handles, labels = ax.get_legend_handles_labels()
    n_correct = len(RESPONSE_CORRECT)
    all_labels = ([f"{l} (✓)" for l in labels[:n_correct]] +
                  [f"{l} (✗)" for l in labels[n_correct:]])
    ax.legend(handles, all_labels, loc='lower center', bbox_to_anchor=(0.5, 1.02),
              ncol=3, frameon=True, fontsize=9)

    plt.tight_layout()
    for ext in ('png', 'pdf'):
        path = os.path.join(output_dir, f"{stem}_error_types_stacked.{ext}")
        plt.savefig(path, dpi=300 if ext == 'png' else None, bbox_inches='tight',
                    format=ext if ext == 'pdf' else None)
        print(f"[PLOT] Saved: {path}")
    plt.close()


# ---------------------------------------------------------------------------
# Accuracy helper
# ---------------------------------------------------------------------------

def compute_acc(sub, backends, var_suffix):
    accs = {}
    for be in backends:
        lang_col = f"resp_lang{var_suffix}_{be}"
        valid = sub[sub[lang_col] != 'unknown'] if lang_col in sub.columns else sub
        if len(valid):
            accs[be] = (valid[lang_col] == valid["target_lang"]).sum() / len(valid)
        else:
            accs[be] = 0.0
    return accs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Response CSV from generate_*.py")
    p.add_argument("--query_group", choices=["complex", "simple"], required=True)
    p.add_argument("--instr_lang", default=None, help="(complex) Instruction language, e.g. 'en'. Auto-detected from filename.")
    p.add_argument("--content_lang", default=None, help="(complex) Content language, e.g. 'ko'. Auto-detected from filename.")
    p.add_argument("--matrix_lang", default=None, help="(simple) Matrix language, e.g. 'en'. Auto-detected from filename.")
    p.add_argument("--split_by_query_col", action="store_true")
    p.add_argument("--analyze", action="store_true", help="Detailed error analysis")
    p.add_argument("--plot", action="store_true", help="Generate stacked bar chart of error types")
    p.add_argument("--ignore_langs", default="", help="Comma-separated language codes to ignore in detection")
    p.add_argument("--exclude_both", action="store_true", help="Exclude rows where expected_lang='both'")
    p.add_argument("--common_only", action="store_true", help="Only evaluate rows where all models have responses")
    args = p.parse_args()

    ignore_langs = [x.strip() for x in args.ignore_langs.split(",") if x.strip()]
    if ignore_langs:
        print(f"[INFO] Ignoring languages: {ignore_langs}")

    df = pd.read_csv(args.input)
    input_dir = os.path.dirname(args.input)
    input_stem = os.path.splitext(os.path.basename(args.input))[0]

    if args.exclude_both and "expected_lang" in df.columns:
        before = len(df)
        df = df[~df["expected_lang"].str.lower().isin(["both"])]
        print(f"[INFO] Excluded {before - len(df)} rows with expected_lang='both'")

    if args.common_only:
        resp_cols = [c for c in df.columns if c.startswith("resp_") and not c.startswith("resp_lang_")]
        if resp_cols:
            mask = df[resp_cols].notna().all(axis=1)
            print(f"[INFO] common_only: {mask.sum()}/{len(df)} rows have all model responses")
            df = df[mask].copy()

    # Set target_lang column
    if args.query_group == "simple":
        matrix_lang = detect_simple_matrix_lang(args.input, args.matrix_lang)
        print(f"[INFO] Simple mode — matrix language: {matrix_lang}")
        df["target_lang"] = matrix_lang
    else:
        inst_lang, cont_lang = detect_complex_direction(args.input, args.instr_lang, args.content_lang)
        print(f"[INFO] Complex mode — instruction: {inst_lang}, content: {cont_lang}")
        df["target_lang"] = df["expected_lang"].map({"Instruction": inst_lang, "Content": cont_lang})

    backends_by_var = extract_backends_and_variations(df.columns)

    # CoT processing
    if "query_col" in df.columns:
        cot_mask = df["query_col"].str.contains("CoT", na=False)
        if cot_mask.sum() > 0:
            print(f"\n[INFO] Processing {cot_mask.sum()} CoT rows...")
            resp_cols = [c for c in df.columns if c.startswith("resp_") and not c.startswith("resp_lang")]
            for resp_col in resp_cols:
                be_name = resp_col.replace("resp_", "")
                thought_col, answer_col = f"thought_{be_name}", f"answer_{be_name}"
                thought_lang_col, answer_lang_col = f"thought_lang_{be_name}", f"answer_lang_{be_name}"
                df[thought_col] = df[answer_col] = df[thought_lang_col] = df[answer_lang_col] = None

                for idx in df[cot_mask].index:
                    thought, answer = parse_cot_response(df.at[idx, resp_col])
                    df.at[idx, thought_col] = thought
                    df.at[idx, answer_col] = answer
                    if thought:
                        df.at[idx, thought_lang_col] = langid(thought)
                    if answer:
                        df.at[idx, answer_lang_col] = langid(answer)

                lang_col = f"resp_lang_{be_name}"
                if lang_col in df.columns:
                    valid = df[answer_lang_col].notna()
                    df.loc[cot_mask & valid, lang_col] = df.loc[cot_mask & valid, answer_lang_col]

                n_parsed = df.loc[cot_mask, answer_col].notna().sum()
                print(f"  {be_name}: {n_parsed}/{cot_mask.sum()} parsed")

    # Per-variation processing
    for variation, backends in backends_by_var.items():
        var_suffix = f"_{variation}" if variation else ""

        for be in backends:
            lang_col = f"resp_lang{var_suffix}_{be}"
            resp_col = f"resp{var_suffix}_{be}"

            if lang_col in df.columns:
                nan_mask = df[lang_col].isna() | (df[lang_col].astype(str).isin(["", "nan"]))
                if nan_mask.any():
                    print(f"[WARN] {nan_mask.sum()} missing resp_lang values for {be} → set to 'unknown'")
                    df.loc[nan_mask, lang_col] = "unknown"
                df[f"response_correct{var_suffix}_{be}"] = (df[lang_col] == df["target_lang"]).map({True: "correct", False: "incorrect"})

            if lang_col in df.columns and resp_col in df.columns:
                df[f"response_error_type{var_suffix}_{be}"] = df.apply(
                    lambda r: analyze_response_error_type(
                        r[resp_col], r["target_lang"], r[lang_col], ignore_langs=ignore_langs
                    ), axis=1
                )
                df[f"word_offending_langs{var_suffix}_{be}"] = df[resp_col].apply(
                    lambda t: ",".join(detect_other_langs(t, exclude_langs=ignore_langs))
                )
                df[f"word_correct{var_suffix}_{be}"] = df[f"word_offending_langs{var_suffix}_{be}"].apply(
                    lambda s: "correct" if not s else "incorrect"
                )

        # Aggregate across backends
        if len(backends) == 1:
            be = backends[0]
            for suffix_col in ("response_correct", "response_error_type", "word_correct", "word_offending_langs"):
                df[f"{suffix_col}{var_suffix}"] = df[f"{suffix_col}{var_suffix}_{be}"]
        elif len(backends) > 1:
            error_priority = {"wrong_from_start": 4, "wrong_from_middle": 3,
                              "sentence_level_error": 2, "char_level_error": 1, "correct": 0}
            per_correct = [f"response_correct{var_suffix}_{be}" for be in backends]
            df[f"response_correct{var_suffix}"] = df[per_correct].apply(
                lambda r: "correct" if all(v == "correct" for v in r) else "incorrect", axis=1
            )
            per_error = [f"response_error_type{var_suffix}_{be}" for be in backends]
            df[f"response_error_type{var_suffix}"] = df[per_error].apply(
                lambda r: max((v for v in r if isinstance(v, str) and v),
                              key=lambda x: error_priority.get(x, 0), default="correct"), axis=1
            )

    # Save evaluated CSV
    eval_out = os.path.join(input_dir, f"{input_stem}_evaluated.csv")
    try:
        df.to_csv(eval_out, index=False)
        print(f"\n[INFO] Saved evaluated CSV: {eval_out}")
    except Exception as e:
        print(f"[WARN] Could not save evaluated CSV: {e}")

    # Print accuracy
    for variation, backends in backends_by_var.items():
        var_suffix = f"_{variation}" if variation else ""
        var_label = f" [{variation}]" if variation else ""
        print(f"\n{'='*60}\nOVERALL ACCURACY{var_label}\n{'='*60}")

        if "query_col" in df.columns:
            rows = []
            for qc, sub in df.groupby("query_col"):
                accs = compute_acc(sub, backends, var_suffix)
                row = {"query_col": qc, "count": len(sub)}
                for be in backends:
                    row[f"acc_{be}"] = round(accs[be] * 100, 2)
                rows.append(row)
            acc_df = pd.DataFrame(rows)
            print("\n=== BY QUERY_COL ===")
            print(acc_df.to_string(index=False))
            acc_df.to_csv(os.path.join(input_dir, f"{input_stem}_accuracy_by_query_col.csv"), index=False)

            if args.query_group == "complex":
                agg_groups = {
                    "basic_avg": ["ContentFirst", "InstrFirst"],
                    "directive_avg": ["ContentFirstWithDirective", "InstrFirstWithDirective"],
                    "cot_avg": ["ContentFirst_CoT", "InstrFirst_CoT"],
                }
                unique_qcs = df["query_col"].unique()
                present = {g: qcs for g, qcs in agg_groups.items()
                           if all(q in unique_qcs for q in qcs)}
                if present:
                    print(f"\n=== AGGREGATED (ContentFirst + InstrFirst avg) ===")
                    agg_rows = []
                    for g, qcs in present.items():
                        sub = df[df["query_col"].isin(qcs)]
                        accs = compute_acc(sub, backends, var_suffix)
                        row = {"group": g, "count": len(sub)}
                        for be in backends:
                            row[f"acc_{be}"] = round(accs[be] * 100, 2)
                        agg_rows.append(row)
                    print(pd.DataFrame(agg_rows).to_string(index=False))

        print("\n=== OVERALL ===")
        for be, a in compute_acc(df, backends, var_suffix).items():
            print(f"  {be}: {a:.2%}")

    # Detailed analysis
    if args.analyze:
        out_lines = []
        def out(s=""):
            out_lines.append(s)
            print(s)

        for variation, backends in backends_by_var.items():
            var_suffix = f"_{variation}" if variation else ""
            out(f"\n{'='*60}\nDETAILED ANALYSIS{' [' + variation + ']' if variation else ''}\n{'='*60}")

            out("\n===== ERROR TYPE DISTRIBUTION =====")
            for be in backends:
                et_col = f"response_error_type{var_suffix}_{be}"
                lang_col = f"resp_lang{var_suffix}_{be}"
                if et_col not in df.columns:
                    continue
                valid = df[df[lang_col] != 'unknown'] if lang_col in df.columns else df
                counts = valid[et_col].value_counts(dropna=False)
                total = counts.sum()
                out(f"\nBackend: {be} (n={total})")
                for et in ['correct', 'char_level_error', 'sentence_level_error',
                           'wrong_start_recovered', 'wrong_from_middle', 'wrong_from_start']:
                    cnt = counts.get(et, 0)
                    marker = "✓" if et in ('correct', 'char_level_error', 'sentence_level_error', 'wrong_start_recovered') else "✗"
                    out(f"  {marker} {et}: {cnt} ({cnt/total:.2%})")

            out("\n===== LANGID DISTRIBUTION =====")
            for be in backends:
                lang_col = f"resp_lang{var_suffix}_{be}"
                counts = df[lang_col].value_counts(dropna=False)
                valid_total = counts[counts.index != 'unknown'].sum()
                out(f"\nBackend: {be}")
                for lang, cnt in counts.items():
                    base = valid_total if lang != 'unknown' else counts.sum()
                    out(f"  {lang}: {cnt} ({cnt/base:.2%})")

            out("\n===== MISMATCH DISTRIBUTION =====")
            for be in backends:
                lang_col = f"resp_lang{var_suffix}_{be}"
                mism = df[df[lang_col] != df["target_lang"]][lang_col]
                if len(mism):
                    out(f"\nBackend: {be} — {len(mism)} mismatches\n{mism.value_counts().to_string()}")

            out("\n===== CONFUSION MATRIX =====")
            for be in backends:
                cm = pd.crosstab(df["target_lang"], df[f"resp_lang{var_suffix}_{be}"], normalize="index")
                out(f"\nBackend: {be}\n{cm}")

            if "query_col" in df.columns:
                out("\n===== ERROR TYPE BY QUERY_COL =====")
                for qc, sub in df.groupby("query_col"):
                    out(f"\n-- {qc} (n={len(sub)}) --")
                    for be in backends:
                        et_col = f"response_error_type{var_suffix}_{be}"
                        lang_col = f"resp_lang{var_suffix}_{be}"
                        if et_col in sub.columns:
                            valid = sub[sub[lang_col] != 'unknown'] if lang_col in sub.columns else sub
                            counts = valid[et_col].value_counts(normalize=True).mul(100).round(1)
                            out(f"  {be}: {counts.to_dict()}")

            if len(backends) > 1:
                out("\n===== CROSS-BACKEND DISAGREEMENT =====")
                from itertools import combinations
                for a, b in combinations(backends, 2):
                    diff = (df[f"resp_lang{var_suffix}_{a}"] != df[f"resp_lang{var_suffix}_{b}"]).mean()
                    out(f"{a} vs {b}: {diff:.2%} disagreement")

            # CoT thought_lang analysis
            if "query_col" in df.columns:
                cot_mask = df["query_col"].str.contains("CoT", na=False)
                if cot_mask.sum() > 0:
                    out("\n===== COT: THOUGHT LANGUAGE vs ACCURACY =====")
                    for be in backends:
                        tl_col = f"thought_lang_{be}"
                        al_col = f"answer_lang_{be}"
                        if tl_col not in df.columns:
                            continue
                        cot_df = df[cot_mask & df[tl_col].notna()].copy()
                        if len(cot_df) == 0:
                            continue
                        lang_col = f"resp_lang{var_suffix}_{be}"
                        cot_df["answer_correct"] = (
                            cot_df[al_col] if al_col in cot_df.columns else cot_df[lang_col]
                        ) == cot_df["target_lang"]

                        out(f"\nBackend: {be} (n={len(cot_df)})")
                        dist = cot_df[tl_col].value_counts()
                        for tl, cnt in dist.items():
                            sub = cot_df[cot_df[tl_col] == tl]
                            acc = sub["answer_correct"].mean() * 100
                            out(f"  thought={tl} ({cnt}): {acc:.1f}% correct")

                        if dist.nunique() > 1:
                            en_encoded = cot_df[tl_col].map({"en": 1, "ko": 0})
                            r = en_encoded.corr(cot_df["answer_correct"].astype(int))
                            out(f"  Correlation thought_lang(en=1,ko=0) ↔ correct: r={r:.3f}")

        analyzed_out = os.path.join(input_dir, f"{input_stem}_analyzed.txt")
        try:
            with open(analyzed_out, "w", encoding="utf-8") as f:
                f.write("\n".join(out_lines) + "\n")
            print(f"\n[INFO] Saved analysis: {analyzed_out}")
        except Exception as e:
            print(f"[WARN] Could not save analysis: {e}")

    # Plots
    if args.plot:
        for variation, backends in backends_by_var.items():
            var_suffix = f"_{variation}" if variation else ""
            if "query_col" in df.columns:
                qc_vals = df["query_col"].unique()
                simple_vals = [v for v in ["codeswitch", "codeswitch_explicit", "codeswitch_CoT"] if v in qc_vals]
                complex_groups = {
                    "basic": ["ContentFirst", "InstrFirst"],
                    "directive": ["ContentFirstWithDirective", "InstrFirstWithDirective"],
                    "cot": ["ContentFirst_CoT", "InstrFirst_CoT"],
                }
                complex_present = any(v in qc_vals for vs in complex_groups.values() for v in vs)

                if simple_vals and not complex_present:
                    for qc_val in simple_vals:
                        sub = df[df["query_col"] == qc_val].copy()
                        plot_error_type_distribution(sub, backends, var_suffix, input_dir, f"{input_stem}_{qc_val}")
                elif complex_present:
                    for g, qcs in complex_groups.items():
                        existing = [q for q in qcs if q in qc_vals]
                        if existing:
                            sub = df[df["query_col"].isin(existing)].copy()
                            plot_error_type_distribution(sub, backends, var_suffix, input_dir, f"{input_stem}_{g}")
                    plot_error_type_distribution(df, backends, var_suffix, input_dir, input_stem)
            else:
                plot_error_type_distribution(df, backends, var_suffix, input_dir, input_stem)


if __name__ == "__main__":
    main()
