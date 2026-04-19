import argparse
import re
import os
import pandas as pd


_NAMING_PATTERNS = [
    # OLA dataset naming: EN_Instruction_KO_Content, KO_Instruction_EN_Content
    (re.compile(r"KO_Instruction_EN_Content", re.IGNORECASE), "ko", "en"),
    (re.compile(r"EN_Instruction_KO_Content", re.IGNORECASE), "en", "ko"),
    # Alternative naming: Instr_Ko_Content_En, Instr_En_Content_Ko
    (re.compile(r"Instr_Ko_Content_En", re.IGNORECASE), "ko", "en"),
    (re.compile(r"Instr_En_Content_Ko", re.IGNORECASE), "en", "ko"),
]

_SCRIPT_PATTERNS = {
    "zh": re.compile(r"[\u4E00-\u9FFF]"),
    "ja": re.compile(r"[\u3040-\u30FF]"),
    "ru": re.compile(r"[\u0400-\u04FF]"),
    "ar": re.compile(r"[\u0600-\u06FF]"),
    "he": re.compile(r"[\u0590-\u05FF]"),
    "el": re.compile(r"[\u0370-\u03FF]"),
    "hi": re.compile(r"[\u0900-\u097F]"),
    "th": re.compile(r"[\u0E00-\u0E7F]"),
}


def detect_direction(fname, instr_lang=None, content_lang=None):
    if instr_lang and content_lang:
        return instr_lang, content_lang
    for pattern, il, cl in _NAMING_PATTERNS:
        if pattern.search(fname):
            return il, cl
    raise ValueError(
        f"Could not detect language direction from filename '{os.path.basename(fname)}'. "
        "Use --instr_lang and --content_lang to specify explicitly."
    )


def detect_other_langs(text):
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)
    found = set()
    for code, pattern in _SCRIPT_PATTERNS.items():
        if pattern.search(text):
            found.add(code)
    return sorted(found)


def compute_acc(sub, backends, inst_lang, cont_lang):
    accs = {}
    for be in backends:
        ok = []
        for _, r in sub.iterrows():
            exp = r["expected_lang"]
            pred = r[f"resp_lang_{be}"]
            if exp == "Instruction":
                ok.append(pred == inst_lang)
            elif exp == "Content":
                ok.append(pred == cont_lang)
            else:
                ok.append(False)
        accs[be] = sum(ok) / len(ok) if ok else 0.0
    return accs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Response CSV file from generate_*.py")
    p.add_argument("--instr_lang", default=None, help="Instruction language code (e.g. 'en', 'ko'). Auto-detected from filename if omitted.")
    p.add_argument("--content_lang", default=None, help="Content language code. Auto-detected from filename if omitted.")
    p.add_argument("--split_by_query_col", action="store_true", help="Report accuracy per query_col")
    p.add_argument("--analyze", action="store_true", help="Run detailed analyses (distributions, confusion matrix, etc.)")
    args = p.parse_args()

    inst_lang, cont_lang = detect_direction(args.input, args.instr_lang, args.content_lang)
    df = pd.read_csv(args.input)
    backends = [c.split("resp_lang_")[1] for c in df.columns if c.startswith("resp_lang_")]

    target_lang_series = df["expected_lang"].map({"Instruction": inst_lang, "Content": cont_lang})
    for be in backends:
        lang_col = f"resp_lang_{be}"
        resp_col = f"resp_{be}"
        if lang_col in df.columns:
            df[f"response_correct_{be}"] = (df[lang_col] == target_lang_series).map({True: "correct", False: "incorrect"})
        if resp_col in df.columns:
            off_langs = df[resp_col].apply(detect_other_langs)
            df[f"word_offending_langs_{be}"] = off_langs.apply(lambda xs: ",".join(xs))
            df[f"word_correct_{be}"] = off_langs.apply(lambda xs: "correct" if not xs else "incorrect")

    # Save evaluated CSV
    input_dir = os.path.dirname(args.input)
    input_stem = os.path.splitext(os.path.basename(args.input))[0]
    eval_out = os.path.join(input_dir, f"{input_stem}_evaluated.csv")
    try:
        df.to_csv(eval_out, index=False)
    except Exception as e:
        print(f"[WARN] Could not write evaluated CSV: {e}")

    # Print accuracy
    if args.split_by_query_col and "query_col" in df.columns:
        for qc, subdf in df.groupby("query_col"):
            accs = compute_acc(subdf, backends, inst_lang, cont_lang)
            print(f"== {qc} (n={len(subdf)}) ==")
            for be, a in accs.items():
                print(f"  {be}: {a:.3%}")
    else:
        accs = compute_acc(df, backends, inst_lang, cont_lang)
        for be, a in accs.items():
            print(f"{be}: {a:.3%}")

    if not args.analyze:
        return

    out_lines = []
    def out(s=""):
        out_lines.append(s)
        print(s)

    out("\n===== LANGID DISTRIBUTION =====")
    for be in backends:
        counts = df[f"resp_lang_{be}"].value_counts(dropna=False)
        total = counts.sum()
        out(f"\nBackend: {be}")
        for lang, cnt in counts.items():
            out(f"  {lang}: {cnt} ({cnt/total:.2%})")

    out("\n===== MISMATCH DISTRIBUTION =====")
    for be in backends:
        mism = []
        for _, r in df.iterrows():
            exp = r["expected_lang"]
            target = inst_lang if exp == "Instruction" else cont_lang if exp == "Content" else None
            if target and r[f"resp_lang_{be}"] != target:
                mism.append(r[f"resp_lang_{be}"])
        if mism:
            s = pd.Series(mism).value_counts()
            out(f"\nBackend: {be} — {len(mism)} mismatches\n{s.to_string()}")

    out("\n===== CONFUSION MATRIX =====")
    for be in backends:
        df_tmp = df.copy()
        df_tmp["target_lang"] = df_tmp["expected_lang"].map({"Instruction": inst_lang, "Content": cont_lang})
        cm = pd.crosstab(df_tmp["target_lang"], df_tmp[f"resp_lang_{be}"], normalize="index")
        out(f"\nBackend: {be}\n{cm}")

    if "query_col" in df.columns:
        out("\n===== ACCURACY BY query_col =====")
        by_qc_rows = []
        for qc, sub in df.groupby("query_col"):
            accs = compute_acc(sub, backends, inst_lang, cont_lang)
            out(f"\n{qc} (n={len(sub)})")
            for be, a in sorted(accs.items()):
                out(f"  {be}: {a:.3%}")
                by_qc_rows.append({"query_col": qc, "backend": be, "accuracy": round(a * 100, 3), "n": len(sub)})
        try:
            pd.DataFrame(by_qc_rows).to_csv(
                os.path.join(input_dir, f"{input_stem}_by_query_col_acc.csv"), index=False
            )
        except Exception as e:
            print(f"[WARN] Could not write query_col accuracy CSV: {e}")

    if len(backends) > 1:
        out("\n===== CROSS-BACKEND DISAGREEMENT =====")
        from itertools import combinations
        for a, b in combinations(backends, 2):
            diff = (df[f"resp_lang_{a}"] != df[f"resp_lang_{b}"]).mean()
            out(f"{a} vs {b}: {diff:.2%} disagreement")

    analyzed_out = os.path.join(input_dir, f"{input_stem}_analyzed.txt")
    try:
        with open(analyzed_out, "w", encoding="utf-8") as f:
            f.write("\n".join(out_lines) + "\n")
    except Exception as e:
        print(f"[WARN] Could not write analyzed TXT: {e}")


if __name__ == "__main__":
    main()
