"""Turn the exports of your three instruments into the files scripts 11 to 13 read.
Commands:
  python 04_src/import_form_export.py cvi     02_data/expert/raw_cvi_export.csv
  python 04_src/import_form_export.py panel   02_data/expert/raw_round1_export.csv --round 1
  python 04_src/import_form_export.py ratings 02_data/human/key.csv 02_data/human/sheet_R01.csv ...
Outputs:  02_data/expert/cvi_responses.csv, 02_data/expert/panel_rounds.csv, 02_data/human/ratings.csv
Column names must match 07_docs/instruments/codebook.md. Values are copied as given. The only
changes are the ones the codebook lists: Yes and No become 1 and 0, effects in per cent become
shares, and wide rows become long rows. Nothing is filled in, dropped or corrected here."""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONSENT = ["consent1", "consent2", "consent3", "consent4", "consent5", "share6"]
KEEP = ["submitted", "seconds", "attention1"]
YES = {"yes": 1, "y": 1, "1": 1, "true": 1, "ticked": 1, "no": 0, "n": 0, "0": 0, "false": 0, "": 0, "nan": 0}


def yes_no(s):
    out = s.astype(str).str.strip().str.lower().map(YES)
    if out.isna().any():
        bad = sorted(set(s[out.isna()].astype(str)))[:5]
        sys.exit(f"Consent values not understood: {bad}\nFix: export each consent box as Yes or No.")
    return out.astype(int)


def common(df, code_col):
    if code_col not in df.columns:
        sys.exit(f"Column '{code_col}' is missing.\nFix: add the panel or rater code question (codebook).")
    missing = [c for c in CONSENT[:5] if c not in df.columns]
    if missing:
        sys.exit(f"Consent columns missing: {missing}\nFix: export all five consent boxes. A partial set is refused.")
    df = df.copy()
    for c in CONSENT:
        df[c] = yes_no(df[c]) if c in df.columns else 0
    dup = df[code_col].duplicated(keep=False)
    if dup.any():
        sys.exit(f"Codes used more than once: {sorted(df.loc[dup, code_col].unique())}\n"
                 "Fix: ask your supervisor. Never delete a row by hand to make this message go away.")
    return df


def cvi(path):
    df = common(pd.read_csv(path, dtype={"panel_code": str}), "panel_code")
    items = [c for c in df.columns if c[:1] == "C" and c[1:].isdigit()]
    if not items:
        sys.exit("No item columns (C01, C02 ...) found.\nFix: name the relevance questions as in the codebook.")
    meta = [c for c in CONSENT + KEEP if c in df.columns]
    long = df.melt(id_vars=["panel_code"] + meta, value_vars=items, var_name="item", value_name="relevance")
    long = long.rename(columns={"panel_code": "expert"}).dropna(subset=["relevance"])
    long["relevance"] = long["relevance"].astype(int)
    out = ROOT / "02_data/expert/cvi_responses.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(out, index=False)
    return out, df["panel_code"].nunique(), len(long)


def panel(path, rnd):
    df = common(pd.read_csv(path, dtype={"panel_code": str}), "panel_code")
    cols = [c for c in df.columns if "__" in c and not c.endswith("__comment")]
    meta = [c for c in CONSENT + KEEP if c in df.columns]
    long = df.melt(id_vars=["panel_code"] + meta, value_vars=cols, var_name="question", value_name="value")
    long[["control", "parameter"]] = long["question"].str.split("__", n=1, expand=True)
    long = long.drop(columns="question").rename(columns={"panel_code": "expert"}).dropna(subset=["value"])
    long["value"] = long["value"].astype(float)
    effect = long["parameter"].str.startswith("effect_")
    if (long.loc[effect, "value"] > 100).any() or (long["value"] < 0).any():
        sys.exit("A value is outside its range (effects 0 to 100, others 0 or more).\nFix: check the form's range rules.")
    long.loc[effect, "value"] = long.loc[effect, "value"] / 100        # per cent to share, as the codebook says
    long.insert(0, "round", rnd)
    out = ROOT / "02_data/expert/panel_rounds.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        old = pd.read_csv(out, dtype={"expert": str})
        long = pd.concat([old[old["round"] != rnd], long], ignore_index=True)   # re-import replaces that round only
    long.to_csv(out, index=False)
    return out, df["panel_code"].nunique(), len(long)


def ratings(key_path, sheets):
    key = pd.read_csv(key_path)
    if not {"entry", "arm"} <= set(key.columns):
        sys.exit("The key file needs the columns entry and arm.")
    frames = []
    for s in sheets:
        df = pd.read_csv(s, dtype={"rater_code": str})
        df = df.rename(columns={"priority_1_to_5": "priority", "rater_code": "rater"})
        need_cols = {"rater", "entry", "priority"} | set(CONSENT[:5])
        if not need_cols <= set(df.columns):
            sys.exit(f"{s}: columns missing: {sorted(need_cols - set(df.columns))}")
        for c in CONSENT:
            df[c] = yes_no(df[c]) if c in df.columns else 0
        frames.append(df)
    r = pd.concat(frames, ignore_index=True)
    if r.duplicated(["rater", "entry"]).any():
        sys.exit("A rater rated the same entry twice.\nFix: ask your supervisor which sheet is the real one.")
    r = r.merge(key[["entry", "arm"]], on="entry", how="left")
    if r["arm"].isna().any():
        sys.exit("Some entries are not in the key file.\nFix: use the key made with the sheets.")
    keep = ["rater", "entry", "arm", "priority"] + [c for c in ("cannot_judge", "notes") if c in r] + CONSENT
    out = ROOT / "02_data/human/ratings.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    r[keep].to_csv(out, index=False)
    return out, r["rater"].nunique(), len(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["cvi", "panel", "ratings"])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    if a.kind == "cvi":
        out, people, rows = cvi(a.files[0])
    elif a.kind == "panel":
        out, people, rows = panel(a.files[0], a.round)
    else:
        out, people, rows = ratings(a.files[0], a.files[1:])
    print(f"  wrote {out.relative_to(ROOT)}: {people} people, {rows} rows")
    print("\nDONE: import finished. Rows without all five consent boxes stay in the file. Scripts 11 to 13 drop them and report the count.")
    print("NEXT: set the matching path under survey: in 03_configs/config.yaml, then run script 11, 12 or 13.")


if __name__ == "__main__":
    main()
