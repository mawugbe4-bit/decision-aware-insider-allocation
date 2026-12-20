"""Integrity report for every file that holds answers from people.
Command:  python 04_src/13_integrity_report.py
Output:   06_results/tables/integrity_report.csv   (one table for your supervisor)
It shows the patterns that invented, copied or careless answers leave behind: a rush of
submissions in one day, very short completion times, identical answer sets, flat ratings and
failed attention checks. It flags. It never deletes a row and never changes an answer."""
import numpy as np
import pandas as pd

from common import ROOT, done, load_config, need, parse_args, save_table, say
from survey_rules import apply_consent


def answers_matrix(df, who, what, value):
    return df.pivot_table(index=who, columns=what, values=value, aggfunc="first")


def report(name, df, who, what, value, cfg):
    sv = cfg["survey"]
    rows = [(name, "respondents", df[who].nunique(), "")]
    kept, dropped = apply_consent(df, cfg)
    rows.append((name, "rows without all five consent boxes", dropped, "dropped by rule 0"))
    if "submitted" in kept:
        when = pd.to_datetime(kept.drop_duplicates(who)["submitted"])
        per_day = when.dt.date.value_counts()
        share = per_day.iloc[0] / per_day.sum()
        rows.append((name, "largest share of submissions on one day", round(float(share), 2),
                     "ask why" if share > 0.5 else ""))
        rows.append((name, "submissions between 00:00 and 05:00", int((when.dt.hour < 5).sum()), ""))
    if "seconds" in kept:
        secs = kept.drop_duplicates(who)["seconds"]
        rows.append((name, "median completion time (seconds)", float(secs.median()), ""))
        fast = int((secs < sv["min_seconds"]).sum())
        rows.append((name, f"completed in under {sv['min_seconds']} seconds", fast, "review" if fast else ""))
    if sv["attention_item"] in kept:
        failed = kept.drop_duplicates(who)[sv["attention_item"]].ne(sv["attention_key"]).sum()
        rows.append((name, "failed the attention check", int(failed), "review" if failed else ""))
    m = answers_matrix(kept, who, what, value).astype(float)
    flat = int(((m.nunique(axis=1) == 1) & (m.notna().sum(axis=1) >= 5)).sum())
    rows.append((name, "respondents who gave one answer throughout", flat, "review" if flat else ""))
    z = (m - m.mean()) / m.std().replace(0, np.nan)          # each question on the same footing
    same, near, ids = 0, 0, list(m.index)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            both = m.loc[[ids[i], ids[j]]].dropna(axis=1)
            if both.shape[1] < 5:                             # too few shared questions to judge
                continue
            if (both.iloc[0] == both.iloc[1]).all():
                same += 1
                continue
            zz = z.loc[[ids[i], ids[j]], both.columns].dropna(axis=1)
            if zz.shape[1] >= 5 and np.corrcoef(zz.iloc[0], zz.iloc[1])[0, 1] > 0.98:
                near += 1
    rows.append((name, "pairs of respondents with identical answers", same, "ask why" if same else ""))
    rows.append((name, "pairs of respondents with near-identical answers", near, "ask why" if near else ""))
    return rows


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    sv = cfg["survey"]
    hint = "python 04_src/make_demo_data.py (demo), or export your form (real)"
    pan = pd.read_csv(need(ROOT / sv["panel_file"], hint))
    pan = pan[pan["round"] == pan["round"].max()].assign(question=lambda d: d["control"] + ":" + d["parameter"])
    rat = pd.read_csv(need(ROOT / sv["ratings_file"], hint))
    cvi = pd.read_csv(need(ROOT / sv["cvi_file"], hint))
    rows = (report("expert panel (last round)", pan, "expert", "question", "value", cfg)
            + report("analyst ratings", rat, "rater", "entry", "priority", cfg)
            + report("content validity", cvi, "expert", "item", "relevance", cfg))
    table = pd.DataFrame(rows, columns=["file", "check", "value", "action"])
    save_table(table, cfg, "integrity_report.csv")
    say(table.to_string(index=False))
    say("\n  Send this table to your supervisor with every data file. An honest smaller sample is always acceptable.")
    done("integrity report written.", "python 04_src/14_figures.py")


if __name__ == "__main__":
    main()
