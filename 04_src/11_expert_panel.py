"""Expert panel: content validity of the items, then the control catalogue from the rounds.
Command:  python 04_src/11_expert_panel.py
Outputs:  06_results/tables/cvi_items.csv           (I-CVI for each item, S-CVI/Ave in the last row)
          06_results/tables/table6_catalogue.csv    (median, range and agreement for each parameter)
          02_data/interim/catalogue_from_panel.csv  (the catalogue in the layout script 07 reads)
Every value comes from an expert. This script never fills a gap."""
import numpy as np
import pandas as pd

from common import ROOT, done, load_config, need, p, parse_args, save_table, say
from survey_rules import apply_consent, item_cvi, kendall_w


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    sv = cfg["survey"]

    # ---- content validity ----
    cvi = pd.read_csv(need(ROOT / sv["cvi_file"], "python 04_src/make_demo_data.py (demo), or export your form (real)"))
    cvi, dropped = apply_consent(cvi, cfg)
    items, s_cvi = item_cvi(cvi, sv["cvi_relevant_from"])
    items["keep"] = np.where(items["i_cvi"] >= 0.78, "keep", "revise or drop")     # the usual cut-off (CHECK)
    items.loc[len(items)] = {"item": "S-CVI/Ave", "experts": cvi["expert"].nunique(), "relevant": np.nan,
                             "i_cvi": s_cvi, "keep": "target 0.90 (CHECK)"}
    save_table(items.round(3), cfg, "cvi_items.csv")
    weak = items[items["keep"] == "revise or drop"]["item"].tolist()
    say(f"  content validity: {cvi['expert'].nunique()} experts, {dropped} rows dropped for consent, "
        f"S-CVI/Ave = {s_cvi:.2f}, items to revise: {weak or 'none'}")

    # ---- elicitation rounds ----
    pan = pd.read_csv(need(ROOT / sv["panel_file"], "python 04_src/make_demo_data.py (demo), or export your form (real)"))
    pan, dropped = apply_consent(pan, cfg)
    rows = []
    for (rnd, par), g in pan.groupby(["round", "parameter"]):
        wide = g.pivot_table(index="expert", columns="control", values="value")
        w = kendall_w(wide.dropna().to_numpy())
        for control, v in g.groupby("control")["value"]:
            med, q1, q3 = v.median(), v.quantile(0.25), v.quantile(0.75)
            rows.append({"round": rnd, "control": control, "parameter": par, "experts": v.count(),
                         "median": med, "q1": q1, "q3": q3, "lowest": v.min(), "highest": v.max(),
                         "relative_iqr": (q3 - q1) / med if med else np.nan,
                         "within_25pct_of_median": float(((v - med).abs() <= 0.25 * abs(med)).mean()),
                         "kendall_w_across_controls": w})
    table = pd.DataFrame(rows)
    table["agreed"] = np.where(table["relative_iqr"] <= sv["consensus_relative_iqr"], "yes", "no")
    save_table(table.round(3), cfg, "table6_catalogue.csv")
    last = table[table["round"] == table["round"].max()]
    for par, g in last[last["control"] == "all"].groupby("parameter"):     # review capacity and budget
        say(f"  {par}: median {g['median'].iloc[0]:g} (middle half {g['q1'].iloc[0]:g} to {g['q3'].iloc[0]:g})")
    last = last[last["control"] != "all"]
    cat = last.pivot_table(index="control", columns="parameter", values="median").reset_index()
    cat = cat[["control", "cost", "capacity"] + sorted(c for c in cat.columns if c.startswith("effect_"))]
    cat["capacity"] = cat["capacity"].round().astype(int)
    out = p(cfg, "interim") / "catalogue_from_panel.csv"
    cat.round(3).to_csv(out, index=False)
    say(f"  panel: {pan['expert'].nunique()} experts, {pan['round'].nunique()} rounds, {dropped} rows dropped for consent")
    say(f"  agreement reached on {int((last['agreed'] == 'yes').sum())} of {len(last)} parameters in the last round")
    say(f"  wrote {out.relative_to(ROOT)}  (copy it to 02_data/expert/catalogue.csv for the real study)")
    done("expert tables written.", "python 04_src/12_ratings.py")


if __name__ == "__main__":
    main()
