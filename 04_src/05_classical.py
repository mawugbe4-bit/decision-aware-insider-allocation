"""Rung 2 of the ladder: the weighted-sum utility and a Random Forest.
Command:  python 04_src/05_classical.py
Outputs:  05_experiments/scores/<arm>__s<seed>.csv for three arms
Arms:     utility_equal, utility_practitioner (weights from 07_docs/templates/weights_template.csv),
          random_forest (fitted on training rows only)"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from common import (ROOT, done, load_config, load_dev, load_heldout, model_columns, need, parse_args, say,
                    standardise, write_scores)


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    w = pd.read_csv(need(ROOT / cfg["weights"]["file"], "the starter (the file ships with it)"))
    held = load_heldout(cfg)
    cols = model_columns(held)
    unknown = [c for c in w["column"] if c not in cols]
    if unknown:
        raise SystemExit(f"Weights file names columns that do not exist: {unknown}\n"
                         f"Fix: use names from this list: {cols}")
    for seed in cfg["seeds"]:
        dev = load_dev(cfg, seed)
        train, test = dev[dev["role"] == "train"], dev[dev["role"] == "test"]
        z_train, z_test, z_held = standardise(train, [test, held], cols)
        parts = {}
        for arm, wcol in (("utility_equal", "weight_equal"), ("utility_practitioner", "weight_practitioner")):
            wt = w.set_index("column")[wcol]
            parts[arm] = {"dev_test": test.assign(score=(z_test[wt.index] * wt).sum(axis=1)),
                          "heldout": held.assign(score=(z_held[wt.index] * wt).sum(axis=1))}
        rf = RandomForestClassifier(n_estimators=cfg["classical"]["n_estimators"],
                                    min_samples_leaf=cfg["classical"]["min_samples_leaf"],
                                    class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
        rf.fit(z_train, (train["y"] > 0).astype(int))
        parts["random_forest"] = {"dev_test": test.assign(score=rf.predict_proba(z_test)[:, 1]),
                                  "heldout": held.assign(score=rf.predict_proba(z_held)[:, 1])}
        for arm, pr in parts.items():
            write_scores(cfg, arm, seed, pr)
        say(f"  seed {seed}: utility_equal, utility_practitioner, random_forest saved")
    done("classical arms saved.", "python 04_src/06_decision_aware.py")


if __name__ == "__main__":
    main()
