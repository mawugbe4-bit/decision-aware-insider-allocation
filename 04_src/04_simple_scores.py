"""Rung 1 of the ladder: simple scores that need no training.
Command:  python 04_src/04_simple_scores.py
Outputs:  05_experiments/scores/<arm>__s<seed>.csv for four arms
Arms:     risk_count (last known week's risk events), own_deviation (change from own history),
          volume (all events), chance (random order)"""
import numpy as np

from common import done, load_config, load_dev, load_heldout, parse_args, say, write_scores


def scores(df, cfg, rng):
    risk = [f"dev_{f}" for f in cfg["columns"]["risk_features"]]
    return {
        "risk_count": df["x_risk_count"].to_numpy(dtype=float),
        "own_deviation": df[risk].mean(axis=1).to_numpy(dtype=float),
        "volume": df["x_n_events"].to_numpy(dtype=float) if "x_n_events" in df else df.filter(like="x_").sum(axis=1).to_numpy(),
        "chance": rng.random(len(df)),
    }


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    held = load_heldout(cfg)
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        dev = load_dev(cfg, seed)
        test = dev[dev["role"] == "test"]
        s_test, s_held = scores(test, cfg, rng), scores(held, cfg, rng)
        for arm in s_test:
            write_scores(cfg, arm, seed, {"dev_test": test.assign(score=s_test[arm]),
                                          "heldout": held.assign(score=s_held[arm])})
    say(f"  4 arms x {len(cfg['seeds'])} seeds saved under 05_experiments/scores/")
    done("simple scores saved. They are the bar every trained model must clear.",
         "python 04_src/05_classical.py")


if __name__ == "__main__":
    main()
