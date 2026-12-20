"""Rebuild the decision baseline (Heuton et al., 2025) on its Cook County data.
Commands:
  python 04_src/01_get_data.py --baseline1                     fetch the baseline's code and data first
  python 04_src/09_rebuild_baseline1.py                        simple-score rows (no extra package)
  python 04_src/09_rebuild_baseline1.py --train --epochs 1000 --device cuda     train (needs PyTorch)
  python 04_src/09_rebuild_baseline1.py --score                score the trained models on the test years
Output:   06_results/tables/table1_baseline1_rebuild.csv   (reported value beside rebuilt value)
The paper is the reference. Where the released code and the paper differ, this script follows the paper:
100 samples for both sampling steps, and the same three objectives. The paper's sample sizes need
a GPU, or more than 8 GB of memory. Smaller sizes are a declared change, never a silent one.
Some seeds make the baseline's own code fail at its first check (not-a-number values). The script
records each failed seed in FAILED.txt and in Table 1. Report every failed seed. If you add seeds
to reach five working ones, say so in the thesis and name the seeds."""
import subprocess
import sys

import numpy as np
import pandas as pd

from common import ROOT, done, load_config, need, p, parse_args, reach_at_k, save_table, say

OBJECTIVES = {   # name: (weight on reach, weight on likelihood, reach target)
    "likelihood_only": (0, 1, 0.0),
    "constrained": (30, 1, 1.0),
    "reach_only": (30, 0, 1.0),
}


def simple_rows(data, k):
    """Last value and five-year average, each as a rolling forecast, plus chance."""
    x = pd.read_csv(data / "test_x.csv")
    x = x.loc[:, ~x.columns.duplicated()]
    y = pd.read_csv(data / "test_y.csv")
    ycol = [c for c in y.columns if c not in ("geoid", "timestep")][0]
    m = x.merge(y, on=["geoid", "timestep"])
    lags = [c for c in m.columns if c.startswith("prev_") and c.endswith("back")]
    last = [c for c in lags if c.endswith("01back")][0]
    rng = np.random.default_rng(0)
    out = []
    for name, pred in (("last_value", m[last].to_numpy(dtype=float)),
                       ("five_year_average", m[lags].mean(axis=1).to_numpy(dtype=float))):
        reach = [reach_at_k(pred[g.index], g[ycol].to_numpy(), k) for _, g in m.groupby("timestep")]
        err = pred - m[ycol].to_numpy(dtype=float)
        out.append({"method": name, "rebuilt_reach": np.mean(reach), "rebuilt_mae": np.abs(err).mean(),
                    "rebuilt_rmse": np.sqrt((err ** 2).mean()), "seeds": 1})
    chance = [np.mean([reach_at_k(rng.random(len(g)), g[ycol].to_numpy(), k) for _ in range(500)])
              for _, g in m.groupby("timestep")]
    out.append({"method": "chance", "rebuilt_reach": np.mean(chance), "seeds": 500})
    return out


def train(cfg, repo, args):
    try:
        import torch  # noqa: F401
    except ImportError:
        sys.exit("PyTorch is not installed.\nFix: pip install -r requirements-extra.txt  (or use Google Colab)")
    for name, (w_reach, w_nll, eps) in OBJECTIVES.items():
        for seed in args.seeds:
            out = p(cfg, "runs") / "rebuild_b1" / f"{name}_s{seed}"
            say(f"Training {name}, seed {seed}, {args.epochs} epochs on {args.device} ...")
            out.mkdir(parents=True, exist_ok=True)
            run = subprocess.run(
                [sys.executable, "torch_experiment.py", "--K", str(cfg["baseline1"]["K"]),
                 "--step_size", str(args.step_size), "--perturbed_noise", str(args.noise), "--epochs", str(args.epochs),
                 "--bpr_weight", str(w_reach), "--nll_weight", str(w_nll), "--seed", str(seed),
                 "--epsilon", str(eps), "--num_score_samples", str(args.score_samples),
                 "--num_pert_samples", str(args.pert_samples), "--data_dir", "./data/cook_county/",
                 "--device", args.device, "--val_freq", str(args.val_freq), "--outdir", str(out)],
                cwd=repo, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if run.returncode < 0:
                sys.exit(f"Training was stopped by the system (code {run.returncode}).\n"
                         "Fix: the machine ran out of memory. Use a GPU (--device cuda), or lower "
                         "--score_samples and --pert_samples and report the change.")
            if run.returncode != 0:
                # Some seeds make the baseline's own code fail at the first step (not-a-number values).
                # A failed seed is a finding. It is recorded and reported, never hidden or replaced.
                (out / "FAILED.txt").write_text(run.stderr[-2000:])
                say(f"  seed {seed} FAILED inside the baseline's code. Recorded in {out.relative_to(ROOT)}/FAILED.txt")
                continue
            (out / "FAILED.txt").unlink(missing_ok=True)
            say(f"  saved under {out.relative_to(ROOT)}")


def score(cfg, repo, args):
    """Load each trained model with the baseline's own classes and score it on the test years."""
    try:
        import torch
    except ImportError:
        sys.exit("PyTorch is not installed.\nFix: pip install -r requirements-extra.txt  (or use Google Colab)")
    sys.path.insert(0, str(repo))
    import torch_experiment as te                      # the baseline's own code
    from torch_models import NegativeBinomialRegressionModel, deterministic_bpr
    data, k = repo / "data" / "cook_county", cfg["baseline1"]["K"]
    xtr = pd.read_csv(data / "train_x.csv", index_col=[0, 1])
    xte = pd.read_csv(data / "test_x.csv", index_col=[0, 1])
    yte = pd.read_csv(data / "test_y.csv", index_col=[0, 1])
    _, geoids, _ = te.convert_df_to_3d_array(xtr)
    x3, _, steps = te.convert_df_to_3d_array(xte)
    y2 = te.convert_y_df_to_2d_array(yte, geoids, steps)
    x_t = torch.tensor(x3, dtype=torch.float32)
    y_t = torch.tensor(y2, dtype=torch.float32)
    time_t = torch.tensor(np.array([steps] * len(geoids)).T, dtype=torch.float32)
    rows = []
    for name in OBJECTIVES:
        per_seed = []
        failed = len(list((p(cfg, "runs") / "rebuild_b1").glob(f"{name}_s*/FAILED.txt")))
        for folder in sorted((p(cfg, "runs") / "rebuild_b1").glob(f"{name}_s*")):
            if not (folder / "best_model.pth").exists():
                continue
            model = NegativeBinomialRegressionModel(num_locations=len(geoids), num_fixed_effects=x3.shape[2])
            model.load_state_dict(torch.load(folder / "best_model.pth", map_location="cpu"))
            model.eval()
            torch.manual_seed(0)
            with torch.no_grad():
                dist = model(x_t, time_t)
                reach = []
                for _ in range(args.trials):               # the paper uses 1,000 trials of 1,000 samples
                    s = dist.sample((args.samples,)).permute(1, 0, 2)
                    rating = (s / (1 + s.sum(dim=-1, keepdim=True))).mean(dim=1)
                    reach.append(deterministic_bpr(rating, y_t, K=k).mean().item())
                err = (dist.mean - y_t).numpy()
            per_seed.append({"reach": np.mean(reach), "mae": np.abs(err).mean(), "rmse": np.sqrt((err ** 2).mean())})
        if per_seed:
            d = pd.DataFrame(per_seed)
            rows.append({"method": name, "rebuilt_reach": d["reach"].mean(), "rebuilt_reach_min": d["reach"].min(),
                         "rebuilt_reach_max": d["reach"].max(), "rebuilt_mae": d["mae"].mean(),
                         "rebuilt_rmse": d["rmse"].mean(), "seeds": len(d), "seeds_failed": failed})
    return rows


def main():
    def extra(ps):
        ps.add_argument("--train", action="store_true")
        ps.add_argument("--score", action="store_true")
        ps.add_argument("--epochs", type=int, default=1000)
        ps.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
        ps.add_argument("--device", default="cpu")
        ps.add_argument("--score_samples", type=int, default=100, help="the paper uses 100")
        ps.add_argument("--pert_samples", type=int, default=100, help="the paper uses 100")
        ps.add_argument("--val_freq", type=int, default=10)
        ps.add_argument("--step_size", type=float, default=0.001, help="the released launcher searches 0.0001, 0.001, 0.01")
        ps.add_argument("--noise", type=float, default=0.01, help="the released launcher searches 0.001, 0.01, 0.1")
        ps.add_argument("--trials", type=int, default=20)
        ps.add_argument("--samples", type=int, default=1000)
    args = parse_args(__doc__, extra)
    cfg = load_config(args.config)
    repo = ROOT / cfg["baseline1"]["local_dir"]
    need(repo / "data" / "cook_county" / "test_x.csv", "python 04_src/01_get_data.py --baseline1")
    if args.train:
        train(cfg, repo, args)
    rows = simple_rows(repo / "data" / "cook_county", cfg["baseline1"]["K"])
    if args.score or args.train:
        rows += score(cfg, repo, args)
    table = pd.DataFrame(rows)
    rep = cfg["baseline1"]["reported"]
    for col in ("reach", "mae", "rmse"):
        table[f"reported_{col}"] = table["method"].map(lambda m_: rep.get(m_, {}).get(col, np.nan))
    table["reach_difference"] = table["rebuilt_reach"] - table["reported_reach"]
    first = ["method", "reported_reach", "rebuilt_reach", "reach_difference", "reported_mae", "rebuilt_mae",
             "reported_rmse", "rebuilt_rmse", "seeds"]
    table = table[first + [c for c in table.columns if c not in first]].round(3)
    table["source"] = "real public data (Cook County), rebuilt"
    out = p(cfg, "tables") / "table1_baseline1_rebuild.csv"
    table.to_csv(out, index=False)                       # real data: this table carries no demo stamp
    say(f"  wrote {out.relative_to(ROOT)}")
    say(table.drop(columns="source").to_string(index=False))
    say("\n  Close enough means: reach within 0.02 of the reported value. Log every gap in 01_audit/falsification_log.md.")
    done("baseline 1 table written.", "python 04_src/10_rebuild_baseline2.py")


if __name__ == "__main__":
    main()
