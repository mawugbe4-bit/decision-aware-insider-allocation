"""Draw the three figures named in the proposal.
Command:  python 04_src/14_figures.py
Outputs:  06_results/figures/figure1_reach_by_capacity      (.png for drafts, .pdf for the journal)
          06_results/figures/figure2_likelihood_reach
          06_results/figures/figure3_who_is_covered
Greyscale with one olive highlight. Demo figures carry a stamp across the plot."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import STAMP, done, is_demo, load_config, need, p, parse_args, say, stamp_figure

# One distinct (colour, line, marker) per method, so no two lines look alike in greyscale print
LOOK = [("#B5B5B5", ":", "x"), ("#8C8C8C", "--", "v"), ("#8C8C8C", "-.", "^"),
        ("#555555", "--", "D"), ("#000000", "-", "o"), ("#555555", ":", "s")]
LABELS = {"chance": "Chance", "risk_count": "Simple risk count", "own_deviation": "Change from own history",
          "random_forest": "Random Forest", "count_likelihood": "Count model, likelihood",
          "count_reach": "Count model, reach only"}


def finish(fig, ax, cfg, name, title):
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#E6E6E6", linewidth=0.6)
    stamp_figure(fig, cfg)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(p(cfg, "figures") / f"{name}.{ext}", dpi=cfg["figure"]["dpi"])
    plt.close(fig)
    say(f"  wrote 06_results/figures/{name}.png and .pdf")


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    olive, tables = cfg["figure"]["accent"], p(cfg, "tables")
    hint = "python 04_src/08_evaluate.py"

    # Figure 1: reach against capacity (RQ1)
    d = pd.read_csv(need(tables / "reach_by_capacity.csv", hint))
    d = d[d["dataset"] == "dev_test"]
    star = sorted(a for a in d["arm"].unique() if a.startswith("count_constrained"))[-1:]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    for i, arm in enumerate(a for a in LABELS if a in set(d["arm"])):
        g = d[d["arm"] == arm]
        colour, line, mark = LOOK[i % len(LOOK)]
        ax.plot(100 * g["K_share"], g["reach_at_K"], color=colour, linestyle=line,
                marker=mark, markersize=3.5, linewidth=1.2, label=LABELS[arm])
    for arm in star:
        g = d[d["arm"] == arm]
        ax.plot(100 * g["K_share"], g["reach_at_K"], color=olive, marker="s", markersize=4, linewidth=2.0,
                label="Count model, decision-aware")
    ax.set_xlabel("Capacity: share of persons covered each week (%)")
    ax.set_ylabel("Best possible reach")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7.5, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    finish(fig, ax, cfg, "figure1_reach_by_capacity", "Figure 1. Reach against capacity, test set")

    # Figure 2: fit of the counts against reach (RQ1)
    d = pd.read_csv(need(tables / "likelihood_reach.csv", hint))
    d = d[(d["dataset"] == "dev_test") & ~d["arm"].str.contains("alloc")]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    marks = {"count_likelihood": ("o", "#000000", "Likelihood"), "count_reach": ("^", "#8C8C8C", "Reach only")}
    spare = iter(["s", "D", "P", "X"])
    for arm, g in d.groupby("arm"):
        m, c, lab = marks.get(arm) or (next(spare), olive, f"Decision-aware, target {arm.split('_')[-1]}%")
        ax.scatter(g["poisson_loss"], g["reach_at_K"], marker=m, color=c, s=34, label=lab,
                   edgecolor="black" if c == olive else "none", linewidth=0.5)
    ax.set_xlabel("Loss on the counts (lower is a better forecast)")
    ax.set_ylabel("Best possible reach at capacity")
    ax.legend(fontsize=7.5, frameon=False, loc="best")
    finish(fig, ax, cfg, "figure2_likelihood_reach", "Figure 2. Forecast fit against reach, one point per seed")

    # Figure 3: when the allocation stops being a top-N list (RQ3)
    d = pd.read_csv(need(tables / "table5_allocation.csv", "python 04_src/07_allocate.py"))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(d["effect_mix"], d["exact_top_n_overlap"], color=olive, marker="s", linewidth=2.0,
            label="Exact optimum")
    ax.plot(d["effect_mix"], d["greedy_top_n_overlap"], color="#555555", linestyle="--", marker="o",
            markersize=3, linewidth=1.2, label="Fast allocator")
    ax.set_xlabel("Effect mix: 0 = same in every scenario, 1 = as in the catalogue")
    ax.set_ylabel("Share of the covered set that is the top-N by risk")
    ax.set_ylim(min(0.9, d[["exact_top_n_overlap", "greedy_top_n_overlap"]].min().min() - 0.02), 1.005)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    finish(fig, ax, cfg, "figure3_who_is_covered", "Figure 3. When the allocation is a top-N list")

    if is_demo(cfg):
        say(f"  every figure carries the stamp: {STAMP}")
    done("figures drawn.", "open 06_results/figures/ and 06_results/tables/. Delete demo outputs before a real run.")


if __name__ == "__main__":
    main()
