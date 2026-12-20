# Decision-aware insider-threat allocation: starter testbed

This repository ranks staff accounts for review under a fixed weekly capacity. It then assigns
security controls to the ranked accounts under a budget. It compares a model trained on forecast
fit with a model trained on the decision itself.

It ships in **demo mode**. The demo uses synthetic data. Every demo table and figure carries the
stamp `SYNTHETIC DEMO DATA - not a result`. A demo number is never a finding.

## Quick start (about five minutes on a laptop, no account, no key, no cost)

```
python -m venv .venv
source .venv/bin/activate            # Windows:  .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
python run_demo.py                   # or:  bash run_demo.sh
```

Then open `06_results/tables` and `06_results/figures`.

## Step table

| Step | Command | Main output | Proposal item | Question |
|---|---|---|---|---|
| 0 | `python 04_src/00_check_env.py` | a report on your machine | none | none |
| 1 | `python 04_src/01_get_data.py --baseline1` | the decision baseline's code and data | none | Supporting A |
| 1 | `python 04_src/make_demo_data.py` | synthetic user-day, expert and rating files | none | none |
| 2 | `python 04_src/02_build_person_weeks.py` | `02_data/processed/person_weeks_*.csv` | none | all |
| 3 | `python 04_src/03_split.py` | `split_dev.csv`, `split_summary.csv` | Method, split rule | all |
| 4 | `python 04_src/04_simple_scores.py` | scores of four simple rules | Table 3, rows 1 to 4 | Primary |
| 5 | `python 04_src/05_classical.py` | weighted utility and Random Forest scores | Table 3, rows 5 to 7 | Primary |
| 6 | `python 04_src/06_decision_aware.py` | count model under three objectives | Table 3, Figure 2 | Primary |
| 6 | `python 04_src/06_decision_aware.py --decision allocation` | count model trained on the allocation | Table 5 | Supporting B |
| 7 | `python 04_src/07_allocate.py` | `table5_allocation.csv`, `who_is_covered.csv` | Table 5, Figure 3, Proposition 1 | Supporting B |
| 8 | `python 04_src/08_evaluate.py` | `table3_ladder.csv`, `table4_heldout.csv` | Tables 3 and 4, Figure 1 | Primary, Supporting A |
| 9 | `python 04_src/09_rebuild_baseline1.py` | `table1_baseline1_rebuild.csv` | Table 1 | Supporting A |
| 10 | `python 04_src/10_rebuild_baseline2.py` | `table2_baseline2_rebuild.csv` | Table 2 | Supporting A |
| 10b | `python 04_src/import_form_export.py cvi FILE` (also `panel`, `ratings`) | `02_data/expert/*.csv`, `02_data/human/ratings.csv` | none | Supporting C |
| 11 | `python 04_src/11_expert_panel.py` | `cvi_items.csv`, `table6_catalogue.csv` | Table 6 | Supporting C |
| 12 | `python 04_src/12_ratings.py` | `table7_ratings.csv` | Table 7 | Supporting C |
| 13 | `python 04_src/13_integrity_report.py` | `integrity_report.csv` | for your supervisor | Supporting C |
| 14 | `python 04_src/14_figures.py` | Figures 1 to 3, as PNG and PDF | Figures 1 to 3 | all |

Each script prints what it did and what to run next. Step 8 opens the held-out dataset. Do not
tune anything after step 8.

## The four rules of this repository

1. **No label is ever a model input.** At decision time nobody knows who is malicious. Inputs
   come from behaviour seen before the decision. `tests/test_no_label_leak.py` guards this rule.
2. **Never commit private data.** Raw logs, expert answers, rater sheets, consent forms and
   letters stay on your machine. The `.gitignore` file blocks them. Check `git status` before
   every push.
3. **No private data goes to any AI service.** This covers expert answers, rater notes and any
   organisation's logs.
4. **Never invent, copy, top up or alter an answer, a rating or a label.** Synthetic data is for
   rehearsal only. An honest smaller sample is always acceptable. An invented one ends the study.

Keys: this repository needs no key. If you add a paid service later, read the key from an
environment variable. Never type a key into a file.

Visibility: keep the repository public while you set up, test and analyse, so your supervisor can
review it. Make it private when results are final and writing starts. Make it public again when
an editor or reviewer asks, or at acceptance, with an archived release.

## Settings

Every setting lives in `03_configs/config.yaml`. No script holds a setting of its own. Lines
marked `REAL STUDY` are the ones you change before your first real run.

## Before your first real run

1. Delete the demo outputs: `05_experiments/scores`, `06_results/tables/*`, `06_results/figures/*`.
2. Set `mode: real` in the settings file.
3. Point `paths` at your user-day files and map your column names under `columns`.
4. Set `model.perturb_samples` to 100 and `baseline2` to 300 trees and five seeds.
5. Replace the demo catalogue and the capacity share with the expert panel's values.
6. Write every prediction in `01_audit/falsification_log.md` before you look at a result.

## Data and licences

Nothing from a third party is stored here. Scripts fetch it at run time.

| Source | What it is | Licence | How you get it |
|---|---|---|---|
| Decision baseline (Heuton et al., 2025) | code and Cook County data | MIT (code) | `01_get_data.py --baseline1` |
| Transfer baseline (Alriyami and Mohamad, 2026) | code and data manifests | MIT (code) | `01_get_data.py --manual` prints the steps |
| CERT insider threat datasets r4.2 and r5.2 | synthetic enterprise logs | read `license.txt` in the release (CHECK) | manual download, large files |
| SPEDIA | small real-user log set | CC BY 4.0 | `01_get_data.py --spedia` |
| LANL authentication data | enterprise authentication events | CC0 | manual download |

Cite each source in your thesis. This code is under the MIT licence (see `LICENSE`).
