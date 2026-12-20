# Templates

Each file shows the columns a script expects. Rows that start with `EXAMPLE_` are examples.
Delete them before you add real rows.

| Template | Save your real file as | Read by |
|---|---|---|
| `user_days_template.csv` | the paths under `paths` in the settings file | scripts 02 and 10 |
| `cvi_responses_template.csv` | `02_data/expert/cvi_responses.csv` | scripts 11 and 13 |
| `panel_rounds_template.csv` | `02_data/expert/panel_rounds.csv` | scripts 11 and 13 |
| `catalogue_template.csv` | `02_data/expert/catalogue.csv` | scripts 06 and 07 |
| `ratings_template.csv` | `02_data/human/ratings.csv` | scripts 12 and 13 |
| `rating_sheet_blank.csv` | one copy per rater | the raters |
| `weights_template.csv` | edit in place | script 05 |

Form exports go through `04_src/import_form_export.py` first. It writes the files in the
second column. Name each form question with the codes in `07_docs/instruments/codebook.md`.

The five consent columns hold 1 for a ticked box. A row without all five is dropped before any
analysis. The column `share6` is the optional sharing box. It never removes a row.
If your column names differ, change them in the settings file, not in the scripts.
