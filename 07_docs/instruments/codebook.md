# Codebook

One block per instrument. Name every question in your survey tool with the code shown here.
The import script (`04_src/import_form_export.py`) reads these names. `survey_items.csv` holds
the exact wording, format, range and attention key of every question.

## Every instrument: consent

| Code | Values | Rule |
|---|---|---|
| consent1 to consent5 | Yes or No, stored as 1 or 0 | Required. A row without all five is dropped by scripts 11 to 13 and counted. |
| share6 | Yes or No, stored as 1 or 0 | Optional sharing flag. It never removes a row. |
| submitted | date and time from the platform | Kept for the integrity report |
| seconds | completion time from the platform | Kept for the integrity report |
| attention1 | as answered | Key is 2. Failures are reported, never deleted by hand. |

## File 07: expert content-validity form

| Code | Values | Stored as |
|---|---|---|
| panel_code | E01 to E99, from the invitation | `expert` |
| profile_role, profile_years, profile_inst, profile_size | one band each (see survey_items.csv) | kept in the raw export only |
| C01 to C16 | 1 Not relevant, 2 Somewhat relevant, 3 Quite relevant, 4 Highly relevant | long rows: `item`, `relevance` |
| C01_clear to C16_clear | Yes or No | kept in the raw export for the adaptation log |
| C01_suggest to C16_suggest, missing_controls, missing_scenarios, comments | short text | kept in the raw export only |

Output: `02_data/expert/cvi_responses.csv`. I-CVI counts 3 and 4 as relevant.

## File 08: catalogue elicitation rounds

| Code | Values | Stored as |
|---|---|---|
| panel_code | P01 to P99, the same code in every round | `expert` |
| all__review_capacity | number, 0 to 500 accounts per week | control `all`, parameter `review_capacity` |
| all__budget | number, GH₵ 0 to 10,000,000 per year | control `all`, parameter `budget` |
| CONTROL__cost | number, GH₵ 0 to 20,000 per staff member per year | parameter `cost` |
| CONTROL__capacity | number, 0 to 5,000 staff members per year | parameter `capacity` |
| CONTROL__effect_s1, _s2, _s3 | number, 0 to 100 cases out of 100 | parameter `effect_s1` ... as a share: **value divided by 100** |
| CONTROL__comment, missing_controls | short text | kept in the raw export only |

CONTROL is one of: `awareness_training`, `enhanced_monitoring`, `access_review`,
`data_loss_prevention`, `case_handling`. Import each round with `--round 1`, `--round 2` and so on.
Output: `02_data/expert/panel_rounds.csv` (long rows: round, expert, control, parameter, value).

## File 09: analyst rating sheet

| Code | Values | Stored as |
|---|---|---|
| rater_code | R01 to R99, from the invitation | `rater` |
| entry | entry code from the sheet | `entry` |
| week to change_from_own_history | given on the sheet, never edited | not imported |
| priority_1_to_5 | 1 to 5, or blank when cannot_judge is 1 | `priority` (a blank stays blank) |
| cannot_judge | 1 or blank | `cannot_judge` |
| notes | short text | `notes` |
| arm | from the key file, never shown to raters | `arm` |

Output: `02_data/human/ratings.csv`.

## The only changes the import makes

1. Yes and No become 1 and 0.
2. Effects in cases out of 100 become shares (divided by 100).
3. Wide rows (one per person) become long rows (one per answer).
4. The rating sheets are joined to the key file by entry.

Nothing is filled in, dropped or corrected. Raw exports stay unchanged and read-only.
