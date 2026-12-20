# Datasheet

Fill one block per dataset before you use it. Short answers are fine. Write `NOT KNOWN` when you
do not know, then find out.

## Template block

- **Name and version:**
- **Source (URL) and date fetched:**
- **Licence, and what it allows:**
- **Who made it, and why:**
- **What one row is:**
- **Size:** rows, persons, days, positive rows
- **How the labels were made:** injected by design, simulated, or observed
- **Known limits:** (for example: synthetic users, one organisation, simulated benign activity)
- **Personal data:** none, pseudonymous or identifiable
- **Where it is stored, and who can read it:**
- **Checks I ran:** row counts against the published figures, missing values, date range
- **Allowed claims:** what this dataset can and cannot support

## Datasets planned for this study

| Dataset | Role | Row counts to check against | Limit to state in the thesis |
|---|---|---|---|
| Cook County opioid counts (with the decision baseline) | rebuild of the decision baseline | as in the baseline's files | public health counts, not security data |
| CERT r4.2 | development | 330,452 user-days, 966 positive (transfer baseline) | synthetic organisation |
| CERT r5.2 | held-out transfer test | 693,649 user-days, 1,307 positive (transfer baseline) | synthetic organisation |
| SPEDIA | sensitivity only | 256 user-days, 82 positive | very small, benign activity simulated |
| LANL | sensitivity only | see the source | labels are red-team events |
| Expert panel answers | control catalogue and capacity | your own count | opinions of a named group of experts |
| Analyst ratings | usefulness of the ranked lists | your own count | ratings of lists built from public data |

No finding about organisations in Ghana follows from CERT, SPEDIA or LANL. Those datasets test
the method. Only the expert and rater data speak about local practice.
