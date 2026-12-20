# Model card

Fill this in when the first real model is trained. Update it when the model changes.

- **Model:** person-level count model with a softplus link, trained under three objectives
  (forecast fit, reach at capacity, and fit with a reach target).
- **Intended use:** research on ranking accounts for review under a fixed capacity.
- **Not for:** automatic action against any person. A ranked list is a prompt for human review.
- **Inputs:** weekly behaviour counts and each person's change from own history. No label, no
  identity attribute, no role or department field.
- **Output:** an expected count of malicious days for the coming week.
- **Training data:** (dataset, version, rows, date range)
- **Split:** later weeks and unseen persons form the test set. See `split_summary.csv`.
- **Headline results:** (reach at capacity with interval, seeds, held-out result)
- **Where it fails:** (for example: persons with short history, scenarios absent from training)
- **Fairness note:** report reach and review load by any group field the data holds. State when
  the data holds none.
- **Compute:** (machine, runtime per seed)
- **Version:** (git commit) **Date:** **Author:**
