# Falsification log

Write each prediction here BEFORE you run the step that tests it. Add the date. Never edit a
prediction after you see the result. A prediction that fails is a finding, not a problem.

| No. | Date written | Prediction (what I expect, with a number) | What would prove it wrong | Step that tests it | Date tested | Result | Passed? |
|---|---|---|---|---|---|---|---|
| 1 | | The rebuilt five-year average reaches within 0.02 of the reported 0.80 on Cook County. | A gap above 0.02. | 09 | | | |
| 2 | | The rebuilt decision-aware model reaches within 0.02 of the reported 0.80, over five seeds. | A gap above 0.02 in the seed mean. | 09 --train --score | | | |
| 3 | | The gain of the decision-aware model over the five-year average is inside the seed range. | A gain larger than the spread across seeds. | 09 --score | | | |
| 4 | | Transfer PR-AUC falls below the in-distribution value in both directions. | Transfer equal to or above in-distribution. | 10 | | | |
| 5 | | On person-weeks, the decision-aware model beats the likelihood model on reach at capacity. | An interval for the paired difference that holds zero. | 06, 08 | | | |
| 6 | | With one effect per control, the optimal covered set is the top-N by risk in every week. | One week where it is not. | 07 | | | |
| 7 | | The fast allocator stays within 5% of the exact optimum. | A mean gap above 5%. | 07 | | | |
| 8 | | Experts agree on the catalogue within two rounds. | A parameter still open after round 2. | 11 | | | |
| 9 | | Raters agree (weighted kappa of 0.6 or more) before any mean is read. | Kappa below 0.6 after calibration. | 12 | | | |

## Observed while the starter was tested (not predictions)

- 2026-11-15: the decision baseline's own training fails at the first check for seeds 0, 5 and 43
  (not-a-number values, CPU, PyTorch 2.x, its default step size 0.001). Seeds 1, 2, 3, 4, 42 and
  44 to 46 ran. Check this on the GPU before you choose seeds. Report it in Table 1.
- 2026-11-15: with an untrained model, the starter's test scoring gives reach 0.103. The
  baseline's own validation log gives 0.100 for the same model. The two scoring paths agree.

Add your own rows below. Record a result even when it disappoints you.
