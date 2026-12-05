
# Fairness, interpretation, and limitations

## Subgroup evidence

The current aggregate subgroup audit evaluates the Random Forest B output at a 0.04 cutoff. The overall ROC-AUC is about 0.7001. Selected subgroup results include:

| Subgroup | Candidates | Events | ROC-AUC | False-negative rate |
|---|---:|---:|---:|---:|
| Black | 25,808 | 921 | 0.6455 | 43.9% |
| Senior (65+) | 20,637 | 1,294 | 0.6483 | 12.3% |
| Younger than 35 | 20,226 | 372 | 0.6759 | 74.7% |
| Asian | 6,669 | 193 | 0.7123 | 45.1% |
| Other / Multiracial | 2,130 | 80 | 0.7624 | 22.5% |

These are not interchangeable measures. AUC describes ranking across thresholds; false-negative and false-positive rates here describe one specific 0.04 cutoff. The wide range of error rates means the model should not be described as “fair” based on aggregate performance. The “Other / Multiracial” estimate has a smaller event count and should be interpreted with particular caution.

The [current subgroup table](assets/repository-current/subgroup_fairness_audit_results.csv) and [previous saved version](assets/repository-previous/subgroup_fairness_audit_results.csv) differ slightly. The figures and tables are preserved separately; use one named version consistently and regenerate results from a single documented model and cohort before making precise subgroup claims.

## Key limitations to state plainly

1. **Class imbalance and workload:** At 0.50, every model misses all test positives. Lower cutoffs find more cases but can flag tens of thousands of candidates; a clinical team would need a defined alert capacity and an independently validated operating policy.
2. **Generalization:** The primary evaluation is a stratified random split. The reviewed artifacts do not establish external-site, prospective, or temporal validation.
3. **Repeated records and leakage:** The explainability notebook flags repeated-patient handling, upstream preprocessing, and target leakage as unresolved. A record-level split could be optimistic if the same person appears on both sides; verify patient-level grouping and feature timing.
4. **Cohort accounting:** The saved source and processed row counts differ, and the reviewed material does not fully explain all exclusions.
5. **Calibration:** A low cutoff or a cutoff equal to event prevalence is not probability calibration. Calibration evidence is limited and should be regenerated with clear validation splits and probability-range support.
6. **Subgroup uncertainty:** The audit reports point estimates at one cutoff. Confidence intervals, repeated validation, and review of subgroup definitions are needed before drawing firm conclusions.
7. **Interpretability is not causality:** Coefficients, SHAP values, permutation importance, and dependence plots describe model behavior or associations; they do not prove causal risk factors, clinical validity, or equitable treatment.
8. **Time-to-event analysis:** The comparison notebook reports a Cox C-index and survival-style plots. The reviewed evidence does not establish that the analysis adequately handles competing risks or is ready for clinical use.
9. **Operational impact:** The notebooks do not demonstrate prospective workflow performance, benefit to patients, reduction in waiting-list mortality, or improved organ allocation.

## Constructive wording

Prefer:

> “The random forest showed the strongest ranking performance among the saved baselines. Its current operating points still involve substantial missed-case or false-alarm trade-offs, and subgroup and external validation remain necessary.”

Avoid claims such as “clinically proven,” “fair,” “saves lives,” “optimal allocation,” or “ready for deployment.” These conclusions are not established by the current evidence.

## Recommended next validation work

- Reconcile cohort exclusions and document exact endpoint construction and prediction-time feature availability.
- Confirm unique-patient handling; use patient-grouped splits if repeat records are present.
- Add temporal and, where possible, external-site validation.
- Predefine a decision threshold using a real capacity/utility policy, then validate that policy on data not used to select it.
- Assess calibration and report uncertainty intervals for overall and subgroup metrics.
- Review subgroup definitions, small-group counts, and potential harms with clinical and community stakeholders.
- Evaluate the model in a prospective workflow before any operational use.

