# Presentation guide

## Suggested six-slide story

### 1. The question

Explain the 365-day adverse waitlist outcome and why earlier risk insight could be useful. Describe this as an exploratory prediction project—not an allocation system or treatment recommendation.

### 2. The data

Show the processed cohort (439,887 records, 51 features, 3.9981% positive cases) and distinguish it from the 494,862 source rows reported by the saved preprocessing run. State that the reviewed artifacts do not fully account for the difference.

### 3. The evaluation challenge

Use the 0.50 confusion matrix to make class imbalance concrete: 96.0% accuracy, but 0 of 3,517 adverse test cases detected. Explain why recall, precision, and AP matter.

### 4. What the baselines found

Compare Logistic A/B and Random Forest A/B using the single metadata-based table in [Model results](02_model_results.md). Say that Random Forest B ranked highest among the saved candidates (test AP 0.1075; ROC-AUC 0.7001), while remaining below the project's listed ROC-AUC/AP targets.

### 5. The operating trade-off

Use one threshold example at a time. At Logistic B threshold 0.04, recall is 65.7% but precision is 6.6%, with 32,744 false positives. Explain that this illustrates a workload trade-off, not a recommended clinical cutoff. Correct the cutoff graphic's accuracy label to 61.4% if presenting the displayed matrix.

### 6. What remains before use

Present subgroup differences and the need for patient-level leakage checks, temporal/external validation, calibration, uncertainty intervals, and workflow evaluation. Close with the model as a research baseline that merits further study.

## Speaker notes and Q&A

- **“Which model won?”** Random Forest B was strongest on the saved ranking metrics among the four baselines. “Best among these experiments” is more accurate than “best clinical model.”
- **“Why not use 96% accuracy?”** The default threshold labels every case negative and misses all 3,517 test events.
- **“Can a lower threshold fix it?”** It can increase recall, but the 0.04 Logistic B example generates 32,744 false positives. The acceptable balance depends on a validated operational capacity and clinical utility.
- **“Is a 0.04 cutoff calibrated?”** No. A decision cutoff and probability calibration are different concepts.
- **“Is it fair?”** The audit shows subgroup differences, but point estimates alone do not establish fairness. The current evidence is a reason for further evaluation, not a fairness certification.
- **“Does feature importance tell us what causes the outcome?”** No. It describes patterns used by this fitted model; it does not establish causality.
- **“Does it improve allocation or save lives?”** The reviewed work does not test those outcomes.

## Visual selection

Use the current repository figures in [Model results](02_model_results.md) and label their source/revision. Avoid placing the current and previous output revisions side by side as if they were independent replications. See [asset provenance](assets/README.md) for what was copied and why.

