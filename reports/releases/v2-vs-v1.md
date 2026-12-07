# Release report: v2 vs v1

**Verdict: PASS**
(0 failed blocker(s), 1 warning(s), 0 skipped)

## Checks

| check | status | severity | details |
|---|---|---|---|
| data_source_consistent | PASS | blocker | models and gate both use real data |
| feature_schema | PASS | blocker | all features match the feature module; encoders present |
| feature_parity | PASS | blocker | 500 validation rows: features and model inputs identical |
| not_worse_than_champion | PASS | blocker | PR-AUC v2 vs v1: val 0.5786 vs 0.2511, test 0.5126 vs 0.1858 (tolerance 0) |
| cost_improvement | PASS | blocker | test expected cost v2 16539.0 vs v1 26913.0 (cost ratio 10:1) |
| threshold_valid | PASS | blocker | threshold 0.0730 chosen on val; validation alert rate 5.91% (band 0.1%-20%) |
| distribution_match | PASS | blocker | PSI train vs 2000 serving-path validation rows: TransactionAmt=0.015, txn_count_24h=0.012, amt_ratio_to_card_mean=0.014, C1=0.011, C13=0.029, D1=0.025, ProductCD=0.076 (warn 0.1, block 0.25) |
| label_shuffle | PASS | blocker | PR-AUC with shuffled training labels 0.0309 vs validation base rate 0.0341 (allowed +0.02) |
| time_vs_random_split | WARN | warning | fast model PR-AUC: time split 0.5014, random split 0.6381 (difference +0.1367, warn above +0.1); a random split would overstate quality |
| no_future_features | PASS | blocker | strongest single feature C4 has AUC 0.684 (leak limit 0.98); features identical on data cut at 3 points |

## Metrics

| model | split | PR-AUC | recall @ precision 90% | expected cost | threshold |
|---|---|---|---|---|---|
| v2 | val | 0.5786 | 0.234 | 12834.0 | 0.0730 |
| v2 | test | 0.5126 | 0.150 | 16539.0 | 0.0730 |
| v1 | val | 0.2511 | 0.079 | 22863.0 | 0.1051 |
| v1 | test | 0.1858 | 0.018 | 26913.0 | 0.1051 |

Metrics are recomputed from the stored models on the data source named below. Expected cost is the total on the split: false negatives x cost ratio + false positives x 1, each model at its own stored threshold.

## Context

- Cost ratio (FN:FP): 10.0:1
- Data source: real
- v2 was trained on: real data
- v1 was trained on: real data
- Git commit: e61e3347ec19c78156d534aaf1d87b379aed7b9a
- Generated at: 2026-12-03T07:37:04+00:00

## Assumptions

- The cost ratio 10.0:1 is an assumption, not business data (D15).
- Dates are synthetic: day 0 maps to 2017-12-01 (D3, D24). The dataset has no real calendar.
- The time split is by day_index: train 0-119, validation 120-149, test 150-181 (D12).
