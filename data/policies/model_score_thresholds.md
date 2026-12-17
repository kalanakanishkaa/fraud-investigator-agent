# Fraud Model Score Thresholds

The fraud model returns a probability between 0 and 1.

- Score below 0.20: LOW risk, no action unless other rules trigger.
- Score from 0.20 to 0.50: MEDIUM risk, recommend monitoring.
- Score above 0.50: HIGH risk, recommend analyst review.
- The model score is one signal and must be combined with other evidence.
