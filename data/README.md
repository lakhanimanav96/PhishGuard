# Data

* `raw/url_features_extracted1.csv` – LegitPhish export (URL, 16 lexical features, `ClassLabel`). Not committed; place it here.
* `processed/clean.csv` – created by `python -m ml.preprocessing.clean_data`
* `processed/split.csv` – created by `python -m ml.preprocessing.split_data` (domain-grouped 70/15/15)

**Label convention:** raw `ClassLabel` 0 = malicious, 1 = legitimate. The pipeline uses `is_malicious = 1 - ClassLabel`.
See `notebooks/01_data_exploration.ipynb` for the audit that motivates the grouped split and the stress test.
