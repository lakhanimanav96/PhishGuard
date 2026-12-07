# Data

* `raw/url_features_extracted1.csv` – LegitPhish export (URL, 16 lexical features, `ClassLabel`). Not committed; place it here.
* `processed/clean.csv` – created by `python -m ml.preprocessing.clean_data`
* `processed/split.csv` – created by `python -m ml.preprocessing.split_data` (domain-grouped 70/15/15)

**Label convention:** raw `ClassLabel` 0 = malicious, 1 = legitimate. The pipeline uses `is_malicious = 1 - ClassLabel`.
See `notebooks/01_data_exploration.ipynb` for the audit that motivates the grouped split and the stress test.

## Dataset notes (from the audit)
* 101,219 rows, 1 missing label and 346 duplicate URLs -> 100,872 after cleaning (62.9% malicious).
* Legitimate URLs are 98.9% bare homepages; 99.2% start with `www.`. Malicious URLs are 77% raw-IP hosts (many malware payloads).
* The CSV is not redistributed here; obtain LegitPhish from its original source and check its license.
