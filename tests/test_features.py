from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.features.url_features import FEATURE_NAMES, extract_features, extract_features_df

RAW = Path("data/raw/url_features_extracted1.csv")


def test_ip_url():
    f = extract_features("http://113.230.244.2:44847/bin.sh")
    assert f["has_ip_address"] == 1 and f["https_flag"] == 0
    assert f["url_length"] == 33 and f["path_length"] == 7
    assert f["token_count"] == 8 and f["tld_length"] == 7      # ':port' stays in last label
    assert f["number_of_digits"] == 15 and f["percentage_numeric_chars"] == pytest.approx(45.4545, abs=1e-3)


def test_legit_homepage():
    f = extract_features("https://www.water.com")
    assert f["https_flag"] == 1 and f["has_ip_address"] == 0 and f["path_length"] == 0
    assert f["token_count"] == 5 and f["subdomain_count"] == 1
    assert f["tld_popularity"] == 1 and f["domain_name_length"] == 5 and f["tld_length"] == 3


def test_suspicious_extension_is_a_suffix_of_path():
    assert extract_features("http://a.com/prog/x.exe")["suspicious_file_extension"] == 1
    assert extract_features("http://a.com/prog/x.exe?v=1")["suspicious_file_extension"] == 1
    assert extract_features("http://a.com/readme.html")["suspicious_file_extension"] == 0


def test_hyphen_and_query_params():
    f = extract_features("http://my-bank.example.org/login?a=1&b=2")
    assert f["has_hyphen_in_domain"] == 1 and f["query_param_count"] == 2


def test_never_crashes_on_garbage():
    for bad in ["", "   ", "http://[::1", "ht!tp://%%%", "a" * 5000]:
        out = extract_features(bad)
        assert set(out) == set(FEATURE_NAMES)


@pytest.mark.skipif(not RAW.exists(), reason="raw CSV not present")
def test_matches_training_csv_on_a_sample():
    df = pd.read_csv(RAW).dropna(subset=["ClassLabel"]).sample(5000, random_state=0)
    mine = extract_features_df(df["URL"])
    for col in FEATURE_NAMES:
        agree = np.isclose(mine[col].to_numpy(float), df[col].to_numpy(float), atol=1e-4).mean()
        assert agree >= 0.999, f"{col}: {agree:.4%}"
