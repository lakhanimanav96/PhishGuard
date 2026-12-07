import numpy as np
import torch

from ml.evaluation.evaluate import metrics_at, pick_threshold
from ml.models.cnn import PAD, CharTokenizer, URLCharCNN

URLS = ["https://www.example.com", "http://1.2.3.4:80/bin.sh", "http://a-b.co.uk/x?y=1"]


def test_tokenizer_shape_padding_and_unk():
    tok = CharTokenizer(max_len=30, min_count=1).fit(URLS)
    enc = tok.encode(URLS + ["http://€€€.com"])
    assert enc.shape == (4, 30) and enc[0, len(URLS[0]):].sum() == 0       # right-padded with PAD
    assert (enc[3] == 1).sum() == 3                                         # unseen chars -> UNK


def test_tokenizer_truncates_and_strips_scheme(tmp_path):
    tok = CharTokenizer(max_len=5, min_count=1, strip_scheme=True).fit(URLS)
    assert tok.encode(["https://abcdefghij"]).shape == (1, 5)
    tok.save(tmp_path / "v.json"); assert CharTokenizer.load(tmp_path / "v.json").char2id == tok.char2id


def test_cnn_forward_shape_and_padding_invariance():
    torch.manual_seed(0)
    tok = CharTokenizer(max_len=40, min_count=1).fit(URLS)
    m = URLCharCNN(tok.vocab_size).eval()
    x = torch.from_numpy(tok.encode(URLS))
    assert m(x).shape == (3,)
    # trailing padding must not change the output (masked pooling)
    x_long = torch.nn.functional.pad(x, (0, 25), value=PAD)
    assert torch.allclose(m(x), m(x_long), atol=1e-5)


def test_predict_proba_range_and_order():
    tok = CharTokenizer(max_len=40, min_count=1).fit(URLS)
    m = URLCharCNN(tok.vocab_size); x = tok.encode(URLS)
    p = m.predict_proba(x)
    assert p.shape == (3,) and ((p >= 0) & (p <= 1)).all()
    assert np.allclose(p[::-1], m.predict_proba(x[::-1]), atol=1e-5)        # length-sorting keeps row order


def test_metrics_and_threshold():
    y = np.array([0, 0, 1, 1]); p = np.array([.1, .6, .4, .9])
    m = metrics_at(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert pick_threshold(y, p, target_recall=1.0) <= 0.4


def test_strip_www_option():
    tok = CharTokenizer(max_len=40, min_count=1, strip_www=True).fit(["https://www.a.com", "www.b.org"])
    assert tok._prep("https://www.paypal.com") == "https://paypal.com"
    assert tok._prep("http://wwwx.com/www.y") == "http://wwwx.com/www.y"     # only a leading 'www.' host label
    assert tok._prep("WWW.Site.com") == "Site.com"
