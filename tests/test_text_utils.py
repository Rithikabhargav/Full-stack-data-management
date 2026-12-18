"""UC-01 Text repair: broken HTML entities, tags, URLs and whitespace are cleaned before profiling and modelling."""
import json

import numpy as np

from dq.text_utils import ARTIFACT_PATTERNS, CHAR_FEATURES, Vocab, char_ngram_matrix, clean_text, tokenize


def test_clean_text_repairs_ag_news_entities():
    assert clean_text("Apple#39;s shares rose") == "Apple's shares rose"
    assert clean_text("He said quot;yes quot; today") == 'He said "yes " today'


def test_clean_text_strips_tags_urls_and_backslashes():
    assert clean_text("<b>Big</b> news\\ see http://example.com   now") == "Big news see now"


def test_clean_text_handles_non_strings():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_tokenize_lowercases_and_keeps_contractions():
    assert tokenize("It's 2 o'clock, NOT 3!") == ["it's", "2", "o'clock", "not", "3"]


def test_artifact_patterns_detect_known_problems():
    assert ARTIFACT_PATTERNS["broken_html_entity"].search("Apple#39;s")
    assert ARTIFACT_PATTERNS["html_tag"].search("<p>text</p>")
    assert ARTIFACT_PATTERNS["spreadsheet_error"].search("#VALUE!")
    assert not ARTIFACT_PATTERNS["url"].search("plain sentence")


def test_vocab_build_encode_and_roundtrip(tmp_path):
    vocab = Vocab.build([["a", "b", "a"], ["a", "c"]], min_freq=2)
    assert vocab.itos[:3] == [Vocab.PAD, Vocab.UNK, "a"]
    assert vocab.encode(["a", "zzz"], max_len=4) == [2, 1, 0, 0]
    assert vocab.oov_rate(["a", "zzz"]) == 0.5
    path = tmp_path / "vocab.json"
    vocab.save(path)
    assert json.loads(path.read_text(encoding="utf-8")) == vocab.itos
    assert Vocab.load(path).stoi == vocab.stoi


def test_char_ngram_matrix_shape_and_norm():
    m = char_ngram_matrix(["hello world", None, ""])
    assert m.shape == (3, CHAR_FEATURES)
    assert np.isclose(np.sqrt(m[0].multiply(m[0]).sum()), 1.0, atol=1e-5)
    assert m[1].nnz == 0
