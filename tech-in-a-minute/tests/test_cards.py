from pipeline.cards import validate
from pipeline.common import normalize_url

SRC = "The model has a 128k context window and 3B active parameters. It supports tool calling."


def good():
    return {"title": "Small open reasoning model", "hook": "A reasoning model that runs on one GPU.",
            "what": "An open-weight model with a 128k context window.",
            "how": ["Mixture of experts with 3B active parameters", "Supports tool calling for agents"],
            "why": "Cheap to self-host for agent prototypes. Watch.", "label": "Watch", "type": "release", "tags": ["llm"]}


def test_good_card_passes():
    c = good()
    assert validate(c, SRC) == []
    assert c["label"] == "watch" and c["type"] == "Release"


def test_word_caps():
    c = good(); c["what"] = "word " * 45
    assert any("'what' has 45 words" in e for e in validate(c, SRC))


def test_filler_rejected():
    c = good(); c["hook"] = "A game-changer that will revolutionize agents."
    errs = validate(c, SRC)
    assert any("filler" in e for e in errs)


def test_invented_numbers_rejected():
    c = good(); c["what"] = "An open-weight model that beats GPT on 92% of tasks."
    assert any("92" in e for e in validate(c, SRC))


def test_how_must_be_2_to_3_bullets():
    c = good(); c["how"] = ["only one"]
    assert any("2 or 3" in e for e in validate(c, SRC))


def test_bad_label():
    c = good(); c["label"] = "must read"
    assert any("label" in e for e in validate(c, SRC))


def test_normalize_url():
    assert normalize_url("https://www.arxiv.org/pdf/2401.00001v2") == "https://arxiv.org/abs/2401.00001"
    assert normalize_url("https://x.com/a/?utm_source=t&id=3") == "https://x.com/a?id=3"
