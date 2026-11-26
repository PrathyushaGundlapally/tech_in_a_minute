from pipeline.common import load_config
from pipeline.rank import Ranker


def test_profile_match():
    r = Ranker(load_config()["profile"])
    p, topic, _ = r.profile_match("New MCP server for agents", "tool calling agents")
    assert p > 0.5 and topic == "Agents & MCP"
    p2, _, _ = r.profile_match("New iPhone case colors", "Apple has new colors")
    assert p2 == 0
    p3, _, m = r.profile_match("Databricks Genie trusted assets", "AI/BI genie spaces")
    assert "stack" in m
