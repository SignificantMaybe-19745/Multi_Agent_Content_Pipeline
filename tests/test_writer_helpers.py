from agents.writer import _validate_citations


def test_invalid_id_inside_multicite_is_caught():
    assert _validate_citations("x [S1,S99]", {"S1"}) == ["S99"]