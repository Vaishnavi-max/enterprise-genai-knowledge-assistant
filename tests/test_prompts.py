
from app.prompts import validate_citations


SOURCES = [
    {"citation": "[S1]"},
    {"citation": "[S2]"},
]


def test_valid_citations():
    assert validate_citations(
        "The company was founded in 2015 [S1].",
        SOURCES,
    )


def test_multiple_valid_citations():
    assert validate_citations(
        "The company was founded in 2015 [S1]. "
        "Its headquarters are in Bengaluru [S2].",
        SOURCES,
    )


def test_invalid_citation():
    assert not validate_citations(
        "The company was founded in 2015 [S99].",
        SOURCES,
    )


def test_mixed_valid_and_invalid_citations():
    assert not validate_citations(
        "The company was founded in 2015 [S1] [S99].",
        SOURCES,
    )


def test_answer_without_citations():
    assert not validate_citations(
        "The company was founded in 2015.",
        SOURCES,
    )


def test_malformed_unicode_citation():
    assert not validate_citations(
        "The company was founded in 2015 【S1】.",
        SOURCES,
    )
