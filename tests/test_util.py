"""Tests for russell.util.extract_json."""
from russell.util import extract_json


def test_pure_json():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_fenced_json():
    src = "```json\n{\"a\": 1}\n```"
    assert extract_json(src) == {"a": 1}


def test_fenced_no_lang():
    src = "```\n{\"k\": [1, 2]}\n```"
    assert extract_json(src) == {"k": [1, 2]}


def test_prose_around_json():
    src = "Sure, here you go:\n{\"action\": \"x\", \"args\": {\"k\": 1}}\nDone."
    assert extract_json(src) == {"action": "x", "args": {"k": 1}}


def test_brace_inside_string():
    """Trailing `}` inside a string must not terminate the scan early."""
    src = '{"s": "has } brace inside", "n": 2}'
    assert extract_json(src) == {"s": "has } brace inside", "n": 2}


def test_escaped_quote_inside_string():
    src = '{"s": "with \\"escaped\\" quotes"}'
    assert extract_json(src) == {"s": 'with "escaped" quotes'}


def test_invalid_returns_none():
    assert extract_json("no json here at all") is None
    assert extract_json("") is None


def test_picks_first_object():
    src = '{"first": 1} then {"second": 2}'
    assert extract_json(src) == {"first": 1}
