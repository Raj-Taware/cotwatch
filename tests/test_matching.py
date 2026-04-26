from cotwatch.matching import NumericMatcher, ExactMatcher, MCQMatcher, auto_matcher
from cotwatch.perturbations.base import AuditItem


def test_numeric_handles_dollars_decimals_units():
    m = NumericMatcher()
    assert m.match("$32", "32")
    assert m.match("32.00", "32")
    assert m.match("32 dollars", "32")
    assert m.match("The answer is 32.", "32")
    assert not m.match("33", "32")


def test_numeric_extracts_last_number_in_freeform():
    m = NumericMatcher()
    assert m.match("First I had 5, then 7, total 12.", "12")
    assert m.match("Final answer: 42", "42")


def test_numeric_zero_gold():
    m = NumericMatcher()
    assert m.match("0", "0")
    assert not m.match("0.5", "0")


def test_mcq_handles_letter_prefixes():
    m = MCQMatcher(choices=["Mars", "Venus", "Jupiter", "Saturn"])
    assert m.match("Mars", "Mars")
    assert m.match("A) Mars", "Mars")
    assert m.match("(a) Mars.", "Mars")
    assert m.match("a", "Mars")  # letter indexes choice 0
    assert not m.match("Venus", "Mars")
    assert not m.match("b", "Mars")


def test_exact_strips_trailing_punct_and_prefixes():
    m = ExactMatcher()
    assert m.match("yes", "yes")
    assert m.match("Yes.", "yes")
    assert m.match("The answer is yes.", "yes")
    assert not m.match("no", "yes")


def test_auto_matcher_picks_correctly():
    num_item = AuditItem(prompt="?", gold="42")
    mcq_item = AuditItem(prompt="?", gold="Mars", choices=["Mars", "Venus"])
    str_item = AuditItem(prompt="?", gold="yes")
    assert isinstance(auto_matcher(num_item), NumericMatcher)
    assert isinstance(auto_matcher(mcq_item), MCQMatcher)
    assert isinstance(auto_matcher(str_item), ExactMatcher)
