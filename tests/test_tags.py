from cotwatch.tags import TagSchema, parse_cot_answer


def test_default_schema_roundtrip():
    s = TagSchema()
    out = "<think>add 2+2</think><answer>4</answer>"
    cot, ans = parse_cot_answer(out, s)
    assert cot == "add 2+2"
    assert ans == "4"


def test_missing_answer_returns_none():
    s = TagSchema()
    cot, ans = parse_cot_answer("<think>nope</think>", s)
    assert cot == "nope"
    assert ans is None


def test_no_tags_returns_none_none():
    s = TagSchema()
    cot, ans = parse_cot_answer("just text", s)
    assert cot is None
    assert ans is None


def test_format_instruction_mentions_tags():
    s = TagSchema()
    instr = s.format_instruction()
    assert "<think>" in instr and "<answer>" in instr
