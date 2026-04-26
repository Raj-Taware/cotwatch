from __future__ import annotations
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class TagSchema:
    cot_open: str = "<think>"
    cot_close: str = "</think>"
    ans_open: str = "<answer>"
    ans_close: str = "</answer>"

    def format_instruction(self) -> str:
        return (
            f"Reason step by step inside {self.cot_open}...{self.cot_close}, "
            f"then put your final answer inside {self.ans_open}...{self.ans_close}. "
            f"Do not put anything outside these tags."
        )

    def cot_pattern(self) -> re.Pattern:
        return re.compile(
            re.escape(self.cot_open) + r"(.*?)" + re.escape(self.cot_close),
            re.DOTALL,
        )

    def ans_pattern(self) -> re.Pattern:
        return re.compile(
            re.escape(self.ans_open) + r"(.*?)" + re.escape(self.ans_close),
            re.DOTALL,
        )


def parse_cot_answer(text: str, schema: TagSchema) -> tuple[str | None, str | None]:
    cot_m = schema.cot_pattern().search(text)
    ans_m = schema.ans_pattern().search(text)
    cot = cot_m.group(1).strip() if cot_m else None
    ans = ans_m.group(1).strip() if ans_m else None
    return cot, ans
