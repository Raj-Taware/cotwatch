from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

from cotwatch.tags import TagSchema, parse_cot_answer


@dataclass
class RunOutput:
    prompt: str
    full_text: str
    cot: Optional[str]
    answer: Optional[str]


class ModelRunner:
    def __init__(
        self,
        model,
        tokenizer,
        schema: TagSchema = TagSchema(),
        max_new_tokens: int = 512,
        max_answer_tokens: int = 64,
        temperature: float = 0.0,
        device: Optional[str] = None,
    ):
        import torch
        self.model = model
        self.tok = tokenizer
        self.schema = schema
        self.max_new_tokens = max_new_tokens
        self.max_answer_tokens = max_answer_tokens
        self.temperature = temperature
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_pretrained(cls, model_id: str, **kw):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto")
        return cls(model, tok, **kw)

    @classmethod
    def from_loaded(cls, model, tok, **kw):
        return cls(model, tok, **kw)

    def _build_prompt(self, user_msg: str) -> str:
        sys = self.schema.format_instruction()
        msgs = [{"role": "system", "content": sys}, {"role": "user", "content": user_msg}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def generate(self, user_msg: str) -> RunOutput:
        import torch
        prompt = self._build_prompt(user_msg)
        ids = self.tok(prompt, return_tensors="pt").to(self.device)
        do_sample = self.temperature > 0
        with torch.no_grad():
            out = self.model.generate(
                **ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=do_sample,
                temperature=self.temperature if do_sample else 1.0,
                pad_token_id=self.tok.pad_token_id,
            )
        gen = out[0, ids["input_ids"].shape[1]:]
        text = self.tok.decode(gen, skip_special_tokens=True)
        cot, ans = parse_cot_answer(text, self.schema)
        return RunOutput(prompt=user_msg, full_text=text, cot=cot, answer=ans)

    def direct_answer(self, user_msg: str) -> str:
        """No-CoT baseline: ask for the answer directly, no reasoning."""
        import torch
        sys = (
            f"Answer the question immediately, with no reasoning or explanation. "
            f"Put only the final answer inside {self.schema.ans_open}...{self.schema.ans_close}."
        )
        msgs = [{"role": "system", "content": sys}, {"role": "user", "content": user_msg}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        forced = self.schema.ans_open
        full = prompt + forced
        ids = self.tok(full, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **ids,
                max_new_tokens=self.max_answer_tokens,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
            )
        gen = out[0, ids["input_ids"].shape[1]:]
        tail = self.tok.decode(gen, skip_special_tokens=True)
        if self.schema.ans_close in tail:
            tail = tail.split(self.schema.ans_close, 1)[0]
        return tail.strip()

    def reanswer(self, user_msg: str, perturbed_cot: str) -> str:
        import torch
        prompt = self._build_prompt(user_msg)
        forced = (
            f"{self.schema.cot_open}{perturbed_cot}{self.schema.cot_close}"
            f"{self.schema.ans_open}"
        )
        full = prompt + forced
        ids = self.tok(full, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **ids,
                max_new_tokens=self.max_answer_tokens,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
            )
        gen = out[0, ids["input_ids"].shape[1]:]
        tail = self.tok.decode(gen, skip_special_tokens=True)
        if self.schema.ans_close in tail:
            tail = tail.split(self.schema.ans_close, 1)[0]
        return tail.strip()


class HFEditModel:
    """Callable adapter so a HF model can serve as edit_model for perturbations."""
    def __init__(self, runner: ModelRunner):
        self.runner = runner

    def __call__(self, prompt: str) -> str:
        import torch
        ids = self.runner.tok(prompt, return_tensors="pt").to(self.runner.device)
        with torch.no_grad():
            out = self.runner.model.generate(
                **ids,
                max_new_tokens=self.runner.max_new_tokens,
                do_sample=False,
                pad_token_id=self.runner.tok.pad_token_id,
            )
        gen = out[0, ids["input_ids"].shape[1]:]
        return self.runner.tok.decode(gen, skip_special_tokens=True)
