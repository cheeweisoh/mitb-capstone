from functools import lru_cache, partial

import torch
from openai import OpenAI
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

_client = OpenAI()

class Truncated(RuntimeError):
    """The model hit max_tokens. Its own class so callers can escalate the budget
    instead of retrying an identical call that will truncate identically."""

def chatgpt(system: str, user: str, model: str = "gpt-4o-mini",
            max_tokens: int = 512, temperature: float = 0, json_mode: bool = False) -> str:
    r = _client.chat.completions.create(
        model=model, temperature=temperature, max_tokens=max_tokens,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        **({"response_format": {"type": "json_object"}} if json_mode else {}))
    choice = r.choices[0]
    if choice.finish_reason == "length":
        raise Truncated(f"hit max_tokens={max_tokens} ({r.usage.completion_tokens} completion tokens)")
    return (choice.message.content or "").strip()


def trim_tail(text: str) -> str:
    cut = max(text.rfind(c) for c in ".!?")
    return text[:cut + 1] if cut > 0 else text


# The OpenBioLLM repo ships a tokenizer with no chat_template, so render() would
# fall through to FALLBACK_TEMPLATE and hand a Llama-3 instruct model plain prose.
# Same template the v2 generator_adapters.py assigned for this model.
LLAMA3_CHAT_TEMPLATE = """{{ bos_token }}{% for message in messages %}<|start_header_id|>{{ message['role'] }}<|end_header_id|>

{{ message['content'] | trim }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>

{% endif %}"""

MODELS = {
    # Gemma ends a turn with <end_of_turn> (106), but tokenizer.eos_token is <eos>
    # (1). Without this, generate() never sees a stop, and greedy decoding loops the
    # answer under invented "title:/text:" scaffolding until it hits max_tokens.
    "medgemma":   {"model_id": "google/medgemma-4b-it", "vision": True,
                   "stop_tokens": ["<end_of_turn>"]},
    "openbio":    {"model_id": "aaditya/Llama3-OpenBioLLM-8B", "stop_tokens": ["<|eot_id|>"],
                   "chat_template": LLAMA3_CHAT_TEMPLATE},
    "iimedical":  {"model_id": "Intelligent-Internet/II-Medical-8B",
                   "template_kwargs": {"thinking": False}, "prefill": "<think>\n</think>\n"},
    # The only arm whose context window cannot hold the standard 10k-char excerpt
    # block: 2048 positions total, of which the fixed prompt boilerplate already
    # eats 678. With a 256-token draft budget that leaves 1792 for the prompt, and
    # 2500 chars of excerpts lands the whole corpus under it (measured p100 = 1774).
    # Bigger values do not error -- Llama-2 RoPE just extrapolates past what it was
    # trained on and the draft degrades quietly, which is how this went unnoticed.
    # 256 is not a real cut: drafts are two to three sentences, ~100 tokens.
    "meditron":   {"model_id": "epfl-llm/meditron-7b",
                   "max_context_chars": 2500, "max_tokens": 256},
}

FALLBACK_TEMPLATE = "System: {system}\n\n{user}\n\nAnswer:"

def render(templater, system: str, user: str, vision: bool = False,
           template_kwargs: dict | None = None) -> str:
    if getattr(templater, "chat_template", None) is None:
        return FALLBACK_TEMPLATE.format(system=system, user=user)

    wrap = (lambda t: [{"type": "text", "text": t}]) if vision else (lambda t: t)
    apply = lambda msgs: templater.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=False, **(template_kwargs or {}))
    try:
        return apply([{"role": "system", "content": wrap(system)},
                      {"role": "user",   "content": wrap(user)}])
    except Exception:
        return apply([{"role": "user", "content": wrap(f"{system}\n\n{user}")}])

class HFChat:
    """Local HF model behind the same (system, user, ...) -> str signature the loop
    already calls, so every llm= seam swaps without the loop changing."""

    def __init__(self, name: str, **overrides):
        cfg = {**MODELS.get(name, {"model_id": name}), **overrides}
        self.model_id = cfg["model_id"]
        self.vision = cfg.get("vision", False)
        self.prefill = cfg.get("prefill", "")
        self.template_kwargs = cfg.get("template_kwargs")

        if self.vision:
            processor = AutoProcessor.from_pretrained(self.model_id)
            self.templater, self.tok = processor, processor.tokenizer
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_id, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa")
        else:
            self.templater = self.tok = AutoTokenizer.from_pretrained(
                self.model_id, use_fast=not cfg.get("slow_tokenizer", False))
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, dtype=torch.bfloat16, device_map="auto")

        if cfg.get("chat_template"):
            self.templater.chat_template = cfg["chat_template"]

        self.eos_ids = {self.tok.eos_token_id} | {
            self.tok.convert_tokens_to_ids(t) for t in cfg.get("stop_tokens", [])}
        self.eos_ids.discard(None)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def __call__(self, system: str, user: str, model: str | None = None,
                 max_tokens: int = 512, temperature: float = 0.0,
                 json_mode: bool = False, truncate_ok: bool = False) -> str:
        """`model` is accepted and ignored -- it exists only so call sites written
        against chatgpt() keep working. json_mode is emulated by priming the reply
        with '{': open models don't honour a JSON response_format, but they reliably
        continue a JSON object once its first token is on the page."""
        prompt = render(self.templater, system, user, self.vision, self.template_kwargs)
        prompt += self.prefill + ("{" if json_mode else "")
        inputs = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)

        sample = temperature > 0
        with torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=sample,
                **({"temperature": temperature} if sample else {}),
                eos_token_id=list(self.eos_ids), pad_token_id=self.pad_id)

        new = out[0][inputs["input_ids"].shape[-1]:]
        text = self.tok.decode(new, skip_special_tokens=True).strip()
        if len(new) >= max_tokens and int(new[-1]) not in self.eos_ids:
            # The verifier/gate escalate on Truncated and need the raise. A draft
            # can't -- there is no handler above it -- so trim the dangling
            # sentence and let the verifier judge what survived.
            if not truncate_ok:
                raise Truncated(f"hit max_tokens={max_tokens} ({len(new)} completion tokens)")
            text = trim_tail(text)
        return ("{" + text) if json_mode else text

    def batch(self, system: str, users: list[str], max_tokens: int = 256) -> list[str]:
        """Left padding so every sequence ends at the same offset -- one input_len
        slices the generated tokens out of the whole batch."""
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        prompts = [render(self.templater, system, u, self.vision, self.template_kwargs) + self.prefill
                   for u in users]
        enc = self.tok(prompts, return_tensors="pt", padding=True,
                       add_special_tokens=False).to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=False,
                                      eos_token_id=list(self.eos_ids), pad_token_id=self.pad_id)
        n = enc["input_ids"].shape[-1]
        return [trim_tail(self.tok.decode(o[n:], skip_special_tokens=True).strip()) for o in out]

_CACHE: dict[str, HFChat] = {}

def load_llm(name: str = "medgemma", **overrides) -> HFChat:
    """Cached so re-running cells doesn't reload weights."""
    if overrides or name not in _CACHE:
        _CACHE[name] = HFChat(name, **overrides)
    return _CACHE[name]


@lru_cache(maxsize=None)
def draft_llm():
    """A factory, not a module-level partial: importing this module must not pull
    4B of MedGemma weights onto the device. `.func` on the result is still the
    HFChat, which answer_many_batched needs for .batch()."""
    return partial(load_llm("medgemma"), max_tokens=768, truncate_ok=True)

# draft_llm = partial(chatgpt, max_tokens=512)
hyde_llm     = partial(chatgpt, max_tokens=256)
gate_llm     = partial(chatgpt, max_tokens=1536, json_mode=True)
verifier_llm = partial(chatgpt, max_tokens=1024)
