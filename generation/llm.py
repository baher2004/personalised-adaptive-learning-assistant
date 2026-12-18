"""Tiny LLM layer: an open model (Qwen2.5-Instruct) run with Hugging Face Transformers.

Where it runs: on a GPU, normally Google Colab (owner decision: no heavy LLM on the team's
laptops). Why an open model: the brief rejects projects that only call a hosted LLM API, so
we load the open weights ourselves; no paid service is used.

Every other module only calls ask_llm / ask_llm_json, so this file is the only place
that knows how the model is run.
"""
import json
import re
import os
import time

import bc_config as C

_MODELS = {}          # model name -> (tokenizer, model), loaded once and then reused


def load_prompt(name: str, folder=None) -> str:
    """Prompts are stored as text files, not inside the code (Team Work Plan v2)."""
    folder = folder or C.PROMPTS_DIR
    return (folder / name).read_text(encoding="utf-8")


def llm_is_available() -> bool:
    """True if a CUDA GPU is present (or CPU use was explicitly allowed with LLM_ALLOW_CPU=1)."""
    if os.environ.get("LLM_ALLOW_CPU") == "1":
        return True
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _load(model_name: str):
    """Download (first time only, into the Colab disk) and load the model in half precision."""
    if model_name not in _MODELS:
        if not llm_is_available():
            raise RuntimeError("No CUDA GPU found. Run the LLM parts in Google Colab with a GPU runtime "
                               "(Runtime > Change runtime type > T4 GPU).")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        on_gpu = torch.cuda.is_available()
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float16 if on_gpu else torch.float32)   # fp16 halves GPU memory
        model.to("cuda" if on_gpu else "cpu").eval()
        _MODELS[model_name] = (tokenizer, model)
    return _MODELS[model_name]


def ask_llm(prompt: str, model: str = None, json_mode: bool = False,
            temperature: float = None, seed: int = None, prefill: str = None,
            max_new_tokens: int = None) -> str:
    """Send one prompt to the model (as a chat message) and return its text answer.

    json_mode: small models often ignore "return JSON only", so we write the start of the
    answer ourselves ("{", or a longer prefill such as '{"question": "'). The model must then
    continue the JSON object.
    max_new_tokens: a hard length budget (used to keep easy explanations short).
    """
    import torch
    from transformers import set_seed
    tokenizer, llm = _load(model or C.GEN_MODEL)
    temperature = C.TEMPERATURE if temperature is None else temperature
    set_seed(C.SEED if seed is None else seed)                     # reproducible sampling

    chat = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    start = prefill if prefill is not None else ("{" if json_mode else "")
    text += start                                                   # answer starts with "{"
    inputs = tokenizer(text, return_tensors="pt").to(llm.device)
    settings = {"max_new_tokens": max_new_tokens or C.MAX_NEW_TOKENS, "pad_token_id": tokenizer.eos_token_id}
    if temperature > 0:
        settings.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        settings.update(do_sample=False, temperature=None, top_p=None, top_k=None)   # greedy
    with torch.no_grad():
        output = llm.generate(**inputs, **settings)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]          # drop the prompt tokens
    return start + tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def ask_llm_json(prompt: str, **kwargs) -> dict:
    """Ask for JSON and parse it. Raises ValueError if no JSON object can be read.

    Small models sometimes wrap JSON in ```json fences or add a sentence, so we keep only
    the text from the first "{" to the last "}".
    """
    text = ask_llm(prompt, json_mode=True, **kwargs)
    data = parse_json(text)
    if data is None:
        raise ValueError(f"model did not return valid JSON: {text[:120]}")
    if not isinstance(data, dict):
        raise ValueError("model JSON is not an object")
    return data


JSON_KEYS = ("question", "options", "correct_index", "source_chunk_id", "explanation", "difficulty",
             "answer_index", "answerable", "reason")
JSON_REPAIRS = {"plain": 0, "repaired": 0, "failed": 0}     # counted for the evaluation


def parse_json(text):
    """Read the JSON object in the model's reply; returns None if it cannot be read.

    Two small, safe repairs for mistakes the 1.5B model makes (development run, 17 Dec):
    - the reply stops before the final "}"  -> add it;
    - a known key is written with single quotes ('explanation': ...) -> use double quotes.
    The content is not changed; every question is still validated afterwards.
    """
    start = text.find("{")
    if start == -1:
        JSON_REPAIRS["failed"] += 1
        return None
    body = text[start:text.rfind("}") + 1] if text.rfind("}") > start else text[start:]
    try:
        data = json.loads(body)
        JSON_REPAIRS["plain"] += 1
        return data
    except json.JSONDecodeError:
        pass
    fixed = text[start:].strip().rstrip(",")
    for key in JSON_KEYS:
        fixed = re.sub(rf"'{key}'\s*:", f'"{key}":', fixed)
    if fixed.count("{") > fixed.count("}"):
        if fixed.count('"') % 2 == 1:                      # the last string was not closed
            fixed += '"'
        fixed += "}" * (fixed.count("{") - fixed.count("}"))
    fixed = fixed[:fixed.rfind("}") + 1]
    try:
        data = json.loads(fixed)
        JSON_REPAIRS["repaired"] += 1
        return data
    except json.JSONDecodeError:
        JSON_REPAIRS["failed"] += 1
        return None


def timed(fn, *args, **kwargs):
    """Run fn and also return how many seconds it took (for the evaluation tables)."""
    start = time.time()
    result = fn(*args, **kwargs)
    return result, round(time.time() - start, 2)
