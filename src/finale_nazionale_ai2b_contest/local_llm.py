import os
from pathlib import Path
from threading import Lock
from time import perf_counter

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
DEFAULT_MODEL_PATH = Path("data/models/qwen2.5-1.5b-instruct")
CONNECTIVES = ("", "In sintesi, ", "In questo scenario, ", "Per il confronto, ", "Inoltre, ")
GENERATION_LOCK = Lock()
LOADED_MODELS = {}


def required_facts(facts: list[dict]) -> set[str]:
    return {fact["fact_id"] for fact in facts if fact.get("essential")} or {facts[0]["fact_id"]}


def load_local_model(path: Path, device_name: str):
    cached = LOADED_MODELS.get(device_name)
    if cached is not None and cached[0] == path:
        return cached[1], cached[2]
    weights = path / "model.safetensors"
    if not (path / "config.json").is_file() or not weights.is_file():
        raise FileNotFoundError("Pesi locali mancanti. Esegui il comando prepare-model.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    LOADED_MODELS.pop(device_name, None)
    if device_name == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    elif device_name == "cuda" and torch.cuda.mem_get_info()[0] < weights.stat().st_size:
        raise torch.OutOfMemoryError("Memoria GPU libera insufficiente per i pesi di Qwen.")
    dtype = torch.bfloat16 if device_name == "cpu" or (
        device_name == "cuda" and torch.cuda.is_bf16_supported()
    ) else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=dtype, local_files_only=True, trust_remote_code=False, use_safetensors=True,
    ).to(device_name)
    model.eval()
    LOADED_MODELS[device_name] = (path, tokenizer, model)
    if device_name != "cpu":
        LOADED_MODELS.pop("cpu", None)
    return tokenizer, model


def select_device(torch, requested: str) -> str:
    if requested not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError("DOMINO_LLM_DEVICE ammette auto, cuda, mps o cpu.")
    if requested == "cpu":
        return "cpu"
    if requested in {"cuda", "auto"} and torch.cuda.is_available():
        return "cuda"
    if requested in {"mps", "auto"} and torch.backends.mps.is_available():
        return "mps"
    if requested != "auto":
        raise RuntimeError(f"Il dispositivo Qwen richiesto ({requested}) non è disponibile in PyTorch.")
    return "cpu"


def generate_text(question: str, facts: list[dict]) -> dict:
    import torch

    model_path = Path(os.environ.get("DOMINO_MODEL_PATH", DEFAULT_MODEL_PATH)).resolve()
    revision = MODEL_REVISION if model_path == DEFAULT_MODEL_PATH.resolve() else "local"
    requested = os.environ.get("DOMINO_LLM_DEVICE", "auto").strip().lower()
    device = select_device(torch, requested)
    parameters = "\n".join(f"{fact['fact_id']}: {fact['text'].splitlines()[0]}" for fact in facts)
    messages = [
        {"role": "system", "content": (
            "Spieghi i risultati verificabili di DOMINO AI in italiano. Componi una breve spiegazione "
            "rispondendo con una riga per fatto. Indica il fatto come {{F01}}, {{F02}} e così via, "
            "eventualmente preceduto da un connettivo, per esempio «In sintesi, {{F01}}». "
            "Scegli fatti distinti e ordinali in modo naturale per rispondere alla domanda. "
            "I riferimenti saranno sostituiti dai fatti verificati."
        )},
        {"role": "user", "content": f"Domanda: {question[:500]}\nFatti verificati:\n{parameters}"},
    ]

    with GENERATION_LOCK:
        try:
            return _generate(torch, model_path, revision, device, messages, facts)
        except torch.OutOfMemoryError:
            if requested != "auto" or device != "cuda":
                raise
        LOADED_MODELS.pop("cuda", None)
        torch.cuda.empty_cache()
        response = _generate(torch, model_path, revision, "cpu", messages, facts)
        response["device_fallback"] = "cuda_out_of_memory"
        return response


def _generate(torch, model_path, revision, device, messages, facts) -> dict:
    start = perf_counter()
    tokenizer, model = load_local_model(model_path, device)
    load_ms = 1000 * (perf_counter() - start)
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    ).to(model.device)
    prompt_length = encoded["input_ids"].shape[-1]
    eos = tokenizer.eos_token_id
    allowed = line_constraints(tokenizer, [fact["fact_id"] for fact in facts], prompt_length, eos, required_facts(facts))
    start = perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **encoded, max_new_tokens=192, do_sample=False, pad_token_id=tokenizer.pad_token_id or eos,
            eos_token_id=eos, prefix_allowed_tokens_fn=allowed,
        )[0][prompt_length:]
    generation_ms = 1000 * (perf_counter() - start)
    return {
        "text": tokenizer.decode(generated, skip_special_tokens=True),
        "model": DEFAULT_MODEL, "model_revision": revision,
        "device": str(model.device), "dtype": str(model.dtype),
        "input_tokens": prompt_length, "output_tokens": int(generated.numel()),
        "load_ms": round(load_ms, 2), "generation_ms": round(generation_ms, 2),
    }


def line_constraints(tokenizer, fact_ids: list[str], prompt_length: int, eos: int, required: set[str]):
    """Constrain prose to connectives plus retrieved facts, with each fact used at most once."""
    lines = [
        (fact_id, tokenizer.encode(f"{prefix}{{{{{fact_id}}}}}\n", add_special_tokens=False))
        for fact_id in fact_ids for prefix in CONNECTIVES
    ]
    minimum = min(3, len(fact_ids))
    maximum = min(5, len(fact_ids))

    def allowed(batch_id, token_ids):
        remainder = token_ids[prompt_length:].tolist()
        used = set()
        while remainder:
            completed = next(
                ((fact_id, tokens) for fact_id, tokens in lines if remainder[:len(tokens)] == tokens), None,
            )
            if completed is None:
                break
            fact_id, tokens = completed
            used.add(fact_id)
            remainder = remainder[len(tokens):]

        if len(used) >= maximum:
            return [eos]
        outstanding = required - used
        eligible = outstanding if len(outstanding) == maximum - len(used) else set(fact_ids) - used
        next_ids = {
            tokens[len(remainder)]
            for fact_id, tokens in lines
            if fact_id in eligible and len(remainder) < len(tokens) and tokens[:len(remainder)] == remainder
        }
        if not remainder and len(used) >= minimum and not outstanding:
            next_ids.add(eos)
        return sorted(next_ids) or [eos]

    return allowed
