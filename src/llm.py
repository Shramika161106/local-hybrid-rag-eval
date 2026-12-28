from pathlib import Path
import re
from typing import Any

MODELS_DIR = Path("models")
DEFAULT_MODEL_PATH = MODELS_DIR / "qwen2.5-3b-instruct-q4_k_m.gguf"


def _resolve_gguf_path(model_path: Path) -> Path | None:
    if model_path.exists():
        return model_path
    if MODELS_DIR.exists():
        ggufs = sorted(MODELS_DIR.glob("*.gguf"))
        if ggufs:
            return ggufs[0]
    return None


def _extract_context_fallback(prompt: str, max_sentences: int = 5) -> str:
    # Extract lines after "Context:" and before "Question:" if present
    ctx_match = re.search(r"Context:\s*(.*?)(?:\n\s*Question:|\Z)", prompt, flags=re.S)
    q_match = re.search(r"Question:\s*(.*?)(?:\n\s*Answer:|\Z)", prompt, flags=re.S)

    context = ctx_match.group(1).strip() if ctx_match else prompt.strip()
    question = q_match.group(1).strip() if q_match else ""

    if not context:
        return "[Fallback LLM] No context provided and llama-cpp-python/GGUF is unavailable."

    q_terms = {w.lower() for w in re.findall(r"\w{3,}", question)}
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", context) if len(s.strip()) > 25]

    scored = sorted(
        sentences,
        key=lambda s: sum(1 for t in q_terms if t in s.lower()),
        reverse=True,
    )
    picked = scored[:max_sentences] if q_terms else sentences[:max_sentences]

    header = (
        "[Extractive Fallback — llama-cpp-python or GGUF model not active; "
        "grounded directly in retrieved chunks]"
    )
    bullets = "\n".join(f"- {line}" for line in picked)
    return f"{header}\n{bullets}"


class LocalLLM:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, n_ctx: int = 4096) -> None:
        self.model_path = model_path
        self.llm: Any = None
        self.backend = "fallback"
        self.status_reason = "Not initialized"

        resolved = _resolve_gguf_path(model_path)
        if resolved is None:
            self.status_reason = f"GGUF not found at {model_path} or in {MODELS_DIR}/"
            return

        try:
            from llama_cpp import Llama  # type: ignore

            self.llm = Llama(
                model_path=str(resolved),
                n_ctx=n_ctx,
                n_threads=4,
                verbose=False,
            )
            self.model_path = resolved
            self.backend = "llama_cpp"
            self.status_reason = "Loaded GGUF via llama-cpp-python"
        except Exception as exc:
            self.llm = None
            self.backend = "fallback"
            self.status_reason = f"llama_cpp unavailable ({type(exc).__name__}: {exc})"

    def generate(self, prompt: str, max_tokens: int = 400, temperature: float = 0.2) -> str:
        if self.llm is not None:
            out = self.llm(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=["</s>", "<|im_end|>"],
            )
            return out["choices"][0]["text"].strip()

        return _extract_context_fallback(prompt)