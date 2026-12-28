from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "Qwen/Qwen2.5-3B-Instruct-GGUF"
FILENAME = "qwen2.5-3b-instruct-q4_k_m.gguf"
OUT_DIR = Path("models")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        local_dir=OUT_DIR,
    )
    print(f"Model ready at: {path}")


if __name__ == "__main__":
    main()