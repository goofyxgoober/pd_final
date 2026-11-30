"""Build-time script to fetch and cache FastEmbed model weights.

This script ensures all ONNX model weights and tokenizer configurations
are downloaded and verified during the build step, writing them to a local
directory bundled with the serverless function so no downloads occur at request time.

Usage:
    python scripts/fetch_model.py [--model MODEL] [--cache-dir DIR]
"""
import argparse
import os
import sys
from pathlib import Path

# Ensure project root is importable
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from patchdiff import config


def get_dir_size(path: Path) -> int:
    """Calculate total size of directory in bytes."""
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
        elif p.is_symlink():
            # Follow or measure target if inside directory
            try:
                target = p.resolve()
                if path in target.parents:
                    pass  # already counted in rglob
                else:
                    total += target.stat().st_size
            except Exception:  # noqa: BLE001, S110
                pass
    return total


def format_bytes(b: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if b < 1024.0:
            return f"{b:.2f} {unit}"
        b /= 1024.0
    return f"{b:.2f} TB"


def fetch_model(model_name: str, cache_dir: str) -> None:
    """Initialize FastEmbed model to ensure weights and tokenizers are cached."""
    from fastembed import TextEmbedding

    cache_path = Path(cache_dir).resolve()
    print(f"[*] Pre-fetching FastEmbed model '{model_name}' into '{cache_path}'...")
    cache_path.mkdir(parents=True, exist_ok=True)

    # Initialize TextEmbedding which checks local cache and downloads if missing
    embedder = TextEmbedding(model_name=model_name, cache_dir=str(cache_path))

    # Run a test inference to verify weights are loadable and tokenizer works
    list(embedder.embed(["build-time warmup"]))

    total_bytes = get_dir_size(cache_path)
    print(f"[+] Model '{model_name}' successfully cached in '{cache_path}'.")
    print(f"[+] Total cache directory size: {format_bytes(total_bytes)} ({total_bytes} bytes).")


def main():
    parser = argparse.ArgumentParser(description="Fetch and verify FastEmbed model weights for build bundling.")
    parser.add_argument(
        "--model",
        default=os.getenv("EMBED_MODEL", config.EMBED_MODEL),
        help=f"FastEmbed model identifier (default: {config.EMBED_MODEL})",
    )
    parser.add_argument(
        "--cache-dir",
        default=os.getenv("EMBED_CACHE_DIR", config.EMBED_CACHE_DIR),
        help=f"Target cache directory (default: {config.EMBED_CACHE_DIR})",
    )
    args = parser.parse_args()

    fetch_model(args.model, args.cache_dir)


if __name__ == "__main__":
    main()
