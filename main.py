"""Interactive Nivalis 1.0 Base text-completion interface."""
import argparse
import hashlib
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def find_checkpoint():
    for directory in ("base50", "nexa1"):
        for filename in ("best.pt", "latest.pt"):
            path = ROOT / "checkpoints" / directory / filename
            if path.is_file():
                return path
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--status", action="store_true", help="Show checkpoint status without loading weights")
    args = parser.parse_args()
    if args.threads < 1 or args.tokens < 1 or args.top_k < 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Invalid generation settings")

    print("=" * 40)
    print("N I V A L I S".center(40))
    print("1.0 Base".center(40))
    print("=" * 40)
    checkpoint = args.checkpoint or find_checkpoint()
    if checkpoint is None:
        print("Status: architecture ready; no trained Nivalis 1.0 checkpoint found.")
        print("Expected checkpoints/base50/best.pt or checkpoints/nexa1/best.pt")
        print("Prepare the corpus and train the tokenizer and model first.")
        print("No legacy weights or random model will be loaded.")
        return 0 if args.status else 1
    tokenizer = args.tokenizer or checkpoint.parent / "tokenizer.json"
    print(f"Checkpoint: {checkpoint}")
    print(f"Tokenizer: {tokenizer}")
    if not checkpoint.is_file() or not tokenizer.is_file():
        print("Status: missing checkpoint or tokenizer.")
        return 1
    if args.status:
        print("Status: files present (not yet validated).")
        return 0

    import torch
    from core.nexa import Nexa, NexaConfig
    from tokenizer.byte_bpe import ByteBPE
    from inference.generate import generate

    torch.set_num_threads(args.threads)
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("format") != "nexa-base-v1":
            raise ValueError("Not a Nivalis 1.0 Base checkpoint")
        metadata = state["metadata"]
        if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != metadata["tokenizer_hash"]:
            raise ValueError("Tokenizer does not match checkpoint")
        tok = ByteBPE.load(tokenizer)
        config = NexaConfig(**metadata["config"])
        if tok.vocab_size != config.vocab_size:
            raise ValueError("Vocabulary size mismatch")
        model = Nexa(config)
        model.load_state_dict(state["model"], strict=True)
        step = state["step"]
        val_loss = state.get("val_loss")
        del state
        model.to(args.device).eval()
    except Exception as exc:
        print(f"Loading error: {exc}", file=sys.stderr)
        return 1

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Context: {config.context} | Vocabulary: {tok.vocab_size} | Step: {step}")
    if val_loss is not None:
        print(f"Validation loss: {val_loss:.4f}")
    print("Base mode: text continuation, not a trained chat assistant.")
    print("Commands: /exit, /settings")
    while True:
        try:
            prompt = input("\nYou: ")
            if prompt.strip() == "/exit":
                break
            if prompt.strip() == "/settings":
                print(f"Temperature: {args.temperature} | Top-k: {args.top_k} | New tokens: {args.tokens}")
                continue
            if not prompt.strip():
                continue
            print("Niva: ", end="", flush=True)
            print(generate(model, tok, prompt, args.tokens, args.temperature, args.top_k, args.device))
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break
        except (ValueError, RuntimeError) as exc:
            print(f"Generation error: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
