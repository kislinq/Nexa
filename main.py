
import torch
from pathlib import Path

from core.model import PadLM
from tokenizer.tokenizer import BPETokenizer


ROOT = Path(__file__).resolve().parent

CHECKPOINT_PATH = ROOT / "checkpoints" / "padlm_bpe_5m.pt"
TOKENIZER_PATH = ROOT / "checkpoints" / "tokenizer_bpe.json"

DEVICE = "cpu"
THREADS = 8

DEFAULT_NEW_TOKENS = 100
TEMPERATURE = 0.8
TOP_K = 40


def load_model():
    print("Loading Nexa Core...")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(TOKENIZER_PATH)

    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE
        )

    tokenizer = BPETokenizer()
    tokenizer.load(TOKENIZER_PATH)

    if checkpoint.get("tokenizer_type") != "BPE":
        raise ValueError("Checkpoint is not a BPE model")

    if tokenizer.vocab_size != checkpoint["vocab_size"]:
        raise ValueError("Tokenizer and model vocabulary mismatch")

    model = PadLM(
        vocab_size=checkpoint["vocab_size"],
        block_size=checkpoint["block_size"],
        **checkpoint["model_config"]
    )

    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print("Model loaded!")
    print(f"Parameters: {parameters:,}")
    print(f"Vocabulary: {tokenizer.vocab_size}")
    print(f"Context: {checkpoint['block_size']}")
    print(f"Training step: {checkpoint['step']}")
    print(f"Validation loss: {checkpoint['val_loss']:.4f}")

    return model, tokenizer, checkpoint["block_size"]


@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompt,
    block_size,
    max_new_tokens,
    temperature,
    top_k
):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")

    encoded = tokenizer.encode(prompt)

    if not encoded:
        raise ValueError("Prompt is empty")

    tokens = torch.tensor(
        [encoded],
        dtype=torch.long,
        device=DEVICE
    )

    prompt_length = tokens.size(1)

    for _ in range(max_new_tokens):
        context = tokens[:, -block_size:]

        logits, _ = model(context)

        logits = logits[:, -1, :]
        logits = logits / temperature

        if top_k is not None:
            k = min(top_k, logits.size(-1))
            values, _ = torch.topk(logits, k)

            threshold = values[:, [-1]]
            logits[logits < threshold] = float("-inf")

        probabilities = torch.softmax(logits, dim=-1)

        next_token = torch.multinomial(
            probabilities,
            num_samples=1
        )

        tokens = torch.cat(
            [tokens, next_token],
            dim=1
        )

    generated = tokens[0, prompt_length:].tolist()

    return tokenizer.decode(generated)


def main():
    torch.set_num_threads(THREADS)

    print("=" * 40)
    print("             Nexa v0.71")
    print("              Core")
    print("=" * 40)

    try:
        model, tokenizer, block_size = load_model()
    except Exception as error:
        print(f"Loading error: {error}")
        return

    temperature = TEMPERATURE
    top_k = TOP_K
    token_count = DEFAULT_NEW_TOKENS

    print("\nNexa is ready.")
    print("Commands: /exit, /settings")

    while True:
        try:
            prompt = input("\nYou: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not prompt:
            continue

        if prompt == "/exit":
            print("Exiting.")
            break

        if prompt == "/settings":
            print("\nCurrent settings:")
            print(f"Temperature: {temperature}")
            print(f"Top-k: {top_k}")
            print(f"New tokens: {token_count}")

            try:
                value = input("Temperature: ").strip()
                if value:
                    temperature = float(value)

                value = input("Top-k: ").strip()
                if value:
                    top_k = int(value)

                value = input("New tokens: ").strip()
                if value:
                    token_count = int(value)

                if temperature <= 0:
                    raise ValueError(
                        "Temperature must be positive"
                    )

                if top_k < 1 or token_count < 1:
                    raise ValueError(
                        "Values must be positive"
                    )

            except ValueError as error:
                print(f"Invalid settings: {error}")

            continue

        print("\nNexa: ", end="", flush=True)

        try:
            result = generate(
                model,
                tokenizer,
                prompt,
                block_size,
                token_count,
                temperature,
                top_k
            )

            print(result)

        except Exception as error:
            print(f"\nGeneration error: {error}")


if __name__ == "__main__":
    main()
