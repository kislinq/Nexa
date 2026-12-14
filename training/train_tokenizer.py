"""Train Nexa's shared tokenizer on a bounded corpus sample."""
import argparse
from pathlib import Path
from tokenizer.byte_bpe import ByteBPE

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/train.txt"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/nexa1/tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--sample-chars", type=int, default=1000000)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()
    if args.sample_chars <= 0:
        parser.error("--sample-chars must be positive")
    with args.input.open(encoding="utf-8") as source:
        text = source.read(args.sample_chars)
    print(f"Training on {len(text):,} characters...", flush=True)
    tok = ByteBPE.fit(text, args.vocab_size, args.min_frequency)
    tok.save(args.output)
    n = sum(1 for _ in tok.encode_iter(text))
    print(f"Vocabulary: {tok.vocab_size:,}")
    print(f"Sample tokens: {n:,}; characters/token: {len(text)/max(n,1):.2f}")
    print(f"Saved: {args.output}")

if __name__ == "__main__":
    main()
