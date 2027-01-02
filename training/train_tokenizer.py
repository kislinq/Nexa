"""Train Nexa's shared tokenizer on a bounded corpus sample."""
import argparse
from pathlib import Path
import random
from tokenizer.byte_bpe import ByteBPE

def sample_corpus(path, budget, windows=64):
    """Bounded, evenly distributed UTF-8 sample of the training file."""
    size = path.stat().st_size
    if size <= budget:
        return path.read_text(encoding="utf-8")
    n = min(windows, budget)
    q, remainder = divmod(budget, n)
    parts = []
    with path.open("rb") as source:
        for i in range(n):
            cap = q + (i < remainder)
            start = i * size // n
            end = (i+1) * size // n
            source.seek(start)
            raw = source.read(min(end-start, cap*4))
            # Ignore a partial UTF-8 character at a sampling boundary.
            parts.append(raw.decode("utf-8", errors="ignore")[:cap])
    return "\n".join(parts)

def sample_corpus(path, limit, seed=42):
    """Select bounded UTF-8 windows spread across the entire corpus."""
    size = path.stat().st_size
    if size <= limit:
        return path.read_text(encoding="utf-8")[:limit]
    rng = random.Random(seed)
    windows = min(128, max(1, limit // 4096))
    width = max(1, limit * 2 // windows)
    parts = []
    with path.open("rb") as source:
        for i in range(windows):
            lo = size * i // windows
            hi = size * (i + 1) // windows
            source.seek(rng.randint(lo, max(lo, hi - width)))
            raw = source.read(min(width, hi - source.tell()))
            parts.append(raw.decode("utf-8", errors="ignore")[:max(1, limit // windows)])
    return "\n".join(parts)[:limit]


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
    text = sample_corpus(args.input, args.sample_chars)
    print(f"Training on {len(text):,} characters...", flush=True)
    tok = ByteBPE.fit(text, args.vocab_size, args.min_frequency)
    tok.save(args.output)
    n = sum(1 for _ in tok.encode_iter(text))
    print(f"Vocabulary: {tok.vocab_size:,}")
    print(f"Sample tokens: {n:,}; characters/token: {len(text)/max(n,1):.2f}")
    print(f"Saved: {args.output}")

if __name__ == "__main__":
    main()
