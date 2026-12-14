
from pathlib import Path
import hashlib
import random
import re
import unicodedata


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
TRAIN_FILE = ROOT / "data" / "train.txt"
VAL_FILE = ROOT / "data" / "val.txt"
REPORT_FILE = ROOT / "data" / "corpus_report.txt"

SEED = 42
VAL_RATIO = 0.10


def normalize_text(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "")

    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line)
        lines.append(line.strip())

    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def read_document(path):
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="cp1251", errors="replace")


def main():
    print("=== PadLM Corpus Preparation v0.1 ===")

    if not RAW_DIR.exists():
        print(f"ERROR: Raw directory not found: {RAW_DIR}")
        return

    files = sorted(RAW_DIR.rglob("*.txt"))

    if not files:
        print("ERROR: No .txt files found in data/raw/")
        return

    print(f"Found files: {len(files)}")

    documents = []
    seen_hashes = set()

    duplicates = 0
    empty = 0

    for path in files:
        try:
            text = normalize_text(read_document(path))
        except Exception as error:
            print(f"Cannot read {path.name}: {error}")
            continue

        if not text:
            empty += 1
            continue

        digest = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

        if digest in seen_hashes:
            duplicates += 1
            continue

        seen_hashes.add(digest)

        relative = path.relative_to(RAW_DIR)
        category = relative.parts[0]

        documents.append({
            "path": str(relative),
            "category": category,
            "text": text,
        })

    if len(documents) < 2:
        print("ERROR: Need at least two unique documents.")
        return

    # Разделяем документы внутри каждой категории.
    groups = {}

    for document in documents:
        groups.setdefault(
            document["category"], []
        ).append(document)

    rng = random.Random(SEED)

    train_documents = []
    val_documents = []

    for category in sorted(groups):
        group = groups[category][:]
        rng.shuffle(group)

        if len(group) >= 2:
            val_count = max(
                1,
                round(len(group) * VAL_RATIO)
            )
        else:
            val_count = 0

        val_documents.extend(group[:val_count])
        train_documents.extend(group[val_count:])

    rng.shuffle(train_documents)
    rng.shuffle(val_documents)

    def save_documents(path, docs):
        content = "\n\n".join(
            doc["text"] for doc in docs
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content + "\n", encoding="utf-8")

    save_documents(TRAIN_FILE, train_documents)
    save_documents(VAL_FILE, val_documents)

    train_chars = sum(
        len(doc["text"]) for doc in train_documents
    )
    val_chars = sum(
        len(doc["text"]) for doc in val_documents
    )

    train_words = sum(
        len(doc["text"].split()) for doc in train_documents
    )
    val_words = sum(
        len(doc["text"].split()) for doc in val_documents
    )

    report = [
        "PadLM Corpus Report v0.1",
        "",
        f"Seed: {SEED}",
        f"Validation ratio: {VAL_RATIO}",
        f"Input files: {len(files)}",
        f"Unique documents: {len(documents)}",
        f"Duplicates removed: {duplicates}",
        f"Empty documents: {empty}",
        "",
        f"Training documents: {len(train_documents)}",
        f"Training characters: {train_chars}",
        f"Training words: {train_words}",
        "",
        f"Validation documents: {len(val_documents)}",
        f"Validation characters: {val_chars}",
        f"Validation words: {val_words}",
        "",
        "Categories:",
    ]

    for category in sorted(groups):
        train_count = sum(
            d["category"] == category
            for d in train_documents
        )
        val_count = sum(
            d["category"] == category
            for d in val_documents
        )

        report.append(
            f"{category}: train={train_count}, val={val_count}"
        )

    report.extend([
        "",
        "Training documents:",
        *[d["path"] for d in train_documents],
        "",
        "Validation documents:",
        *[d["path"] for d in val_documents],
    ])

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print()
    print("=== Preparation complete ===")
    print(f"Unique documents: {len(documents)}")
    print(f"Duplicates removed: {duplicates}")
    print(f"Training: {len(train_documents)} docs, {train_chars} chars")
    print(f"Validation: {len(val_documents)} docs, {val_chars} chars")
    print(f"Report: {REPORT_FILE}")
    print()
    print("Generated:")
    print("  data/train.txt")
    print("  data/val.txt")
    print("  data/corpus_report.txt")


if __name__ == "__main__":
    main()
