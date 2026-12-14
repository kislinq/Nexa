
from pathlib import Path
import hashlib
import json
import random
import re


ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "data/raw/dialogue/oasst2_ru_main_branch.jsonl"
OUTPUT_DIR = ROOT / "data/dialogue"

TRAIN_FILE = OUTPUT_DIR / "train.txt"
VAL_FILE = OUTPUT_DIR / "val.txt"
REPORT_FILE = OUTPUT_DIR / "report.txt"

SEED = 42
VAL_RATIO = 0.10

MIN_MESSAGES = 2
MAX_MESSAGES = 30
MIN_CHARS = 2

SPECIAL_TOKENS = {
    "user": "<|user|>",
    "assistant": "<|assistant|>",
    "end": "<|end|>",
    "turn_end": "<|turn_end|>",
}


def clean_text(text):
    if not isinstance(text, str):
        return ""

    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def convert_dialogue(messages):
    if not isinstance(messages, list):
        return None

    converted = []

    for message in messages:
        if not isinstance(message, dict):
            continue

        role = message.get("role")
        content = clean_text(message.get("content"))

        if role == "bot":
            role = "assistant"

        if role not in ("user", "assistant"):
            continue

        if len(content) < MIN_CHARS:
            continue

        converted.append((role, content))

    # Диалог должен начинаться с пользователя.
    while converted and converted[0][0] != "user":
        converted.pop(0)

    # Удаляем сообщения после последнего ответа ассистента.
    while converted and converted[-1][0] != "assistant":
        converted.pop()

    if len(converted) < MIN_MESSAGES:
        return None

    # Убираем повторяющиеся подряд роли.
    for first, second in zip(converted, converted[1:]):
        if first[0] == second[0]:
            return None

    if len(converted) > MAX_MESSAGES:
        converted = converted[:MAX_MESSAGES]

        if converted[-1][0] != "assistant":
            converted.pop()

    if len(converted) < MIN_MESSAGES:
        return None

    return converted


def format_dialogue(messages):
    parts = []

    for role, content in messages:
        if role == "user":
            parts.append(
                SPECIAL_TOKENS["user"] + "\n" +
                content + "\n" +
                SPECIAL_TOKENS["end"]
            )
        else:
            parts.append(
                SPECIAL_TOKENS["assistant"] + "\n" +
                content + "\n" +
                SPECIAL_TOKENS["turn_end"]
            )

    return "\n".join(parts)


def main():
    print("=== Nexa Dialogue Preparation v0.72 ===")

    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Dialogue dataset not found: {SOURCE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train = []
    validation = []

    seen = set()

    total = 0
    duplicates = 0
    invalid = 0
    assistant_messages = 0
    user_messages = 0

    with SOURCE.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            total += 1

            try:
                record = json.loads(line)
                messages = convert_dialogue(
                    record.get("messages")
                )

                if messages is None:
                    invalid += 1
                    continue

                formatted = format_dialogue(messages)

                digest = hashlib.sha256(
                    formatted.encode("utf-8")
                ).hexdigest()

                if digest in seen:
                    duplicates += 1
                    continue

                seen.add(digest)

                train.append(formatted)

                for role, _ in messages:
                    if role == "assistant":
                        assistant_messages += 1
                    else:
                        user_messages += 1

            except (json.JSONDecodeError, TypeError, AttributeError):
                invalid += 1

    rng = random.Random(SEED)
    rng.shuffle(train)

    val_count = max(
        1,
        round(len(train) * VAL_RATIO)
    ) if len(train) >= 2 else 0

    validation = train[:val_count]
    train = train[val_count:]

    def save(path, dialogues):
        path.write_text(
            "\n\n".join(dialogues) + "\n",
            encoding="utf-8"
        )

    save(TRAIN_FILE, train)
    save(VAL_FILE, validation)

    report = [
        "Nexa Dialogue Corpus v0.72",
        "",
        f"Source records: {total}",
        f"Valid dialogues: {len(train) + len(validation)}",
        f"Invalid dialogues: {invalid}",
        f"Duplicates removed: {duplicates}",
        "",
        f"Training dialogues: {len(train)}",
        f"Validation dialogues: {len(validation)}",
        "",
        f"User messages: {user_messages}",
        f"Assistant messages: {assistant_messages}",
        "",
        "Special tokens:",
        *SPECIAL_TOKENS.values(),
    ]

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n=== Preparation complete ===")
    print(f"Source records: {total}")
    print(f"Valid dialogues: {len(train) + len(validation)}")
    print(f"Invalid: {invalid}")
    print(f"Duplicates: {duplicates}")
    print(f"Training: {len(train)}")
    print(f"Validation: {len(validation)}")
    print(f"Report: {REPORT_FILE}")
    print("\nGenerated:")
    print(f"  {TRAIN_FILE.relative_to(ROOT)}")
    print(f"  {VAL_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
