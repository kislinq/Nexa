"""Build a small RU/EN candidate dialogue pack. No third-party dependencies.

Data is kept separate from Base pretraining; review before use.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import time
import unicodedata
from urllib.parse import urlencode
from urllib.request import urlopen, Request

API = "https://datasets-server.huggingface.co/"
SOURCES = {
    "ru": ("attn-signs/ru-instructions", None),
    "en": ("HuggingFaceTB/smoltalk", "smol-magpie-ultra"),
}
ROOT = Path(__file__).resolve().parent


def request(endpoint, **params):
    url = API + endpoint + "?" + urlencode(params)
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "Nexa-data-sampler/1.0"}), timeout=45) as response:
                return json.load(response)
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def clean(text):
    if not isinstance(text, str):
        return ""
    return unicodedata.normalize("NFC", text.replace("\x00", "")).strip()


def language_ok(text, lang):
    # Script heuristic, not a full language detector.
    letters = sum(c.isalpha() for c in text)
    target = len(re.findall(r"[А-Яа-яЁё]" if lang == "ru" else r"[A-Za-z]", text))
    return letters >= 8 and target / letters >= 0.75


def normalize(row, lang, max_chars):
    messages = row.get("messages")
    if messages is None:
        messages = [{"role": "user", "content": row.get("prompt")},
                    {"role": "assistant", "content": row.get("answer")}]
    if not isinstance(messages, list):
        return None
    out = []
    for m in messages:
        if not isinstance(m, dict):
            return None
        role = m.get("role")
        if role == "bot":
            role = "assistant"
        content = clean(m.get("content"))
        if role == "system" and not out:
            continue
        if role != ("user" if len(out) % 2 == 0 else "assistant"):
            return None
        if not content or not language_ok(content, lang):
            return None
        out.append({"role": role, "content": content})
    if not out or len(out) % 2 or sum(len(m["content"]) for m in out) > max_chars:
        return None
    return out


def key(messages):
    prompt = " ".join(messages[0]["content"].casefold().split())
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def remote_rows(lang, max_pages, rng):
    dataset, config = SOURCES[lang]
    if config is None:
        splits = request("splits", dataset=dataset)["splits"]
        config = next(s["config"] for s in splits if s["split"] == "train")
    params = dict(dataset=dataset, config=config, split="train")
    first = request("rows", **params, offset=0, length=20)
    total = first["num_rows_total"]
    pages = list(range(0, total, 20))
    rng.shuffle(pages)
    for offset in pages[:max_pages]:
        data = first if offset == 0 else request("rows", **params, offset=offset, length=20)
        for item in data["rows"]:
            if not item.get("truncated_cells"):
                yield item["row"]


def local_rows(path):
    if path and path.is_file():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    if isinstance(row, dict):
                        yield row
                except ValueError:
                    continue


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT/"data"/"dialogue_pack")
    p.add_argument("--local-ru", type=Path, default=ROOT/"data"/"raw"/"dialogue"/"oasst2_ru_main_branch.jsonl")
    p.add_argument("--ru", type=int, default=1000)
    p.add_argument("--en", type=int, default=1000)
    p.add_argument("--max-chars", type=int, default=2000)
    p.add_argument("--max-pages", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    if min(a.ru, a.en, a.max_chars, a.max_pages) < 1:
        p.error("Limits must be positive")
    a.out.mkdir(parents=True, exist_ok=True)
    records, seen, errors = [], set(), []
    for lang, limit in (("ru", a.ru), ("en", a.en)):
        count = 0

        def add(rows, source):
            nonlocal count
            for row in rows:
                messages = normalize(row, lang, a.max_chars)
                if messages is None or key(messages) in seen:
                    continue
                seen.add(key(messages))
                records.append(dict(language=lang, source=source, messages=messages))
                count += 1
                if count >= limit:
                    break

        rng = random.Random(a.seed + (0 if lang == "ru" else 1))
        if lang == "ru":
            rows = list(local_rows(a.local_ru))
            rng.shuffle(rows)
            add(rows, "local-oasst2")
        if count < limit and not a.offline:
            try:
                add(remote_rows(lang, a.max_pages, rng), SOURCES[lang][0])
            except (OSError, ValueError, KeyError, StopIteration) as exc:
                errors.append(f"{lang}: {exc}")
        print(f"{lang}: {count}/{limit}", flush=True)

    random.Random(a.seed).shuffle(records)
    counts = {"train": 0, "val": 0}
    chars = {"ru": 0, "en": 0}
    for split in counts:
        path = a.out / (split + ".jsonl")
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for row in records:
                is_val = int(key(row["messages"])[:8], 16) % 10 == 0
                if is_val != (split == "val"):
                    continue
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[split] += 1
                chars[row["language"]] += sum(len(m["content"]) for m in row["messages"])
        tmp.replace(path)
    report = dict(counts=counts, characters=chars, errors=errors,
                  sources=SOURCES, requested={"ru":a.ru,"en":a.en},
                  actual={lang:sum(r["language"]==lang for r in records) for lang in SOURCES},
                  note="Candidate pack only; language heuristic and exact prompt deduplication are not quality or safety review.")
    (a.out/"report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
