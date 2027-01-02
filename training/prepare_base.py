"""Prepare the local Nexa Base corpus from the existing merged ZIP."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("data/train.txt", "data/val.txt")
OPTIONAL = ("data/corpus_manifest.jsonl", "data/corpus_report.json",
            "data/raw/wikipedia/SOURCES.txt", "data/sources.md")


def matches(path, info):
    if not path.is_file() or path.stat().st_size != info.file_size:
        return False
    crc = 0
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            crc = zlib.crc32(chunk, crc)
    return crc == info.CRC


def import_corpus(archive, root, replace=False):
    with zipfile.ZipFile(archive) as source:
        names = set(source.namelist())
        if not set(REQUIRED) <= names:
            raise ValueError("ZIP must contain data/train.txt and data/val.txt")
        entries = []
        for name in REQUIRED + OPTIONAL:
            if name not in names:
                continue
            info = source.getinfo(name)
            if info.is_dir() or (name in REQUIRED and not info.file_size):
                raise ValueError("Invalid archive entry: " + name)
            dest = root / name
            same = matches(dest, info)
            if dest.exists() and not same and not replace:
                raise FileExistsError(str(dest) + " differs; use --replace to replace it")
            entries.append((info, dest, same))
        for info, dest, same in entries:
            if same:
                print("Already present:", dest.relative_to(root))
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".importing")
            try:
                with source.open(info) as inp, tmp.open("wb") as out:
                    shutil.copyfileobj(inp, out, length=1024 * 1024)
                if not matches(tmp, info):
                    raise ValueError("Corrupt entry: " + info.filename)
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
            print("Imported:", dest.relative_to(root), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path,
                   default=Path("/sdcard/Download/nexa_data_merged.zip"))
    p.add_argument("--replace", action="store_true", help="Replace conflicting corpus files explicitly")
    p.add_argument("--import-only", action="store_true")
    p.add_argument("--sample-chars", type=int, default=2_000_000)
    a = p.parse_args()
    from tokenizer.byte_bpe import ByteBPE
    tokenizer = ROOT / "checkpoints/base50/tokenizer.json"
    try:
        if a.archive.is_file():
            if a.replace and any(tokenizer.parent.glob("*.pt")):
                raise ValueError("Existing Base50 checkpoints: archive replacement would invalidate resume. Back them up first.")
            import_corpus(a.archive, ROOT, a.replace)
        elif not all((ROOT / x).is_file() for x in REQUIRED):
            raise FileNotFoundError("Corpus archive not found: " + str(a.archive))
        else:
            print("Using existing data/train.txt and data/val.txt")
        if a.import_only:
            return 0
        if not tokenizer.exists():
            if any(tokenizer.parent.glob("*.pt")):
                raise ValueError("Checkpoint exists without its original tokenizer")
            subprocess.run([sys.executable, "-m", "training.train_tokenizer",
                            "--input", "data/train.txt", "--output", str(tokenizer),
                            "--vocab-size", "8192", "--sample-chars", str(a.sample_chars)],
                           cwd=ROOT, check=True)
        tok = ByteBPE.load(tokenizer)
        if tok.vocab_size != 8192:
            raise ValueError(f"Tokenizer has {tok.vocab_size} entries; Base50 needs 8192. Use a larger sample and remove the incomplete tokenizer only if no checkpoints depend on it.")
        print("Base corpus and tokenizer ready. No training started.")
        return 0
    except (OSError, ValueError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        print("Preparation failed:", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
