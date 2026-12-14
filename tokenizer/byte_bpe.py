"""Dependency-free UTF-8 byte BPE with stable shared control IDs."""
import heapq
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

SPECIAL = {"pad": 256, "bos": 257, "eos": 258, "system": 259,
           "user": 260, "assistant": 261, "turn_end": 262}
FIRST_MERGE = 263
PIECES = re.compile(r" ?[^\W\d_]+| ?\d+| ?[^\w\s]+|\s+|_+", re.UNICODE)


def merge(seq, pair, token):
    out = []
    i = 0
    while i < len(seq):
        if i+1 < len(seq) and (seq[i], seq[i+1]) == pair:
            out.append(token)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


class ByteBPE:
    def __init__(self, merges=()):
        self.merges = [tuple(p) for p in merges]
        self._build()

    def _build(self):
        self.bytes = {i: bytes([i]) for i in range(256)}
        self.ranks = {}
        for token, pair in enumerate(self.merges, FIRST_MERGE):
            if len(pair) != 2 or any(i not in self.bytes for i in pair) or pair in self.ranks:
                raise ValueError("Invalid merge table")
            self.bytes[token] = self.bytes[pair[0]] + self.bytes[pair[1]]
            self.ranks[pair] = token
        self._encode_cached = lru_cache(maxsize=16384)(self._encode_piece)

    @property
    def vocab_size(self):
        return FIRST_MERGE + len(self.merges)

    @classmethod
    def fit(cls, text, vocab_size=4096, min_frequency=2):
        if vocab_size < FIRST_MERGE or min_frequency < 1:
            raise ValueError("Invalid BPE training configuration")
        counts = Counter(m.group().encode("utf-8") for m in PIECES.finditer(text))
        if not counts:
            raise ValueError("Empty training corpus")
        seqs = [tuple(p) for p in counts]
        freqs = list(counts.values())
        totals = Counter()
        postings = defaultdict(set)
        for i, seq in enumerate(seqs):
            for pair, n in Counter(zip(seq, seq[1:])).items():
                totals[pair] += n * freqs[i]
                postings[pair].add(i)
        heap = [(-n, pair) for pair, n in totals.items()]
        heapq.heapify(heap)
        merges = []
        while heap and FIRST_MERGE+len(merges) < vocab_size:
            neg, pair = heapq.heappop(heap)
            if totals[pair] != -neg:
                continue
            if -neg < min_frequency:
                break
            token = FIRST_MERGE+len(merges)
            merges.append(pair)
            changed = set()
            for i in tuple(postings[pair]):
                old = seqs[i]
                for p, n in Counter(zip(old, old[1:])).items():
                    totals[p] -= n*freqs[i]
                    postings[p].discard(i)
                    changed.add(p)
                new = seqs[i] = merge(old, pair, token)
                for p, n in Counter(zip(new, new[1:])).items():
                    totals[p] += n*freqs[i]
                    postings[p].add(i)
                    changed.add(p)
            for p in changed:
                if totals[p] >= min_frequency:
                    heapq.heappush(heap, (-totals[p], p))
            # Bound stale heap entries on mobile.
            if len(heap) > 4*len(totals)+1024:
                heap = [(-n,p) for p,n in totals.items() if n >= min_frequency]
                heapq.heapify(heap)
        return cls(merges)

    def _encode_piece(self, raw):
        seq = tuple(raw)
        while len(seq) > 1:
            token = min((self.ranks.get(p, float("inf")) for p in zip(seq,seq[1:])), default=float("inf"))
            if token == float("inf"):
                break
            seq = merge(seq, self.merges[token-FIRST_MERGE], token)
        return seq

    def encode_iter(self, text):
        for m in PIECES.finditer(text):
            yield from self._encode_cached(m.group().encode("utf-8"))

    def encode(self, text):
        return list(self.encode_iter(text))

    def decode(self, ids, skip_special=True):
        result = bytearray()
        reverse = {v:k for k,v in SPECIAL.items()}
        for token in ids:
            token = int(token)
            if token in self.bytes:
                result.extend(self.bytes[token])
            elif token in reverse:
                if not skip_special:
                    result.extend(("<|"+reverse[token]+"|>").encode())
            else:
                raise ValueError("Invalid token ID")
        return result.decode("utf-8", errors="replace")

    def encode_chat(self, messages, add_generation_prompt=False):
        ids = [SPECIAL["bos"]]
        for message in messages:
            role = message["role"]
            if role not in ("system", "user", "assistant"):
                raise ValueError("Invalid role")
            ids.extend([SPECIAL[role], *self.encode(message["content"]), SPECIAL["turn_end"]])
        if add_generation_prompt:
            ids.append(SPECIAL["assistant"])
        return ids

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix+".tmp")
        tmp.write_text(json.dumps({"format":"nexa-byte-bpe-v1","special":SPECIAL,"merges":self.merges}), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != "nexa-byte-bpe-v1" or data.get("special") != SPECIAL:
            raise ValueError("Incompatible tokenizer")
        return cls(data["merges"])
