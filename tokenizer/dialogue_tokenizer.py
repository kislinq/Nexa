
import re

from tokenizer.tokenizer import BPETokenizer


class DialogueBPETokenizer:
    SPECIAL_TOKENS = [
        "<|user|>",
        "<|assistant|>",
        "<|end|>",
        "<|turn_end|>",
    ]

    def __init__(self, base_tokenizer):
        self.base = base_tokenizer

        self.special_to_id = {
            token: self.base.vocab_size + index
            for index, token in enumerate(self.SPECIAL_TOKENS)
        }

        self.id_to_special = {
            value: key
            for key, value in self.special_to_id.items()
        }

        self.vocab_size = (
            self.base.vocab_size + len(self.SPECIAL_TOKENS)
        )

        self.pattern = re.compile(
            "(" + "|".join(
                re.escape(token)
                for token in self.SPECIAL_TOKENS
            ) + ")"
        )

    @classmethod
    def load(cls, path):
        base = BPETokenizer()
        base.load(path)
        return cls(base)

    def encode(self, text):
        result = []

        parts = self.pattern.split(text)

        for part in parts:
            if not part:
                continue

            if part in self.special_to_id:
                result.append(self.special_to_id[part])
            else:
                result.extend(self.base.encode(part))

        return result

    def decode(self, ids):
        result = []
        ordinary = []

        def flush():
            if ordinary:
                result.append(self.base.decode(ordinary))
                ordinary.clear()

        for token_id in ids:
            token_id = int(token_id)

            if token_id in self.id_to_special:
                flush()
                result.append(self.id_to_special[token_id])
            elif 0 <= token_id < self.base.vocab_size:
                ordinary.append(token_id)

        flush()

        return "".join(result)

    def save(self, path):
        self.base.save(path)

    def get_special_id(self, token):
        return self.special_to_id[token]
