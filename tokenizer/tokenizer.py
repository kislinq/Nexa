import json
import re
import heapq
from collections import Counter, defaultdict


PATTERN = re.compile(r'\s+|[^\W\d_]+|\d+|[^\w\s]+|_+')


class BPETokenizer:
    def __init__(self):
        self.tokens = []
        self.stoi = {}
        self.merges = []
        self.merge_ranks = {}
        self.unk_id = 0

    @property
    def vocab_size(self):
        return len(self.tokens)

    def fit(self, text, vocab_size=2048, min_frequency=2):
        print("Preparing BPE vocabulary...")

        word_counts = Counter(PATTERN.findall(text))
        if not word_counts:
            raise ValueError("Empty training text")

        words = list(word_counts.items())
        alphabet = sorted(set(
            char for word, _ in words for char in word
        ))

        self.tokens = ['<UNK>'] + alphabet
        known_tokens = set(self.tokens)

        sequences = [list(word) for word, _ in words]
        frequencies = [freq for _, freq in words]

        pair_counts = Counter()
        postings = defaultdict(set)

        print("Unique text pieces:", len(words))
        print("Initial vocabulary:", len(self.tokens))

        for index, sequence in enumerate(sequences):
            frequency = frequencies[index]
            for i in range(len(sequence) - 1):
                pair = (sequence[i], sequence[i + 1])
                pair_counts[pair] += frequency
                postings[pair].add(index)

        heap = [
            (-count, pair)
            for pair, count in pair_counts.items()
            if count > 0
        ]
        heapq.heapify(heap)

        self.merges = []
        max_merges = vocab_size * 4

        while (
            len(self.tokens) < vocab_size
            and heap
            and len(self.merges) < max_merges
        ):
            negative_count, best_pair = heapq.heappop(heap)
            current_count = pair_counts.get(best_pair, 0)

            if -negative_count != current_count:
                continue

            if current_count < min_frequency:
                break

            left, right = best_pair
            merged_token = left + right
            self.merges.append(best_pair)

            if merged_token not in known_tokens:
                self.tokens.append(merged_token)
                known_tokens.add(merged_token)

            affected_words = list(postings.get(best_pair, ()))

            for index in affected_words:
                old_sequence = sequences[index]
                frequency = frequencies[index]

                for i in range(len(old_sequence) - 1):
                    pair = (old_sequence[i], old_sequence[i + 1])
                    pair_counts[pair] -= frequency
                    postings[pair].discard(index)

                new_sequence = []
                i = 0

                while i < len(old_sequence):
                    if (
                        i + 1 < len(old_sequence)
                        and old_sequence[i] == left
                        and old_sequence[i + 1] == right
                    ):
                        new_sequence.append(merged_token)
                        i += 2
                    else:
                        new_sequence.append(old_sequence[i])
                        i += 1

                sequences[index] = new_sequence

                for i in range(len(new_sequence) - 1):
                    pair = (new_sequence[i], new_sequence[i + 1])
                    pair_counts[pair] += frequency
                    postings[pair].add(index)

                    heapq.heappush(
                        heap,
                        (-pair_counts[pair], pair)
                    )

            if len(self.merges) % 100 == 0:
                print(
                    "BPE merges:", len(self.merges),
                    "| Vocabulary:", len(self.tokens)
                )

        print("\nBPE training complete.")
        print("Vocabulary:", len(self.tokens))
        print("Merge operations:", len(self.merges))

        self.stoi = {
            token: index for index, token in enumerate(self.tokens)
        }
        self.merge_ranks = {
            pair: rank for rank, pair in enumerate(self.merges)
        }

    def encode_piece(self, piece):
        symbols = list(piece)

        while len(symbols) > 1:
            best_rank = None
            best_pair = None

            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.merge_ranks.get(pair)

                if rank is None:
                    continue

                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            left, right = best_pair
            merged = left + right
            new_symbols = []
            i = 0

            while i < len(symbols):
                if (
                    i + 1 < len(symbols)
                    and symbols[i] == left
                    and symbols[i + 1] == right
                ):
                    new_symbols.append(merged)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1

            symbols = new_symbols

        return symbols

    def encode_iter(self, text):
        for match in PATTERN.finditer(text):
            piece = match.group(0)

            for token in self.encode_piece(piece):
                yield self.stoi.get(token, self.unk_id)

    def encode(self, text):
        return list(self.encode_iter(text))

    def decode(self, ids):
        result = []

        for index in ids:
            if 0 <= index < len(self.tokens):
                token = self.tokens[index]

                if token == '<UNK>':
                    result.append('�')
                else:
                    result.append(token)

        return ''.join(result)

    def save(self, path):
        data = {
            'version': 1,
            'tokens': self.tokens,
            'merges': [list(pair) for pair in self.merges]
        }

        with open(path, 'w', encoding='utf-8') as file:
            json.dump(data, file, ensure_ascii=False)

    def load(self, path):
        with open(path, 'r', encoding='utf-8') as file:
            data = json.load(file)

        self.tokens = data['tokens']
        self.merges = [tuple(pair) for pair in data['merges']]

        self.stoi = {
            token: index for index, token in enumerate(self.tokens)
        }

        self.merge_ranks = {
            pair: rank for rank, pair in enumerate(self.merges)
        }

        self.unk_id = 0


class CharTokenizer:
    def __init__(self):
        self.chars = []
        self.stoi = {}
        self.unk_id = 0

    @property
    def vocab_size(self):
        return len(self.chars)

    def fit(self, text):
        self.chars = ['<UNK>'] + sorted(set(text))
        self.stoi = {char: i for i, char in enumerate(self.chars)}

    def encode(self, text):
        return [self.stoi.get(char, self.unk_id) for char in text]

    def decode(self, ids):
        return ''.join(
            self.chars[i] if 0 <= i < len(self.chars) else ''
            for i in ids
        )

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as file:
            json.dump(self.chars, file, ensure_ascii=False)

    def load(self, path):
        with open(path, 'r', encoding='utf-8') as file:
            self.chars = json.load(file)
        self.stoi = {char: i for i, char in enumerate(self.chars)}
