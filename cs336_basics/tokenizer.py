from typing import Any, Iterable, Iterator
from collections import Counter
from cs336_basics.bpe import pretokenize
from cs336_basics.utils import *
import regex as re


class Tokenizer:
    def __init__(self, vocab, merges, special_tokens: list[str] | None = None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens if special_tokens is not None else []
        self.bytes_to_id = {v: k for k, v in vocab.items()}
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self.special_tokens_ids = {token:self.bytes_to_id[token.encode("utf-8")] for token in self.special_tokens}
        self.special_tokens_regex = "(" + "|".join(sorted([re.escape(special_token) for special_token in self.special_tokens], key=len, reverse=True)) + ")"
        self._cached = {}

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens: list[str] | None = None):
        vocab = load_vocab(vocab_filepath)
        merges = load_merges(merges_filepath)
        return cls(vocab, merges, special_tokens)

    def merge_pairs(self, chunk):
        tmp_pairs = {(l, r): self.ranks[(l, r)] for l, r in zip(chunk, chunk[1:]) if (l,r) in self.ranks.keys()}
        sorted_pair = min(tmp_pairs.items(), key=lambda x: x[1]) if len(tmp_pairs)>0 else []

        return sorted_pair

    def encode_pretoken(self, chunk):
        chunk_bytes = chunk.encode("utf-8")

        new_bytes_chunk = [bytes([b]) for b in chunk_bytes]

        while True:
            sorted_pair = self.merge_pairs(new_bytes_chunk)
            if len(sorted_pair)==0:
                break
            pair, _ = sorted_pair

            tmp_chunk = []
            i = 0
            while i < len(new_bytes_chunk):
                if i + 1 < len(new_bytes_chunk) and new_bytes_chunk[i] == pair[0] and new_bytes_chunk[i + 1] == pair[1]:
                    tmp_chunk.append(pair[0] + pair[1])
                    i += 2
                
                else:
                    tmp_chunk.append(new_bytes_chunk[i])
                    i += 1
            new_bytes_chunk = tmp_chunk

        return new_bytes_chunk
    
    def _split_pieces(self, text: str) -> list[str]:
        if len(self.special_tokens_ids) > 0:
            pieces = re.split(self.special_tokens_regex, text)
        else:
            pieces = [text]

        return pieces

    def _ids_of_chunk(self, chunk: str, use_cache: bool = False) -> list[int]:
        if use_cache:
            cached = self._cached.get(chunk)
            if cached is not None:
                return cached

        symbols = self.encode_pretoken(chunk)
        ids = [self.bytes_to_id[symbol] for symbol in symbols]

        if use_cache:
            self._cached[chunk] = ids
        return ids

    def _iter_ids(self, text: str, use_cache: bool = False) -> Iterator[int]:
        for piece in self._split_pieces(text):
            if piece in self.special_tokens_ids:
                yield self.special_tokens_ids[piece]
                continue
            for chunk in pretokenize(piece):
                yield from self._ids_of_chunk(chunk, use_cache=use_cache)

    def encode(self, text: str) -> list[int]:
        return list(self._iter_ids(text))

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for line in iterable:
            yield from self.encode(line)

    def encode_iterable_cached(self, iterable: Iterable[str]) -> Iterator[int]:
        for line in iterable:
            yield from self._iter_ids(line, use_cache=True)

    def decode(self, ids: list[int]) -> str:
        tmp_bytes = [self.vocab[id] for id in ids]
        full_bytes =  b''.join(tmp_bytes)
        return full_bytes.decode("utf-8", errors='replace')



if __name__ == "__main__":
    vocab = {0: b'a', 1: b'b', 2: b'c', 3: b'ab', 4: b'abc', 5: b'<|endoftext|>'}
    merges = [(b'a', b'b'), (b'ab', b'c')]
    tok = Tokenizer(vocab, merges, ["<|endoftext|>"])

    assert tok.encode("abc<|endoftext|>bca") == [4, 5, 1, 2, 0]
    assert tok.encode("") == []






