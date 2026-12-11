from typing import Any


import os
import regex as re
from collections import Counter, defaultdict
from cs336_basics.utils import find_chunk_boundaries, save_vocab, save_merges
from multiprocessing import Pool


def merge(indices: list[bytes], pair: tuple[bytes, bytes], new_symbol: bytes) -> list[bytes]:  
    """Return `indices`, but with all instances of `pair` replaced with `new_index`."""
    new_indices = []  
    i = 0  
    while i < len(indices):
        if i + 1 < len(indices) and indices[i] == pair[0] and indices[i + 1] == pair[1]:
            new_indices.append(new_symbol)
            i += 2
           
        else:
            new_indices.append(indices[i])
            i += 1
    return tuple(new_indices)

def update_pair_counts(word, pairs, pairs_words, delta, freq):
    for l, r in zip(word, word[1:]):
        tmp_pair = tuple([l,r])
        pairs[tmp_pair]+=delta*freq
        if pairs[tmp_pair]<=0:
            del pairs[tmp_pair]
        affected_words = pairs_words.get(tmp_pair)
        if delta>0:
            pairs_words[tmp_pair].add(word)
        else:
            if affected_words:
                pairs_words[tmp_pair].discard(word)
                if len(pairs_words[tmp_pair])<=0:
                    del pairs_words[tmp_pair]

    return pairs, pairs_words

def apply_merge(total: Counter, pairs, pairs_words, pair: tuple[bytes, bytes], new_symbol: bytes) -> Counter:
    # new_total = Counter(total)
    # for words, freq in total.items():
    #     if pair[0] in words and pair[1] in words:
    #         new_words = merge(list[bytes](words), pair, new_symbol)
    #         if new_words==words:
    #             continue
    #         del new_total[words]
    #         new_total[new_words] += freq
            
    #         pairs = update_pair_counts(words, pairs, -1,freq)
    #         pairs = update_pair_counts(new_words, pairs, 1, freq)
            
    #     else:
    #         pass
        
    affected_words = pairs_words.pop(pair, set())
    for word in affected_words:
        freq = total.pop(word)
        new_word = merge(list(word), pair, new_symbol)
        total[new_word] += freq
        pairs, pairs_words = update_pair_counts(word, pairs, pairs_words, -1, freq)
        pairs, pairs_words = update_pair_counts(new_word, pairs, pairs_words, 1, freq)
    return total, pairs, pairs_words

def get_most_frequent_pair(pairs: Counter):
    return max(pairs.items(), key=lambda x: (x[1], x[0]))[0]

def count_pairs(total: Counter):
    pairs = Counter()
    pairs_words = defaultdict(set)
    for k, v in total.items():
        for l, r in zip(k, k[1:]): 
            pairs[(l, r)] += v
            pairs_words[(l, r)].add(k)
    return pairs, pairs_words

def count_pretokens(tokens: list[str]):
    token_counts = Counter(tokens)
    return {tuple(bytes([b]) for b in token.encode("utf-8")) : count for token, count in token_counts.items()}

def pretokenize(piece: str):
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    tokens = [match.group() for match in re.finditer(PAT, piece)]
    assert ''.join(tokens) == piece
    return tokens


def count_chunk(args) -> Counter:
    file_path, start_index, end_index, special_tokens = args 
    with open(file_path, "rb") as f:
        f.seek(start_index)
        data = f.read(end_index - start_index).decode("utf-8", errors="ignore")
    return count_text(data, special_tokens)

def count_text(data, special_tokens) -> Counter:
    if len(special_tokens) > 0:
        special_tokens_regex = "|".join(sorted([re.escape(special_token) for special_token in special_tokens], key=len, reverse=True))
        pieces = re.split(special_tokens_regex, data)
    else:
        pieces = [data]
    total = Counter()
    for piece in pieces:
        total.update(count_pretokens(pretokenize(piece)))
    return total


def parallel_count(file_path, special_tokens, **kwargs):
    num_procs = min(kwargs.get("num_procs", 8), os.cpu_count())
    
    segment_token = special_tokens[0].encode("utf-8")
    with open(file_path, "rb") as f:
        chunk_boundaries = find_chunk_boundaries(f, num_procs, segment_token)
        if len(chunk_boundaries) <= 2 or num_procs == 1:
            f.seek(0)
            return count_text(f.read().decode("utf-8", errors="ignore"), special_tokens)

        task = [(file_path, s, e, special_tokens) for s,e in zip(chunk_boundaries, chunk_boundaries[1:])]
        with Pool(min(len(task), num_procs)) as p:
            parts = p.map(count_chunk, task)
        return sum(parts, Counter())


def run_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str] | None = None,
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    
    special_tokens = special_tokens if special_tokens is not None else []
    size = os.path.getsize(input_path)

    if size > 1024*1024*10 and len(special_tokens) > 0:
        total = parallel_count(input_path, special_tokens, **kwargs)
    else:
        with open(input_path, "r", encoding="utf-8") as f:
            data = f.read()
            total = count_text(data, special_tokens)

    pairs, pairs_words = count_pairs(total)
    

    vocab = {i: bytes([i]) for i in range(256)}
    merges = []

    for i, special_token in enumerate(special_tokens):
        vocab[256+i] = special_token.encode("utf-8") 


    while len(vocab) < vocab_size and len(pairs) > 0:
        most_frequent_pair = get_most_frequent_pair(pairs)
        new_symbol = most_frequent_pair[0] + most_frequent_pair[1]
        vocab[len(vocab)] = new_symbol
        merges.append(most_frequent_pair)
        total, pairs, pairs_words = apply_merge(total, pairs, pairs_words, most_frequent_pair, new_symbol)

    return vocab, merges






if __name__ == "__main__":
    path = "tests/fixtures/tinystories_sample.txt"
    v, m = run_bpe("tests/fixtures/tinystories_sample.txt", 1000, ["<|endoftext|>"])
    save_vocab(v, "tests/fixtures/vocab.json")