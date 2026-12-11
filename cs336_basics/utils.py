import os
from typing import BinaryIO
from functools import lru_cache
import json


def save_vocab(vocab, path):
    new_vocab = {}
    m = gpt2_bytes_to_unicode()
    for token_id, token_bytes in vocab.items():
        new_token_bytes = ''.join(m[b] for b in token_bytes)
        new_vocab[new_token_bytes] = token_id
    with open(path, "w", encoding="utf-8") as f:
        json.dump(new_vocab, f, ensure_ascii=False)


def load_vocab(path) -> dict:
    new_vocab = {}
    with open(path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    m = {value: key for key, value in gpt2_bytes_to_unicode().items()}
    for token_bytes, token_id in vocab.items():
        new_token_bytes = bytes([m[b] for b in token_bytes])
        new_vocab[token_id] = new_token_bytes
    return new_vocab

def save_merges(merges, path):
    m = gpt2_bytes_to_unicode()
    with open(path, "w", encoding="utf-8") as f:
        for (a, b) in merges:
            new_a = ''.join(m[b] for b in a)
            new_b = ''.join(m[b] for b in b)
            f.write(f"{new_a} {new_b}\n")

def load_merges(path) -> list:
    m = {value: key for key, value in gpt2_bytes_to_unicode().items()}
    with open(path, "r", encoding="utf-8") as f:
        merges = []
        for line in f:
            clean_line = line.rstrip()
            if clean_line and len(clean_line.split(' '))==2:
                left, right = clean_line.split(' ')
                new_left = bytes([m[b] for b in left])
                new_right = bytes([m[b] for b in right])
                merges.append((new_left, new_right))
    return merges

@lru_cache
def gpt2_bytes_to_unicode() -> dict[int, str]:
    """
    Returns a mapping between every possible byte (an integer from 0 to 255) to a
    printable unicode string character representation. This function is taken
    from the GPT-2 code.

    For example, `chr(0)` is `\x00`, which is an unprintable character:

    >>> chr(0)
    '\x00'
    >>> print(chr(0))

    As a result, this function returns a dictionary `d` where `d[0]` returns `Ā`.
    The bytes that are visually printable keep their original string representation [1].
    For example, `chr(33)` returns `!`, and so accordingly `d[33]` returns `!`.
    Note in particular that the space character `chr(32)` becomes `d[32]`, which
    returns 'Ġ'.

    For unprintable characters, the function shifts takes the integer representing
    the Unicode code point of that character (returned by the Python `ord`) function
    and shifts it by 256. For example, `ord(" ")` returns `32`, so the the space character
    ' ' is shifted to `256 + 32`. Since `chr(256 + 32)` returns `Ġ`, we use that as the
    string representation of the space.

    This function can simplify the BPE implementation and makes it slightly easier to
    manually inspect the generated merges after they're serialized to a file.
    """
    # These 188 integers can used as-is, since they are not whitespace or control characters.
    # See https://www.ssec.wisc.edu/~tomw/java/unicode.html.
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    # now get the representations of the other 68 integers that do need shifting
    # each will get mapped chr(256 + n), where n will grow from 0...67 in the loop
    # Get printable representations of the remaining integers 68 integers.
    n = 0
    for b in range(2**8):
        if b not in bs:
            # If this integer isn't in our list of visually-representable
            # charcters, then map it to the next nice character (offset by 256)
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    characters = [chr(n) for n in cs]
    d = dict(zip(bs, characters))
    return d




def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))