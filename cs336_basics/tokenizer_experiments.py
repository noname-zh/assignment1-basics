from cs336_basics.tokenizer import Tokenizer
import os
import time


def sample_documents(path: str, num_documents: int = 10):
    with open(path, "r") as f:
        text = f.read()
        text = text.split("<|endoftext|>")[:num_documents]
    return text


def compress_rate_batch(texts: list[str], tokenizer: Tokenizer):
    text_bytes_lengths = 0
    text_tokens_lengths = 0
    for text in texts:
        text_bytes = text.encode("utf-8")
        text_tokens = tokenizer.encode(text)
        text_bytes_lengths += len(text_bytes)
        text_tokens_lengths += len(text_tokens)
    return text_bytes_lengths / text_tokens_lengths

def main():
    # Tiny Stories
    tiny_stories_path = "tokenizers/tinystories"
    tiny_stories_vocab_path = os.path.join(tiny_stories_path, "vocab.json")
    tiny_stories_merges_path = os.path.join(tiny_stories_path, "merges.txt")
    tiny_stories_tokenizer = Tokenizer.from_files(tiny_stories_vocab_path, tiny_stories_merges_path, ["<|endoftext|>"])


    tiny_stories_valid_path = "data/TinyStoriesV2-GPT4-valid.txt"
    tiny_stories_valid_text = sample_documents(tiny_stories_valid_path, 10)
    compressed_rate = compress_rate_batch(tiny_stories_valid_text, tiny_stories_tokenizer)
    
    print(f"Tiny Stories Compressed rate: {compressed_rate}")


    # OWT

    owt_path = "tokenizers/owt"
    owt_vocab_path = os.path.join(owt_path, "vocab.json")
    owt_merges_path = os.path.join(owt_path, "merges.txt")
    owt_tokenizer = Tokenizer.from_files(owt_vocab_path, owt_merges_path, ["<|endoftext|>"])
    
    owt_valid_path = "data/owt_valid.txt"
    owt_valid_text = sample_documents(owt_valid_path, 10)
    compressed_rate = compress_rate_batch(owt_valid_text, owt_tokenizer)
    print(f"OWT Valid Compressed rate: {compressed_rate}")

    #exchange
    compressed_rate = compress_rate_batch(owt_valid_text, tiny_stories_tokenizer)
    print(f"OWT Valid Compressed rate (Tiny Stories Tokenizer): {compressed_rate}")

    compressed_rate = compress_rate_batch(tiny_stories_valid_text, owt_tokenizer)
    print(f"Tiny Stories Valid Compressed rate (OWT Tokenizer): {compressed_rate}")

if __name__ == "__main__":
    main()