from cs336_basics.tokenizer import Tokenizer
from cs336_basics.utils import save_vocab, save_merges
from cs336_basics.bpe import run_bpe
import os
import time
import resource


def train_tokenizer(dataset_path: str | os.PathLike, vocab_size: int, output_path: str | os.PathLike, special_tokens: list[str] | None = None, num_procs: int = 8):
    os.makedirs(output_path, exist_ok=True)
    t0 = time.time()
    vocab, merges = run_bpe(dataset_path, vocab_size, special_tokens, num_procs=num_procs)
    t1 = time.time()
    parent_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak_GB = (parent_rss + child_rss*num_procs) / 1024 / 1024
    longest_token = max(vocab.values(), key=len).decode("utf-8", errors="ignore")
    print(f"BPE training time: {t1 - t0} seconds\n"
          f"Vocab size: {len(vocab)}\n"
          f"Merges size: {len(merges)}\n"
          f"Peak memory usage: {peak_GB:.2f} GB\n"
          f"Longest token: {longest_token}"
          )
    save_vocab(vocab, os.path.join(output_path, "vocab.json"))
    save_merges(merges, os.path.join(output_path, "merges.txt"))

    tokenizer = Tokenizer.from_files(os.path.join(output_path, "vocab.json"), os.path.join(output_path, "merges.txt"), special_tokens)
    return tokenizer

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, default="tests/fixtures/corpus.en")
    parser.add_argument("--vocab_size", type=int, default=500)
    parser.add_argument("--output_path", type=str, default="tests/fixtures/tmp_tokenizer")
    parser.add_argument("--special_tokens", type=list[str], nargs="+", default=["<|endoftext|>"])
    parser.add_argument("--num_procs", type=int, default=8)
    args = parser.parse_args()
    tokenizer = train_tokenizer(args.dataset_path, args.vocab_size, args.output_path, args.special_tokens, args.num_procs)
