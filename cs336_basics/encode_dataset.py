import argparse
import os
import time

import numpy as np

from cs336_basics.tokenizer import Tokenizer

FLUSH_EVERY = 1_000_000  # 每攒够这么多 id 就落盘一次，控制内存


def encode_file(
    text_path: str,
    tokenizer: Tokenizer,
    output_path: str,
    use_cache: bool = True,
) -> int:
    it = tokenizer.encode_iterable_cached if use_cache else tokenizer.encode_iterable

    total = 0
    buf: list[int] = []
    with open(text_path, "r", encoding="utf-8") as f, open(output_path, "wb") as out:
        for tid in it(f):
            buf.append(tid)
            if len(buf) >= FLUSH_EVERY:
                np.asarray(buf, dtype=np.uint16).tofile(out)
                total += len(buf)
                buf.clear()
        if buf:
            np.asarray(buf, dtype=np.uint16).tofile(out)
            total += len(buf)

    size = os.path.getsize(output_path)
    expected = total * np.dtype(np.uint16).itemsize
    assert size == expected, f"写入字节数不符: {size} != {expected}"
    return total


def load_ids(path: str) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text_path", required=True)
    parser.add_argument("--tokenizer_dir", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--no_cache", action="store_true")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_files(
        os.path.join(args.tokenizer_dir, "vocab.json"),
        os.path.join(args.tokenizer_dir, "merges.txt"),
        ["<|endoftext|>"],
    )

    in_bytes = os.path.getsize(args.text_path)

    t0 = time.time()
    n = encode_file(args.text_path, tokenizer, args.output_path, use_cache=not args.no_cache)
    dt = time.time() - t0

    print(f"文件:      {args.text_path}")
    print(f"输出:      {args.output_path}")
    print(f"token 数:  {n:,}")
    print(f"耗时:      {dt:.1f}s")
    print(f"吞吐:      {in_bytes / dt / 1e6:.2f} MB/s")
    print(f"压缩率:    {in_bytes / n:.3f} bytes/token")
    print(f"缓存条目:  {len(tokenizer._cached):,}")


if __name__ == "__main__":
    main()
