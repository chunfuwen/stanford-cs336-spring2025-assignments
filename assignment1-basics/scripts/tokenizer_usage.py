"""
How to use the trained byte-level BPE tokenizer.

Usage:
    # Run the built-in demo (encode/decode, special tokens, streaming)
    uv run python scripts/tokenizer_usage.py

    # Encode a text file into a uint16 .bin for LM training
    uv run python scripts/tokenizer_usage.py \
        --input data/TinyStoriesV2-GPT4-valid.txt \
        --output workspace/tinystories_valid.uint16.bin

    # Use the OWT tokenizer instead
    uv run python scripts/tokenizer_usage.py \
        --vocab workspace/owt_bpe_vocab_32000.pkl \
        --merges workspace/owt_bpe_merges_32000.pkl
"""

import argparse

import numpy as np

from cs336_basics.tokenizer import Tokenizer

EOT = "<|endoftext|>"

TINYSTORIES_VOCAB = "workspace/tinystories_bpe_vocab.pkl"
TINYSTORIES_MERGES = "workspace/tinystories_bpe_merges.pkl"


def load_tokenizer(vocab_path: str, merges_path: str) -> Tokenizer:
    """Load a trained tokenizer from the two pickle files produced by train_bpe."""
    return Tokenizer.from_files(
        vocab_path,
        merges_path,
        special_tokens=[EOT],
    )


def encode_to_uint16_bin(
    tokenizer: Tokenizer,
    input_path: str,
    output_path: str,
    *,
    chunk_tokens: int = 1_000_000,
) -> int:
    """
    Stream-encode a text file into a flat uint16 token array.

    Returns the total number of tokens written.
    """
    total = 0
    buf = np.empty(chunk_tokens, dtype=np.uint16)
    n = 0

    with open(input_path, "r", encoding="utf-8", errors="ignore") as fin, open(
        output_path, "wb"
    ) as fout:
        for tid in tokenizer.encode_iterable(fin):
            if tid < 0 or tid > 65535:
                raise ValueError(f"token id {tid} does not fit in uint16")
            buf[n] = tid
            n += 1
            total += 1
            if n == chunk_tokens:
                fout.write(buf.tobytes())
                n = 0
        if n:
            fout.write(buf[:n].tobytes())

    return total


def demo(tokenizer: Tokenizer) -> None:
    text = "Once upon a time, there was a little girl named Lily."

    # 1) encode: text -> token IDs
    ids = tokenizer.encode(text)
    print("text     :", text)
    print("ids      :", ids)
    print("n_tokens :", len(ids))
    print("bytes    :", len(text.encode("utf-8")))
    print("bytes/tok:", len(text.encode("utf-8")) / len(ids))

    # 2) decode: token IDs -> text
    print("decoded  :", tokenizer.decode(ids))
    print("roundtrip:", tokenizer.decode(ids) == text)

    # 3) special tokens are matched as whole units
    with_special = f"hello{EOT}world"
    print("\nspecial text :", repr(with_special))
    print("special ids  :", tokenizer.encode(with_special))
    print("EOT id       :", tokenizer.special_id[EOT])

    # 4) streaming encode (never loads the whole file)
    chunks = ["Hello ", "world. ", "This is ", "streaming."]
    stream_ids = list(tokenizer.encode_iterable(chunks))
    print("\nstream ids   :", stream_ids)
    print("stream decode:", tokenizer.decode(stream_ids))


def main() -> None:
    parser = argparse.ArgumentParser(description="Use the trained BPE tokenizer.")
    parser.add_argument("--vocab", default=TINYSTORIES_VOCAB, help="path to vocab .pkl")
    parser.add_argument("--merges", default=TINYSTORIES_MERGES, help="path to merges .pkl")
    parser.add_argument("--input", default=None, help="text file to encode to uint16 .bin")
    parser.add_argument("--output", default=None, help="output .bin path")
    parser.add_argument("--chunk-tokens", type=int, default=1_000_000)
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.vocab, args.merges)

    if args.input:
        output = args.output or "workspace/tokens.uint16.bin"
        total = encode_to_uint16_bin(
            tokenizer, args.input, output, chunk_tokens=args.chunk_tokens
        )
        print(f"Wrote {total} tokens -> {output}")
    else:
        demo(tokenizer)


if __name__ == "__main__":
    main()
