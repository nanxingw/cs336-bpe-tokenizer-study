"""补充检查增量计数、重叠合并，以及 Windows 下的多进程预分词。"""

import json
import random
from collections import Counter

import pytest

from cs336_basics import bpe
from cs336_basics.bpe import (
    BYTE_VALUES,
    _count_file_chunk,
    _find_chunk_boundaries,
    _learn_merges,
    _pretokenize_and_count,
    _save_results,
    train_bpe,
)


def _naive_merges(counts, limit):
    """每轮完整重算频率的独立参考实现；刻意不优化，用于核对增量算法。"""
    words = {tokens: count for tokens, count in counts.items()}
    merges = []
    for _ in range(limit):
        pairs = Counter()
        for tokens, frequency in words.items():
            for pair in zip(tokens, tokens[1:]):
                pairs[pair] += frequency
        if not pairs:
            break
        best = max(pairs, key=lambda pair: (pairs[pair], pair))
        merges.append(best)
        updated = Counter()
        for tokens, frequency in words.items():
            pending = list(tokens)
            merged = []
            while pending:
                if tuple(pending[:2]) == best:
                    merged.append(b"".join(pending[:2]))
                    del pending[:2]
                else:
                    merged.append(pending.pop(0))
            updated[tuple(merged)] += frequency
        words = updated
    return merges


def test_incremental_counts_match_full_rescan():
    rng = random.Random(336)
    for _ in range(60):
        counts = Counter()
        for _ in range(15):
            word = bytes(rng.choice(b"aabc") for _ in range(rng.randrange(1, 13)))
            counts[tuple(BYTE_VALUES[b] for b in word)] += rng.randrange(1, 8)
        vocab = dict(enumerate(BYTE_VALUES))
        assert _learn_merges(counts, vocab, 286) == _naive_merges(counts, 30)


def test_special_boundaries_and_unicode():
    counts = _pretokenize_and_count("你好<|x|>😀<|x|>你好", ["<|x|>"])
    assert Counter({b"".join(tokens): count for tokens, count in counts.items()}) == {
        "你好".encode(): 2,
        "😀".encode(): 1,
    }
    counts = _pretokenize_and_count("ab<|x|>cd<|x|><|x|>ab", ["<|x|>"])
    assert Counter({b"".join(tokens): count for tokens, count in counts.items()}) == {b"ab": 2, b"cd": 1}


@pytest.mark.parametrize("preserve_newlines", [False, True])
def test_parallel_training_matches_serial(tmp_path, preserve_newlines):
    path = tmp_path / "corpus.txt"
    path.write_bytes(("你好 😀! Hello world.\r\n<|endoftext|>" * 60).encode())
    expected = train_bpe(path, 310, ["<|endoftext|>"], preserve_newlines=preserve_newlines)
    stats = {}
    actual = train_bpe(
        path, 310, ["<|endoftext|>"], num_workers=2, preserve_newlines=preserve_newlines, stats=stats
    )
    assert actual == expected
    assert stats["effective_workers"] == 2


def test_marker_across_read_boundary(tmp_path):
    marker = b"<|endoftext|>"
    size = 262144
    position = size // 2 + 65532
    path = tmp_path / "boundary.txt"
    path.write_bytes(b"x" * position + marker + b"x" * (size - position - len(marker)))
    assert _find_chunk_boundaries(path, 2, marker) == [0, position, size]


def test_empty_corpus_and_too_small_vocabulary(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_bytes(b"")
    vocab, merges = train_bpe(path, 300, ["<|endoftext|>"])
    assert len(vocab) == 257
    assert merges == []
    with pytest.raises(ValueError, match="at least 257"):
        train_bpe(path, 256, ["<|endoftext|>"])


def test_serialized_bytes_round_trip(tmp_path):
    vocab = {0: b"\x00", 1: b"\xff", 2: "你好".encode()}
    merges = [(b"\x00", b"\xff")]
    _save_results(tmp_path, vocab, merges, {})
    loaded_vocab = json.loads((tmp_path / "vocab.json").read_text(encoding="utf-8"))
    loaded_merges = json.loads((tmp_path / "merges.json").read_text(encoding="utf-8"))
    assert {int(key): bytes.fromhex(value) for key, value in loaded_vocab.items()} == vocab
    assert [tuple(bytes.fromhex(part) for part in pair) for pair in loaded_merges] == merges


@pytest.mark.parametrize("preserve_newlines", [False, True])
@pytest.mark.parametrize("special_tokens", [[], ["<|endoftext|>"], ["aaa"], ["<x>", "<x>long", "'s"]])
def test_streamed_counts_match_whole_text_at_byte_boundaries(tmp_path, monkeypatch, preserve_newlines, special_tokens):
    """强制在 UTF-8、CRLF、特殊 token、缩写和空白内部切块，核对完整频次表。"""
    text = "你好😀 café i'm we'll it's\r\n  \t\rnext   !? 's abcaaaab<x>long<X> <|endoftext|> end\r"
    raw = text.encode("utf-8")
    path = tmp_path / "stream.txt"
    path.write_bytes(raw)
    normalized = text if preserve_newlines else text.replace("\r\n", "\n").replace("\r", "\n")
    expected = _pretokenize_and_count(normalized, special_tokens)
    for size in range(1, 32):
        monkeypatch.setattr(bpe, "READ_CHUNK_BYTES", size)
        assert _count_file_chunk((str(path), 0, len(raw), special_tokens, preserve_newlines)) == expected


def test_streamed_reader_does_not_read_entire_partition(tmp_path, monkeypatch):
    """读取器必须遵守小块上限，不能回退成一次性读取整个进程分区。"""
    import builtins

    text = "重复的单词 hello world! <|endoftext|>" * 100
    raw = text.encode()
    path = tmp_path / "bounded.txt"
    path.write_bytes(raw)
    sizes = []

    class CheckedReader:
        def __init__(self, *args, **kwargs):
            self.source = builtins.open(*args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.source.close()

        def seek(self, offset):
            return self.source.seek(offset)

        def read(self, size):
            assert 0 < size <= 37
            sizes.append(size)
            return self.source.read(size)

    monkeypatch.setattr(bpe, "READ_CHUNK_BYTES", 37)
    monkeypatch.setattr(bpe, "open", CheckedReader, raising=False)
    assert _count_file_chunk((str(path), 0, len(raw), ["<|endoftext|>"], True)) == _pretokenize_and_count(
        text, ["<|endoftext|>"]
    )
    assert len(sizes) > 1


def test_streamed_counts_randomized_boundaries(tmp_path, monkeypatch):
    """随机混合缩写、空白和相互重叠的特殊 token，比较流式与整段处理。"""
    rng = random.Random(337)
    path = tmp_path / "random.txt"
    fragments = ["a", "你", "😀", " ", "\n", "\r", "\t", "'", "s", "ll", "<x>", "<x>long", "aaa", "!!"]
    for _ in range(80):
        text = "".join(rng.choices(fragments, k=40))
        raw = text.encode()
        path.write_bytes(raw)
        specials = rng.choice([[], ["aaa"], ["<x>"], ["<x>", "<x>long"]])
        monkeypatch.setattr(bpe, "READ_CHUNK_BYTES", rng.randrange(1, 40))
        assert _count_file_chunk((str(path), 0, len(raw), specials, True)) == _pretokenize_and_count(text, specials), (
            text, specials, bpe.READ_CHUNK_BYTES
        )
