"""检查文件互通、合并优先级，以及任意输入切块时的流式编码一致性。"""

import random
from itertools import islice

import pytest

from cs336_basics.bpe import BYTE_VALUES, _save_results, train_bpe
from cs336_basics.tokenizer import Tokenizer


@pytest.fixture
def tokenizer():
    """包含竞争合并规则和重叠特殊 token 的小词表，不依赖外部下载。"""
    vocab = dict(enumerate(BYTE_VALUES))
    merges = [
        (b"t", b"h"),
        (b"h", b"e"),
        (b"th", b"e"),
        (b" ", b"the"),
        (b"a", b"b"),
        (b"ab", b"c"),
        (b"'", b"l"),
        (b"'l", b"l"),
    ]
    for left, right in merges:
        vocab[len(vocab)] = left + right
    return Tokenizer(vocab, merges, ["<x>", "<x>long", "def ghi end", "你好"])


def test_merge_priority_and_no_longest_vocab_shortcut(tokenizer):
    assert tokenizer.encode("the") == [tokenizer.token_to_id[b"the"]]
    # 只有词表项而没有对应规则时，不能直接使用最长词表匹配。
    no_merges = Tokenizer(tokenizer.vocab, [])
    assert no_merges.encode("the") == [ord("t"), ord("h"), ord("e")]


def test_decode_combines_bytes_before_replacing_errors(tokenizer):
    raw = "我😀".encode()
    assert tokenizer.decode(list(raw)) == "我😀"
    assert tokenizer.decode([0xFF]) == "\ufffd"
    assert tokenizer.decode([0xE6]) == "\ufffd"


@pytest.mark.parametrize(
    "text",
    [
        "the abc the",
        "i'll we're can't 'll 'l",
        "the \t\r\n  abc\n\n",
        " \n\nabc  \t",
        "the你好😀abc",
        "the<x>long abc<x>the",
        "abc def ghi end the",
        "abc def ghi enX the",
        "abc def ghi en",
        "<x><x>long<x>",
        "1234567890abc---!!!",
        "",
    ],
)
def test_streaming_at_every_split(tokenizer, text):
    expected = tokenizer.encode(text)
    for split in range(len(text) + 1):
        assert list(tokenizer.encode_iterable([text[:split], "", text[split:]])) == expected
    assert list(tokenizer.encode_iterable(iter(text))) == expected
    assert tokenizer.decode(expected) == text


def test_random_stream_boundaries(tokenizer):
    rng = random.Random(336)
    fragments = ["the", "abc", " ", "\t", "\n", "\r", "'", "ll", "ve", "😀", "你好", "<x>", "long", "def ghi en", "d", "X"]
    for _ in range(150):
        text = "".join(rng.choice(fragments) for _ in range(30))
        chunks = []
        offset = 0
        while offset < len(text):
            width = rng.randrange(1, 10)
            chunks.append(text[offset:offset + width])
            offset += width
        assert list(tokenizer.encode_iterable(chunks)) == tokenizer.encode(text)


def test_streaming_is_lazy(tokenizer):
    consumed = []

    def chunks():
        while True:
            consumed.append(1)
            yield "the abc\n"

    stream = tokenizer.encode_iterable(chunks())
    assert not consumed
    assert len(list(islice(stream, 20))) == 20
    assert len(consumed) < 20


def test_training_files_roundtrip(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("the cat ate. 你好😀<|endoftext|>the cat\n", encoding="utf-8")
    vocab, merges = train_bpe(corpus, 300, ["<|endoftext|>"])
    output = tmp_path / "trained"
    _save_results(output, vocab, merges, {})
    loaded = Tokenizer.from_files(output / "vocab.json", output / "merges.json", ["<|endoftext|>"])
    direct = Tokenizer(vocab, merges, ["<|endoftext|>"])
    text = "the cat 你好😀\r\n<|endoftext|>"
    assert loaded.encode(text) == direct.encode(text)
    assert loaded.decode(loaded.encode(text)) == text
    assert loaded.encode("<|endoftext|>") == [loaded.token_to_id[b"<|endoftext|>"]]


def test_special_tokens_with_sparse_ids_do_not_mutate_input():
    vocab = {17 + 2 * i: token for i, token in enumerate(BYTE_VALUES)}
    original = dict(vocab)
    tokenizer = Tokenizer(vocab, [], ["<extra>", "<extra>"])
    assert vocab == original
    assert tokenizer.encode("<extra>") == [max(original) + 1]
    assert len(tokenizer.vocab) == len(original) + 1
