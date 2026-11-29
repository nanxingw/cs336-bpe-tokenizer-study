"""使用已训练的字节词表和有序合并规则，对文本进行编码和解码。"""

from __future__ import annotations

import argparse
import json
import os
from collections import OrderedDict, deque
from collections.abc import Iterable, Iterator
from pathlib import Path

import regex

from .bpe import BYTE_VALUES, PRETOKEN_PATTERN, Pair, _merge_word


class Tokenizer:
    """字节级 BPE 分词器；编码阶段只使用固定规则，不重新统计频率。

    vocab：token ID 到字节串的映射。
    merges：按训练顺序排列的相邻 token 合并规则，越靠前优先级越高。
    special_tokens：需要完整保留的字符串；不存在于词表中时自动追加。
    """

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[Pair],
        special_tokens: list[str] | None = None,
    ) -> None:
        if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 for i in vocab):
            raise ValueError("词表 ID 必须是非负整数")
        if any(not isinstance(token, bytes) or not token for token in vocab.values()):
            raise ValueError("词表项必须是非空 bytes")
        # 复制词表，避免追加特殊 token 时修改调用方的数据。
        self.vocab = dict(vocab)
        self.token_to_id = {token: token_id for token_id, token in self.vocab.items()}
        self.special_tokens = list(dict.fromkeys(special_tokens or []))
        if any(not isinstance(token, str) or not token for token in self.special_tokens):
            raise ValueError("特殊 token 必须是非空字符串")
        next_id = max(self.vocab, default=-1) + 1
        self.special_token_ids: dict[str, int] = {}
        for token in self.special_tokens:
            raw = token.encode("utf-8")
            if raw not in self.token_to_id:
                self.vocab[next_id] = raw
                self.token_to_id[raw] = next_id
                next_id += 1
            self.special_token_ids[token] = self.token_to_id[raw]

        self.merges = list(merges)
        self.merge_ranks: dict[Pair, int] = {}
        for rank, pair in enumerate(self.merges):
            if len(pair) != 2 or any(not isinstance(part, bytes) or not part for part in pair):
                raise ValueError("每条合并规则必须包含两个非空字节串")
            left, right = pair
            if any(part not in self.token_to_id for part in (left, right, left + right)):
                raise ValueError(f"合并规则引用了词表中不存在的 token：{pair!r}")
            self.merge_ranks.setdefault((left, right), rank)

        # 长字符串优先，保证重叠的特殊 token 采用当前位置的最长匹配。
        self._special_pattern = (
            regex.compile("|".join(regex.escape(s) for s in sorted(self.special_tokens, key=len, reverse=True)))
            if self.special_tokens else None
        )
        # 缓存大小固定，避免处理大语料时把全部遇到过的单词存入内存。
        self._cache: OrderedDict[bytes, tuple[int, ...]] = OrderedDict()
        self._cache_size = 1024

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike,
        merges_filepath: str | os.PathLike,
        special_tokens: list[str] | None = None,
    ) -> Tokenizer:
        """加载训练程序输出的 JSON；其中字节串使用十六进制保存。

        词表格式为 {"整数 ID": "十六进制字节串"}，
        合并规则格式为 [["左侧十六进制", "右侧十六进制"], ...]。
        不自动推断特殊 token，调用方通过 special_tokens 显式指定。
        """
        raw_vocab = json.loads(Path(vocab_filepath).read_text(encoding="utf-8"))
        raw_merges = json.loads(Path(merges_filepath).read_text(encoding="utf-8"))
        if not isinstance(raw_vocab, dict) or not isinstance(raw_merges, list):
            raise ValueError("词表必须是 JSON 对象，合并规则必须是 JSON 列表")
        try:
            vocab = {int(token_id): bytes.fromhex(token) for token_id, token in raw_vocab.items()}
            merges = []
            for pair in raw_merges:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError("合并规则必须包含两个元素")
                merges.append((bytes.fromhex(pair[0]), bytes.fromhex(pair[1])))
        except (TypeError, ValueError) as exc:
            raise ValueError("无法读取十六进制词表或合并规则") from exc
        return cls(vocab, merges, special_tokens)

    def _iter_pieces(self, text: str) -> Iterator[tuple[int, int, int | None]]:
        """生成文本片段的起止位置；第三项只在特殊 token 时保存其 ID。"""
        start = 0
        if self._special_pattern is not None:
            for special in self._special_pattern.finditer(text):
                for match in PRETOKEN_PATTERN.finditer(text, start, special.start()):
                    yield match.start(), match.end(), None
                yield special.start(), special.end(), self.special_token_ids[special.group()]
                start = special.end()
        for match in PRETOKEN_PATTERN.finditer(text, start):
            yield match.start(), match.end(), None

    def _encode_pretoken(self, text: str) -> tuple[int, ...]:
        """将一个普通预分词单元变成字节，再按优先级执行相邻合并。"""
        raw = text.encode("utf-8")
        cached = self._cache.get(raw)
        if cached is not None:
            self._cache.move_to_end(raw)
            return cached
        tokens = tuple(BYTE_VALUES[b] for b in raw)
        while len(tokens) > 1:
            # 选择当前确实相邻、且训练顺序最靠前的一对。
            best = min(
                zip(tokens, tokens[1:]),
                key=lambda pair: self.merge_ranks.get(pair, float("inf")),
            )
            if best not in self.merge_ranks:
                break
            tokens = _merge_word(tokens, best)
        try:
            ids = tuple(self.token_to_id[token] for token in tokens)
        except KeyError as exc:
            raise ValueError(f"词表缺少编码所需的字节 token：{exc.args[0]!r}") from exc
        self._cache[raw] = ids
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return ids

    def _iter_ids(self, text: str) -> Iterator[int]:
        """特殊 token 直接输出 ID；普通片段独立执行 BPE。"""
        for start, end, special_id in self._iter_pieces(text):
            if special_id is not None:
                yield special_id
            else:
                yield from self._encode_pretoken(text[start:end])

    def encode(self, text: str) -> list[int]:
        """将完整字符串编码为整数 ID 列表，原样保留空白和换行。"""
        return list(self._iter_ids(text))

    def _stable_prefix_end(self, text: str) -> int:
        """找出不会因追加文本而改变分词结果的前缀。

        末尾单词可能继续增长，单引号可能变成缩写，尾部空白也可能重新分组，
        因此保留最后两个预分词片段。特殊 token 还可能被输入边界截断，
        或者当前已匹配的短特殊 token 继续增长为更长的特殊 token。
        """
        partial_start = len(text)
        for special in self.special_tokens:
            for length in range(min(len(text), len(special) - 1), 0, -1):
                if text.endswith(special[:length]):
                    partial_start = min(partial_start, len(text) - length)
                    break
        last_starts: deque[int] = deque(maxlen=2)
        boundary = partial_start
        for start, end, _ in self._iter_pieces(text):
            last_starts.append(start)
            # 不能在普通预分词单元中间输出，否则部分特殊 token 匹配失败时，
            # 前面的普通文本可能需要与尚未输出的文本重新合并。
            if start <= partial_start < end:
                boundary = start
        return min(boundary, last_starts[0]) if last_starts else 0

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """惰性编码拼接后的文本，支持单词和特殊 token 跨越输入片段。

        不把整个 iterable 拼接成一个字符串，只保留末尾尚未确定的片段。
        内存取决于输入块、未完成的预分词单元以及固定大小的缓存。
        如果一个预分词单元无限增长而没有边界，末尾缓冲区也会随之增长。
        """
        pending = ""
        for chunk in iterable:
            if not isinstance(chunk, str):
                raise TypeError("encode_iterable 的每个元素必须是字符串")
            if not chunk:
                continue
            pending += chunk
            end = self._stable_prefix_end(pending)
            if end:
                yield from self._iter_ids(pending[:end])
                pending = pending[end:]
        yield from self._iter_ids(pending)

    def decode(self, ids: Iterable[int]) -> str:
        """先拼接全部 token 字节，再解码；非法 UTF-8 替换为 U+FFFD。"""
        return b"".join(self.vocab[token_id] for token_id in ids).decode("utf-8", errors="replace")


def _main() -> None:
    """加载已有训练产物，演示编码、token 字节和往返还原。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab", type=Path, default=Path("output/bpe_sample/vocab.json"), help="训练输出的词表")
    parser.add_argument("--merges", type=Path, default=Path("output/bpe_sample/merges.json"), help="训练输出的合并规则")
    parser.add_argument("--text", default="Hello, world!", help="需要编码的文本")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--special-token", action="append", help="可重复传入特殊 token")
    group.add_argument("--no-special-tokens", action="store_true", help="不识别特殊 token")
    args = parser.parse_args()
    special_tokens = [] if args.no_special_tokens else (args.special_token or ["<|endoftext|>"])
    tokenizer = Tokenizer.from_files(args.vocab, args.merges, special_tokens)
    ids = tokenizer.encode(args.text)
    # 使用字节表示展示结果，即使终端不支持 emoji 也能正常输出。
    print("Token IDs:", ids)
    print("Token bytes:", [tokenizer.vocab[token_id] for token_id in ids])
    print("Round-trip:", tokenizer.decode(ids) == args.text)


if __name__ == "__main__":
    _main()
