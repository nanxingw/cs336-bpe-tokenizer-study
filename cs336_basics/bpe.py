"""字节级 BPE 训练，以及用于运行和分析实验的命令行入口。

建议按以下顺序阅读：train_bpe → _pretokenize_and_count → _learn_merges。
"""
from __future__ import annotations

import argparse
import cProfile
import codecs
import heapq
import io
import json
import os
import pstats
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import psutil
import regex

type Pair = tuple[bytes, bytes]
type PretokenCounts = Counter[tuple[bytes, ...]]

# Python 内置的 re 不支持正则表达式中的 Unicode 属性，例如 \p{L}。
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PRETOKEN_PATTERN = regex.compile(PAT)
BYTE_VALUES = tuple(bytes([i]) for i in range(256))
# 工作进程只按此大小读取原始字节，不再把整个分区载入内存。
READ_CHUNK_BYTES = 8 * 1024 * 1024


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    *,
    num_workers: int = 1,
    preserve_newlines: bool = False,
    stats: dict | None = None,
) -> tuple[dict[int, bytes], list[Pair]]:
    """训练 BPE，返回“token ID → 字节串”的词表及按学习顺序排列的合并规则。

    vocab_size 包含 256 个初始字节和去重后的特殊 token。
    如果传入 stats 字典，会向其中写入训练耗时和语料统计信息。
    当单一文档分隔符允许正确分块时，num_workers 可用于并行预分词。
    默认遵循 Python 文本读取的换行规则，将 CRLF/CR 统一为 LF，
    使 Windows 与 Linux 下的文本实验结果一致。
    如果需要保留原始换行字节，可设置 preserve_newlines=True。
    """
    started = time.perf_counter()
    if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size <= 0:
        raise ValueError("vocab_size must be a positive integer")
    if not isinstance(num_workers, int) or isinstance(num_workers, bool) or num_workers < 1:
        raise ValueError("num_workers must be a positive integer")
    if any(not isinstance(token, str) or not token for token in special_tokens):
        raise ValueError("special_tokens must contain non-empty strings")
    special_tokens = list(dict.fromkeys(special_tokens))
    vocab = dict(enumerate(BYTE_VALUES))
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")
    if vocab_size < len(vocab):
        raise ValueError(f"vocab_size must be at least {len(vocab)} for the initial vocabulary")

    path = Path(input_path)
    size = path.stat().st_size
    boundaries = [0, size]
    # 多个特殊 token 可能互相重叠，需要不同的边界判定方式。
    # 因此，多个分隔符或没有分隔符时采用串行读取，避免错误切分。
    if num_workers > 1 and len(special_tokens) == 1:
        marker = special_tokens[0].encode("utf-8")
        # 例如 'aaa' 这样的分隔符可能与自身重叠，分块起点会产生歧义。
        safe_marker = not any(marker[:i] == marker[-i:] for i in range(1, len(marker)))
        if safe_marker and (preserve_newlines or b"\r" not in marker):
            boundaries = _find_chunk_boundaries(path, num_workers, marker)
    jobs = [
        (str(path), start, end, special_tokens, preserve_newlines)
        for start, end in zip(boundaries, boundaries[1:])
    ]
    if len(jobs) > 1:
        pretoken_counts: PretokenCounts = Counter()
        with ProcessPoolExecutor(max_workers=min(num_workers, len(jobs))) as pool:
            for counts in pool.map(_count_file_chunk, jobs):
                pretoken_counts.update(counts)
    else:
        pretoken_counts = _count_file_chunk(jobs[0])
    pretokenized = time.perf_counter()
    unique_pretokens = len(pretoken_counts)
    total_pretokens = sum(pretoken_counts.values())

    merges = _learn_merges(pretoken_counts, vocab, vocab_size)
    finished = time.perf_counter()
    if stats is not None:
        stats.update(
            input_bytes=size,
            pretoken_count=total_pretokens,
            unique_pretokens=unique_pretokens,
            requested_workers=num_workers,
            effective_workers=min(num_workers, len(jobs)),
            read_chunk_bytes=READ_CHUNK_BYTES,
            newline_mode="preserved" if preserve_newlines else "universal (CRLF/CR -> LF)",
            pretokenization_seconds=pretokenized - started,
            merge_seconds=finished - pretokenized,
            training_seconds=finished - started,
            requested_vocab_size=vocab_size,
            actual_vocab_size=len(vocab),
            merge_count=len(merges),
            most_common_pretokens=[
                {
                    "hex": b"".join(tokens).hex(),
                    "preview": b"".join(tokens).decode("utf-8"),
                    "count": count,
                }
                for tokens, count in pretoken_counts.most_common(20)
            ],
        )
    return vocab, merges


def _pretokenize_and_count(text: str, special_tokens: list[str]) -> PretokenCounts:
    """以特殊 token 为不可跨越的边界，应用 PAT，并统计预分词字节序列。

    先统计字符串，使重复的预分词单元只需要进行一次 UTF-8 编码。
    特殊 token 自身不参与统计。保留空格和标点，不对文本或匹配结果调用 strip。
    """
    counts: Counter[str] = Counter()
    _count_pretoken_strings(text, counts, _special_pattern(special_tokens))
    return _byte_pretoken_counts(counts)


def _special_pattern(special_tokens: list[str]):
    """优先匹配较长的特殊 token，避免它们被当作普通文本计数。"""
    return (
        regex.compile("|".join(regex.escape(s) for s in sorted(special_tokens, key=len, reverse=True)))
        if special_tokens else None
    )


def _count_pretoken_strings(text: str, counts: Counter[str], special_pattern, limit: int | None = None) -> None:
    """将确定不会再变化的文本前缀累加到同一份频次表。"""
    limit = len(text) if limit is None else limit
    # 必须在完整缓冲区上匹配，再筛选已稳定的片段；提前截断字符串会改变空白的前瞻结果。
    if special_pattern is not None:
        start = 0
        for match in special_pattern.finditer(text):
            counts.update(
                m.group() for m in PRETOKEN_PATTERN.finditer(text, start, match.start()) if m.end() <= limit
            )
            start = match.end()
        counts.update(m.group() for m in PRETOKEN_PATTERN.finditer(text, start) if m.end() <= limit)
    else:
        counts.update(m.group() for m in PRETOKEN_PATTERN.finditer(text) if m.end() <= limit)


def _byte_pretoken_counts(counts: Counter[str]) -> PretokenCounts:
    """每种不同片段只编码一次，保持后续 BPE 的输入格式不变。"""
    return Counter({
        tuple(BYTE_VALUES[b] for b in token.encode("utf-8")): count
        for token, count in counts.items()
    })


def _stable_count_prefix(text: str, special_tokens: list[str], special_pattern) -> int:
    """保留末尾两个片段及特殊 token 的未完成前缀。

    末尾的空白、缩写和单词可能被后续输入改变，不能按任意字节边界独立计数。
    极长且尚未结束的单个片段仍可能让缓冲区增长，这属于精确分词的必要状态。
    """
    partial_start = len(text)
    for special in special_tokens:
        for length in range(min(len(text), len(special) - 1), 0, -1):
            if text.endswith(special[:length]):
                partial_start = min(partial_start, len(text) - length)
                break
    # 如果未完成前缀随后变成特殊 token，前面的空白会成为片段末尾，
    # 此时正则的空白前瞻可能重新分组，必须把整段相邻空白一起保留。
    if partial_start < len(text):
        while partial_start > 0 and text[partial_start - 1].isspace():
            partial_start -= 1
    last_starts: deque[int] = deque(maxlen=2)
    boundary = partial_start

    def remember(start: int, end: int) -> None:
        nonlocal boundary
        last_starts.append(start)
        if start <= partial_start < end:
            boundary = start

    start = 0
    if special_pattern is not None:
        for special in special_pattern.finditer(text):
            for match in PRETOKEN_PATTERN.finditer(text, start, special.start()):
                remember(match.start(), match.end())
            remember(special.start(), special.end())
            start = special.end()
    for match in PRETOKEN_PATTERN.finditer(text, start):
        remember(match.start(), match.end())
    return min(boundary, last_starts[0]) if last_starts else 0


def _count_file_chunk(job: tuple[str, int, int, list[str], bool]) -> PretokenCounts:
    """流式处理一个进程的分区，避免同时保留数 GB 的字节串和 Unicode 字符串。"""
    path, start, end, special_tokens, preserve_newlines = job
    special_pattern = _special_pattern(special_tokens)
    # 增量解码器保留跨读取边界的 UTF-8 字节；换行解码器也正确处理被切开的 CRLF。
    decoder = io.IncrementalNewlineDecoder(
        codecs.getincrementaldecoder("utf-8")(), translate=not preserve_newlines
    )
    counts: Counter[str] = Counter()
    pending = ""
    marker = special_tokens[0] if len(special_tokens) == 1 else None
    safe_marker = marker is not None and not any(
        marker[:i] == marker[-i:] for i in range(1, len(marker))
    )
    with open(path, "rb") as file:
        file.seek(start)
        remaining = end - start
        while remaining:
            raw = file.read(min(READ_CHUNK_BYTES, remaining))
            if not raw:
                raise EOFError("训练期间输入被截断，无法读取完整分区")
            remaining -= len(raw)
            pending += decoder.decode(raw)
            # 文档分隔符是天然安全边界，优先使用，避免对相同文本做两遍正则匹配。
            marker_end = pending.rfind(marker) if safe_marker else -1
            if marker_end >= 0:
                stable_end = marker_end + len(marker)
            else:
                stable_end = _stable_count_prefix(pending, special_tokens, special_pattern)
            if stable_end:
                _count_pretoken_strings(pending, counts, special_pattern, stable_end)
                pending = pending[stable_end:]
            # 不让上一轮的原始字节一直存活到下一次读取结束。
            del raw
    pending += decoder.decode(b"", final=True)
    _count_pretoken_strings(pending, counts, special_pattern)
    return _byte_pretoken_counts(counts)


def _find_chunk_boundaries(path: Path, num_chunks: int, marker: bytes) -> list[int]:
    """从近似偏移向后寻找文档起点，并处理分隔符跨越读取缓冲区边界的情况。"""
    size = path.stat().st_size
    boundaries = {0, size}
    with path.open("rb") as file:
        for i in range(1, num_chunks):
            position = size * i // num_chunks
            file.seek(position)
            tail = b""
            while block := file.read(65536):
                data = tail + block
                index = data.find(marker)
                if index >= 0:
                    boundaries.add(position - len(tail) + index)
                    break
                # 保留缓冲区尾部，以便下一轮识别跨越读取边界的完整分隔符。
                tail = data[-(len(marker) - 1):] if len(marker) > 1 else b""
                position += len(block)
    ordered = sorted(boundaries)
    return ordered if len(ordered) > 1 else [0, size]


class _PairCandidate:
    """反转比较顺序，使 heapq 优先弹出频率最高、字典序最大的字节对。"""

    __slots__ = ("count", "pair")

    def __init__(self, count: int, pair: Pair):
        self.count = count
        self.pair = pair

    def __lt__(self, other: _PairCandidate) -> bool:
        if self.count != other.count:
            return self.count > other.count
        return self.pair > other.pair


def _merge_word(tokens: tuple[bytes, ...], pair: Pair) -> tuple[bytes, ...]:
    """从左向右扫描，将相邻对的不重叠出现位置替换为合并后的 token。"""
    result = []
    i = 0
    merged = pair[0] + pair[1]
    while i < len(tokens):
        if i + 1 < len(tokens) and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
            result.append(merged)
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return tuple(result)


def _learn_merges(pretoken_counts: PretokenCounts, vocab: dict[int, bytes], vocab_size: int) -> list[Pair]:
    """增量维护相邻对的计数，以及每个相邻对出现在哪些预分词单元中。

    每轮只重新处理包含选中相邻对的预分词单元。
    堆中保存计数的固定快照；弹出时忽略已经过期的条目。
    出现频率相同时，按讲义要求选择字典序最大的相邻对。
    """
    words = list(pretoken_counts)
    frequencies = list(pretoken_counts.values())
    pair_counts: Counter[Pair] = Counter()
    pair_words: dict[Pair, set[int]] = defaultdict(set)
    # 同一单元内部可能多次出现相邻对，还需要乘以该单元在语料中的出现次数。
    for word_id, (tokens, frequency) in enumerate(zip(words, frequencies)):
        for pair, occurrences in Counter(zip(tokens, tokens[1:])).items():
            pair_counts[pair] += frequency * occurrences
            pair_words[pair].add(word_id)
    heap = [_PairCandidate(count, pair) for pair, count in pair_counts.items()]
    heapq.heapify(heap)
    merges: list[Pair] = []

    while len(vocab) < vocab_size and heap:
        candidate = heapq.heappop(heap)
        pair = candidate.pair
        # 堆允许保留旧计数，只有与当前真实计数一致的条目才参与本轮合并。
        if pair_counts.get(pair, 0) != candidate.count:
            continue
        merges.append(pair)
        vocab[len(vocab)] = pair[0] + pair[1]
        changed_pairs: set[Pair] = set()

        # 只访问包含选中相邻对的单元，不扫描整个词频表。
        for word_id in list(pair_words[pair]):
            old_tokens = words[word_id]
            new_tokens = _merge_word(old_tokens, pair)
            old_pairs = Counter(zip(old_tokens, old_tokens[1:]))
            new_pairs = Counter(zip(new_tokens, new_tokens[1:]))
            words[word_id] = new_tokens
            frequency = frequencies[word_id]
            # 比较合并前后的局部计数，按差值更新全局频率与倒排索引。
            for affected in old_pairs.keys() | new_pairs.keys():
                delta = new_pairs[affected] - old_pairs[affected]
                if delta:
                    pair_counts[affected] += delta * frequency
                    if pair_counts[affected] == 0:
                        del pair_counts[affected]
                    changed_pairs.add(affected)
                if affected not in new_pairs:
                    pair_words[affected].discard(word_id)
                    if not pair_words[affected]:
                        del pair_words[affected]
                elif affected not in old_pairs:
                    pair_words[affected].add(word_id)

        for affected in changed_pairs:
            if count := pair_counts.get(affected, 0):
                heapq.heappush(heap, _PairCandidate(count, affected))
        # 旧条目过多时重建堆，限制长时间训练时堆占用的内存。
        if len(heap) > 4 * len(pair_counts) + 1024:
            heap = [_PairCandidate(count, pair) for pair, count in pair_counts.items()]
            heapq.heapify(heap)
    return merges


class _MemorySampler:
    """采样父进程和子进程的 RSS 之和，用于估算运行期间的内存峰值。"""

    def __init__(self, *, background: bool = True):
        self.peak_bytes = 0
        self._background = background
        self._stop = threading.Event()
        self._process = psutil.Process()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        total = 0
        try:
            processes = [self._process, *self._process.children(recursive=True)]
        except psutil.Error:
            processes = [self._process]
        for process in processes:
            try:
                total += process.memory_info().rss
            except psutil.Error:
                pass
        self.peak_bytes = max(self.peak_bytes, total)

    def _run(self):
        while not self._stop.wait(0.05):
            self._sample()

    def __enter__(self):
        self._sample()
        if self._background:
            self._thread.start()
        return self

    def __exit__(self, *args):
        if self._background:
            self._stop.set()
            self._thread.join()
        self._sample()


def _save_results(output_dir: Path, vocab: dict[int, bytes], merges: list[Pair], stats: dict) -> None:
    """用十六进制无损保存字节，包括无法单独解码为合法 UTF-8 的 token。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "vocab.json": {str(token_id): token.hex() for token_id, token in vocab.items()},
        "merges.json": [[left.hex(), right.hex()] for left, right in merges],
        "stats.json": stats,
    }
    for name, data in artifacts.items():
        (output_dir / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["id\tbyte_length\tbytes_repr\tutf8_preview"]
    for token_id, token in vocab.items():
        preview = token.decode("utf-8", errors="backslashreplace")
        lines.append(f"{token_id}\t{len(token)}\t{token!r}\t{preview!r}")
    (output_dir / "vocab.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = ["rank\tleft\tright\tmerged"]
    lines.extend(f"{rank}\t{left!r}\t{right!r}\t{left + right!r}" for rank, (left, right) in enumerate(merges))
    (output_dir / "merges.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path", type=Path, help="UTF-8 training corpus")
    parser.add_argument("--vocab-size", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--preserve-newlines", action="store_true", help="Keep raw CRLF/CR instead of normalizing to LF")
    special_group = parser.add_mutually_exclusive_group()
    special_group.add_argument("--special-token", action="append", help="Repeat for multiple strings")
    special_group.add_argument("--no-special-tokens", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("output/bpe_sample"))
    parser.add_argument("--profile", action="store_true", help="Save cProfile data and a readable report")
    args = parser.parse_args()
    special_tokens = [] if args.no_special_tokens else (args.special_token or ["<|endoftext|>"])
    stats = {
        "input_path": str(args.input_path.resolve()),
        "special_tokens": special_tokens,
        "profiled": args.profile,
    }
    profiler = cProfile.Profile() if args.profile else None
    # 剖析时关闭后台采样线程，避免某些 Python 运行时的多线程事件干扰 cProfile 调用树。
    with _MemorySampler(background=not args.profile) as memory:
        if profiler:
            profiler.enable()
        try:
            vocab, merges = train_bpe(
                args.input_path,
                args.vocab_size,
                special_tokens,
                num_workers=args.workers,
                preserve_newlines=args.preserve_newlines,
                stats=stats,
            )
        finally:
            if profiler:
                profiler.disable()
    stats["peak_sampled_rss_bytes"] = memory.peak_bytes
    stats["memory_note"] = (
        "RSS sampled only before/after training; background sampling is disabled while profiling."
        if args.profile
        else "Approximate peak summed RSS of parent and children, sampled every 50 ms."
    )
    stats["profile_note"] = (
        "cProfile covers the parent process only; use --workers 1 to inspect pre-tokenization."
        if args.profile else None
    )
    special_bytes = {s.encode("utf-8") for s in special_tokens}
    longest = sorted(
        ((token_id, token) for token_id, token in vocab.items() if token not in special_bytes),
        key=lambda item: (-len(item[1]), item[0]),
    )[:10]
    stats["longest_tokens"] = [
        {
            "id": token_id,
            "byte_length": len(token),
            "hex": token.hex(),
            "preview": token.decode("utf-8", "backslashreplace"),
        }
        for token_id, token in longest
    ]
    _save_results(args.output_dir, vocab, merges, stats)
    if profiler:
        profiler.dump_stats(str(args.output_dir / "profile.prof"))
        report = io.StringIO()
        pstats.Stats(profiler, stream=report).strip_dirs().sort_stats("cumulative").print_stats(40)
        (args.output_dir / "profile.txt").write_text(report.getvalue(), encoding="utf-8")
    print(f"Input: {stats['input_bytes']:,} bytes; {stats['pretoken_count']:,} pre-tokens")
    print(f"Unique pre-tokens: {stats['unique_pretokens']:,}; workers: {stats['effective_workers']}")
    print(f"Vocabulary: {len(vocab)}; merges: {len(merges)}")
    print(f"Pre-tokenization: {stats['pretokenization_seconds']:.3f}s")
    print(f"Merge learning: {stats['merge_seconds']:.3f}s; total: {stats['training_seconds']:.3f}s")
    memory_label = "RSS sampled before/after training" if args.profile else "Approximate peak summed RSS"
    print(f"{memory_label}: {memory.peak_bytes / 1024**2:.1f} MiB")
    print(f"Longest learned token: {longest[0][1]!r}" if longest else "No ordinary tokens.")
    print(f"Results: {args.output_dir.resolve()}")
    if args.profile:
        print("Profiling was enabled; use an unprofiled run for baseline timing.")


if __name__ == "__main__":
    _main()
