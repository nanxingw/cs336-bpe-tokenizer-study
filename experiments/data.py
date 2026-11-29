"""流式读取文档、固定种子抽样，以及无损导出 NumPy token 数组。"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import struct
import urllib.request
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import numpy as np

from cs336_basics.tokenizer import Tokenizer

DOCUMENT_SEPARATOR = "<|endoftext|>"


def write_json(path: Path, data: dict | list) -> None:
    """先写临时文件，再替换目标，避免中断后留下看似完整的 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_identity(path: Path) -> dict:
    """记录本地输入身份；大语料不在每次恢复运行时重新计算整文件哈希。"""
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def sha256_file(path: Path) -> str:
    """用于较小的代码与模型文件；内存占用不随文件大小增长。"""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_chunks(path: Path, preserve_newlines: bool = True, chunk_chars: int = 65536) -> Iterator[str]:
    """固定大小读取 UTF-8 文本，换行规则与训练配置保持一致。"""
    with path.open(encoding="utf-8", newline="" if preserve_newlines else None) as source:
        while chunk := source.read(chunk_chars):
            yield chunk


def iter_documents(path: Path, preserve_newlines: bool = True, chunk_chars: int = 65536) -> Iterator[str]:
    """按文档分隔符切分，保留正文空白；分隔符本身不计入抽样正文。"""
    pending = ""
    for chunk in text_chunks(path, preserve_newlines, chunk_chars):
        pending += chunk
        while (end := pending.find(DOCUMENT_SEPARATOR)) >= 0:
            document = pending[:end]
            pending = pending[end + len(DOCUMENT_SEPARATOR):]
            if document.strip():
                yield document
    if pending.strip():
        yield pending


def sample_documents(path: Path, count: int, seed: int, preserve_newlines: bool = True) -> dict:
    """使用蓄水池抽样；遍历整个文件，但只保存所选文档。"""
    if count < 1:
        raise ValueError("抽样篇数必须为正数")
    rng = random.Random(seed)
    selected = []
    total = 0
    for index, text in enumerate(iter_documents(path, preserve_newlines)):
        total = index + 1
        if len(selected) < count:
            selected.append((index, text))
        else:
            slot = rng.randrange(total)
            if slot < count:
                selected[slot] = (index, text)
    if total < count:
        raise ValueError(f"{path} 只有 {total} 篇非空文档，无法无放回抽样 {count} 篇")
    documents = []
    for index, text in sorted(selected):
        raw = text.encode("utf-8")
        documents.append({"index": index, "text": text, "utf8_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    return {"source": file_identity(path), "seed": seed, "total_documents": total, "documents": documents}


def _write_npy_header(target, token_count: int) -> None:
    """预留固定 256 字节的 NPY 2.0 文件头，结束时原位填写最终长度。

    这样只需写入一次 token 数据，不需要先数 token，也不需要临时复制整份数组。
    NPY 2.0：8 字节魔数与版本、4 字节小端头长度、244 字节字典与填充。
    """
    description = repr({"descr": "<u2", "fortran_order": False, "shape": (token_count,)})
    body = description.encode("ascii")
    if len(body) + 1 > 244:
        raise ValueError("NumPy 文件头超过预留空间")
    target.seek(0)
    target.write(np.lib.format.magic(2, 0))
    target.write(struct.pack("<I", 244))
    target.write(body + b" " * (243 - len(body)) + b"\n")


def encode_to_numpy(
    tokenizer: Tokenizer,
    source: Path,
    destination: Path,
    preserve_newlines: bool = True,
    batch_tokens: int = 65536,
) -> dict:
    """按批次写入标准一维 uint16 NPY，可用 np.load(..., mmap_mode='r') 加载。"""
    if batch_tokens < 1:
        raise ValueError("写入批次必须为正数")
    maximum = max(tokenizer.vocab, default=0)
    if maximum > np.iinfo(np.uint16).max:
        raise ValueError(f"最大 token ID {maximum} 超过 uint16 上限 65535")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    text_bytes = 0

    def chunks():
        nonlocal text_bytes
        for chunk in text_chunks(source, preserve_newlines):
            text_bytes += len(chunk.encode("utf-8"))
            yield chunk

    ids = tokenizer.encode_iterable(chunks())
    count = 0
    digest = hashlib.sha256()
    with partial.open("wb") as target:
        _write_npy_header(target, 0)
        while True:
            batch = np.fromiter(islice(ids, batch_tokens), dtype="<u2")
            if not batch.size:
                break
            raw = batch.tobytes()
            target.write(raw)
            digest.update(raw)
            count += batch.size
        _write_npy_header(target, count)
    partial.replace(destination)
    return {
        "path": str(destination.resolve()), "dtype": "uint16", "byte_order": "little",
        "shape": [count], "token_count": count, "max_vocab_id": maximum,
        "text_utf8_bytes": text_bytes, "file_bytes": destination.stat().st_size,
        "token_data_sha256": digest.hexdigest(),
    }


def download_dataset(url: str, destination: Path, force: bool = False) -> dict:
    """显式执行 download 命令时才下载；gzip 响应边下载边解压。"""
    if destination.exists() and not force:
        return {"status": "existing", "source_url": url, **file_identity(destination)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "cs336-self-study-experiments"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as target:
        source = gzip.GzipFile(fileobj=response) if url.endswith(".gz") else response
        try:
            while block := source.read(1024 * 1024):
                target.write(block)
                digest.update(block)
        finally:
            if source is not response:
                source.close()
    os.replace(partial, destination)
    return {"status": "downloaded", "source_url": url, "sha256": digest.hexdigest(), **file_identity(destination)}
