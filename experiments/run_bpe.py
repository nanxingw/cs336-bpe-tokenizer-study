"""统一运行作业 2.5 与 2.7：训练、剖析、评估、语料编码和报告。"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import platform
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path

import numpy as np

from cs336_basics.tokenizer import Tokenizer
from experiments.data import (
    DOCUMENT_SEPARATOR,
    download_dataset,
    encode_to_numpy,
    file_identity,
    iter_documents,
    sample_documents,
    sha256_file,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET_NAMES = ("tinystories", "openwebtext")


def read_json(path: Path) -> dict:
    """读取本地实验记录。"""
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(path: Path, root: Path = ROOT) -> dict:
    """配置中的相对路径统一相对于项目根目录，而不是启动命令时的目录。"""
    config = read_json(path)
    if config.get("mode") not in {"formal", "smoke"}:
        raise ValueError("配置 mode 必须是 formal 或 smoke")
    if set(config["datasets"]) != set(DATASET_NAMES):
        raise ValueError("配置必须包含 tinystories 和 openwebtext 两个数据集")
    for key in ("workers", "sample_documents", "benchmark_repeats", "profile_documents"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} 必须为正整数")
    if config["mode"] == "formal":
        targets = {"tinystories": 10000, "openwebtext": 32000}
        if any(config["datasets"][name]["vocab_size"] != target for name, target in targets.items()):
            raise ValueError("正式配置的两个词表上限必须分别为 10000 和 32000")
        if config["sample_documents"] != 10:
            raise ValueError("正式实验要求每份语料抽取 10 篇文档")
    config["_root"] = root.resolve()
    config["_config_path"] = path.resolve()
    return config


def resolve(config: dict, path: str) -> Path:
    """绝对路径可直接使用，相对路径统一定位到项目目录。"""
    return (config["_root"] / path).resolve()


def output_root(config: dict) -> Path:
    return resolve(config, config["output_dir"])


def source_path(config: dict, name: str, split: str) -> Path:
    return resolve(config, config["datasets"][name][split])


def model_dir(config: dict, name: str) -> Path:
    return output_root(config) / "models" / name


def _snapshot(config: dict) -> dict:
    return {key: value for key, value in config.items() if not key.startswith("_")}


def initialize_run(config: dict) -> None:
    """保存配置与环境；已有运行的关键配置不允许被悄悄覆盖。"""
    output = output_root(config)
    output.mkdir(parents=True, exist_ok=True)
    snapshot = _snapshot(config)
    path = output / "config.json"
    if path.exists() and read_json(path) != snapshot:
        raise ValueError(f"{output} 已用于另一份配置，请更换 output_dir")
    write_json(path, snapshot)
    versions = {}
    for package in ("numpy", "regex", "psutil"):
        versions[package] = importlib.metadata.version(package)
    if not (output / "environment.json").exists():
        write_json(output / "environment.json", {
            "created_utc": datetime.now(UTC).isoformat(), "python": sys.version,
            "platform": platform.platform(), "processor": platform.processor(), "packages": versions,
        })


def prepare_smoke_inputs(config: dict) -> None:
    """从现有测试素材生成小语料；占位 OpenWebText 只用于检查流程。"""
    if config["mode"] != "smoke":
        raise ValueError("不能向正式配置写入样本占位数据")
    tiny = list(islice(iter_documents(ROOT / "tests/fixtures/tinystories_sample_5M.txt"), 48))
    with (ROOT / "tests/fixtures/corpus.en").open(encoding="utf-8") as source:
        proxy = list(islice((line for line in source if line.strip()), 48))
    for name, documents in zip(DATASET_NAMES, (tiny, proxy)):
        if len(documents) < 48:
            raise ValueError("流程测试素材不足 48 篇")
        for split, selected in (("train", documents[:32]), ("valid", documents[32:])):
            path = source_path(config, name, split)
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((DOCUMENT_SEPARATOR.join(selected) + DOCUMENT_SEPARATOR).encode("utf-8"))


def check_inputs(config: dict, names=DATASET_NAMES, splits=("train", "valid")) -> list[str]:
    """检查实际文件，不把测试样本自动替换成正式输入。"""
    missing = []
    for name in names:
        for split in splits:
            path = source_path(config, name, split)
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(str(path))
            elif config["mode"] == "formal" and path.is_relative_to(ROOT / "tests/fixtures"):
                raise ValueError("正式配置不能直接使用课程测试样本")
    return missing


def require_inputs(config: dict, names=DATASET_NAMES, splits=("train", "valid")) -> None:
    if missing := check_inputs(config, names, splits):
        raise FileNotFoundError("缺少数据文件：\n" + "\n".join(missing) + "\n请先下载数据或修改配置路径。")


def model_signature(config: dict, name: str) -> dict:
    directory = model_dir(config, name)
    receipt = read_json(directory / "train_run.json")
    if receipt.get("status") != "complete":
        raise ValueError(f"{name} 的训练尚未成功完成")
    if receipt["signature"]["training_code_sha256"] != sha256_file(ROOT / "cs336_basics/bpe.py"):
        raise ValueError(f"{name} 的训练代码已变化，请重新训练或使用对应版本的代码")
    signature = {filename: sha256_file(directory / filename) for filename in ("vocab.json", "merges.json")}
    if signature != receipt.get("model_sha256"):
        raise ValueError(f"{name} 的词表或合并文件与训练记录不一致，请重新训练")
    return signature


def load_tokenizer(config: dict, name: str) -> Tokenizer:
    model_signature(config, name)
    directory = model_dir(config, name)
    return Tokenizer.from_files(directory / "vocab.json", directory / "merges.json", [DOCUMENT_SEPARATOR])


def _run_training(config: dict, name: str, directory: Path, source: Path, *, profile: bool = False) -> None:
    """在独立进程中复用训练入口，避免两次训练的内存峰值互相混淆。"""
    command = [
        sys.executable, "-X", "utf8", "-m", "cs336_basics.bpe", str(source),
        "--vocab-size", str(config["datasets"][name]["vocab_size"]),
        "--workers", "1" if profile else str(config["workers"]),
        "--output-dir", str(directory),
    ]
    if config["preserve_newlines"]:
        command.append("--preserve-newlines")
    if profile:
        command.append("--profile")
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / "train.log"
    with log_path.open("w", encoding="utf-8") as log:
        log.write("命令参数：" + json.dumps(command, ensure_ascii=False) + "\n")
        log.flush()
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def train(config: dict, names=DATASET_NAMES, force: bool = False) -> None:
    """2.5：分别训练两套词表，保存耗时、内存、最长 token 和恢复运行信息。"""
    require_inputs(config, names, ("train",))
    for name in names:
        source = source_path(config, name, "train")
        directory = model_dir(config, name)
        signature = {
            "source": file_identity(source), "vocab_size": config["datasets"][name]["vocab_size"],
            "workers": config["workers"], "preserve_newlines": config["preserve_newlines"],
            "training_code_sha256": sha256_file(ROOT / "cs336_basics/bpe.py"),
        }
        receipt_path = directory / "train_run.json"
        if receipt_path.exists() and not force:
            receipt = read_json(receipt_path)
            if receipt.get("status") == "complete":
                if receipt["signature"] != signature:
                    raise ValueError(f"{name} 的训练输入或代码已变化；请使用 --force 或新的输出目录")
                model_signature(config, name)
                print(f"复用已完成的训练：{name}", flush=True)
                continue
        receipt = {"status": "running", "mode": config["mode"], "signature": signature}
        write_json(receipt_path, receipt)
        print(f"训练 {name}，词表上限 {signature['vocab_size']}，日志：{directory / 'train.log'}", flush=True)
        try:
            _run_training(config, name, directory, source)
            stats = read_json(directory / "stats.json")
            tokenizer = Tokenizer.from_files(directory / "vocab.json", directory / "merges.json", [DOCUMENT_SEPARATOR])
            if len(tokenizer.vocab) != stats["actual_vocab_size"] or file_identity(source) != signature["source"]:
                raise ValueError("训练期间输入发生变化，或输出词表与统计信息不一致")
            hashes = {filename: sha256_file(directory / filename) for filename in ("vocab.json", "merges.json")}
            receipt.update(status="complete", stats=stats, model_sha256=hashes, completed_utc=datetime.now(UTC).isoformat())
        except Exception as exc:
            receipt.update(status="failed", error=str(exc))
            write_json(receipt_path, receipt)
            raise
        write_json(receipt_path, receipt)


def profile_training(config: dict, names=DATASET_NAMES, force: bool = False, full: bool = False) -> None:
    """2.5：默认剖析前 N 篇训练文档；显式指定 --profile-full 才重跑完整语料。"""
    require_inputs(config, names, ("train",))
    for name in names:
        directory = model_dir(config, name) / "profile"
        source = source_path(config, name, "train")
        scope = {"full_corpus": full, "document_limit": None if full else config["profile_documents"]}
        signature = {"source": file_identity(source), "scope": scope,
                     "vocab_size": config["datasets"][name]["vocab_size"],
                     "preserve_newlines": config["preserve_newlines"],
                     "code_sha256": sha256_file(ROOT / "cs336_basics/bpe.py")}
        receipt_path = directory / "profile_run.json"
        if receipt_path.exists() and not force:
            old = read_json(receipt_path)
            if old.get("status") == "complete" and old.get("signature") == signature:
                print(f"复用剖析结果：{name}", flush=True)
                continue
        if full:
            profile_input = source
            actual_documents = None
        else:
            directory.mkdir(parents=True, exist_ok=True)
            profile_input = directory / "profile_input.txt"
            actual_documents = 0
            with profile_input.open("w", encoding="utf-8", newline="") as target:
                for document in islice(iter_documents(source, config["preserve_newlines"]), config["profile_documents"]):
                    target.write(document + DOCUMENT_SEPARATOR)
                    actual_documents += 1
        write_json(receipt_path, {"status": "running", "signature": signature})
        print(f"剖析 {name}：{'完整语料' if full else str(actual_documents) + ' 篇文档'}", flush=True)
        try:
            _run_training(config, name, directory, profile_input, profile=True)
            write_json(receipt_path, {"status": "complete", "signature": signature,
                       "actual_documents": actual_documents, "stats": read_json(directory / "stats.json")})
        except Exception as exc:
            write_json(receipt_path, {"status": "failed", "signature": signature, "error": str(exc)})
            raise


def evaluate(config: dict) -> None:
    """2.7(a)(b)(c)：固定抽样，四组交叉评估，并估算 825 GB 的编码耗时。"""
    require_inputs(config, splits=("valid",))
    signatures = {name: model_signature(config, name) for name in DATASET_NAMES}
    directory = output_root(config) / "evaluation"
    samples = {}
    for name in DATASET_NAMES:
        sample = sample_documents(source_path(config, name, "valid"), config["sample_documents"],
                                  config["seed"], config["preserve_newlines"])
        write_json(directory / f"{name}_samples.json", sample)
        samples[name] = sample
    rows = []
    for tokenizer_name in DATASET_NAMES:
        for corpus_name in DATASET_NAMES:
            documents = samples[corpus_name]["documents"]
            total_bytes = sum(doc["utf8_bytes"] for doc in documents)
            seconds = []
            counts = None
            previews = []
            for repeat in range(config["benchmark_repeats"]):
                # 每次在计时前构造实例，模型加载不计入吞吐量，缓存从空开始。
                tokenizer = load_tokenizer(config, tokenizer_name)
                started = time.perf_counter()
                encoded = [tokenizer.encode(doc["text"]) for doc in documents]
                seconds.append(time.perf_counter() - started)
                current_counts = [len(ids) for ids in encoded]
                if counts is not None and current_counts != counts:
                    raise AssertionError("重复编码的 token 数不一致")
                counts = current_counts
                if repeat == 0:
                    for doc, ids in zip(documents, encoded):
                        if tokenizer.decode(ids) != doc["text"]:
                            raise AssertionError("编码解码未还原抽样正文")
                    previews = [repr(tokenizer.vocab[i]) for i in encoded[0][:40]]
            elapsed = statistics.median(seconds)
            token_count = sum(counts)
            throughput = total_bytes / elapsed
            rows.append({
                "tokenizer": tokenizer_name, "corpus": corpus_name, "documents": len(documents),
                "utf8_bytes": total_bytes, "tokens": token_count, "bytes_per_token": total_bytes / token_count,
                "median_seconds": elapsed, "repeat_seconds": seconds, "bytes_per_second": throughput,
                "pile_825GB_seconds": 825 * 10**9 / throughput, "first_document_token_preview": previews,
            })
            print(f"评估 {tokenizer_name} → {corpus_name}：{total_bytes / token_count:.3f} bytes/token", flush=True)
    result = {
        "mode": config["mode"], "model_signatures": signatures,
        "created_utc": datetime.now(UTC).isoformat(),
        "tokenizer_code_sha256": sha256_file(ROOT / "cs336_basics/tokenizer.py"),
        "sample_sources": {name: samples[name]["source"] for name in DATASET_NAMES},
        "seed": config["seed"], "sample_split": "valid", "exclude_document_separator": True,
        "timing_policy": "内存中正文的编码耗时中位数；每次空缓存；不含模型加载、解码和磁盘读取",
        "pile_size_bytes": 825 * 10**9, "rows": rows,
    }
    write_json(directory / "metrics.json", result)
    columns = ["tokenizer", "corpus", "documents", "utf8_bytes", "tokens", "bytes_per_token",
               "median_seconds", "bytes_per_second", "pile_825GB_seconds"]
    with (directory / "metrics.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def encode_corpora(config: dict, names=DATASET_NAMES, force: bool = False) -> None:
    """2.7(d)：分别保存两个语料的训练集和验证集，输出支持内存映射的数组。"""
    require_inputs(config, names)
    for name in names:
        signature = model_signature(config, name)
        for split in ("train", "valid"):
            source = source_path(config, name, split)
            destination = output_root(config) / "tokens" / f"{name}_{split}.npy"
            receipt_path = destination.with_suffix(".json")
            expected = {"source": file_identity(source), "model": signature,
                        "preserve_newlines": config["preserve_newlines"],
                        "export_code_sha256": sha256_file(ROOT / "experiments/data.py"),
                        "tokenizer_code_sha256": sha256_file(ROOT / "cs336_basics/tokenizer.py")}
            if receipt_path.exists() and destination.exists() and not force:
                old = read_json(receipt_path)
                if old.get("status") == "complete" and old.get("signature") == expected:
                    array = np.load(destination, mmap_mode="r")
                    if list(array.shape) == old["array"]["shape"] and array.dtype == np.dtype("uint16"):
                        del array
                        print(f"复用 token 数组：{name}/{split}", flush=True)
                        continue
                raise ValueError(f"{destination} 已存在但输入或输出身份不匹配，请使用 --force")
            write_json(receipt_path, {"status": "running", "signature": expected})
            print(f"编码 {name}/{split} → {destination}", flush=True)
            started = time.perf_counter()
            try:
                result = encode_to_numpy(load_tokenizer(config, name), source, destination, config["preserve_newlines"])
                if file_identity(source) != expected["source"]:
                    raise ValueError("编码期间输入文件发生变化，请重新运行")
                write_json(receipt_path, {"status": "complete", "signature": expected, "array": result,
                                         "elapsed_seconds": time.perf_counter() - started})
            except Exception as exc:
                write_json(receipt_path, {"status": "failed", "signature": expected, "error": str(exc)})
                raise


def main() -> int:
    """显式选择运行阶段；默认只检查，下载不会由其他命令隐式触发。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "download", "train", "profile", "evaluate", "encode", "report", "all", "smoke"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset", choices=[*DATASET_NAMES, "all"], default="all")
    parser.add_argument("--force", action="store_true", help="重新运行已完成的阶段")
    parser.add_argument("--profile-full", action="store_true", help="对完整训练语料单独重跑剖析")
    args = parser.parse_args()
    config_path = args.config or ROOT / "experiments/configs" / ("smoke.json" if args.action == "smoke" else "formal.json")
    try:
        config = load_config(config_path)
        names = DATASET_NAMES if args.dataset == "all" else (args.dataset,)
        if args.dataset != "all" and args.action in {"all", "smoke", "evaluate", "report"}:
            raise ValueError("该阶段同时使用两套模型，不支持 --dataset 选择单个数据集")
        if args.action == "check":
            missing = check_inputs(config, names)
            print(json.dumps({"mode": config["mode"], "output": str(output_root(config)), "missing": missing}, ensure_ascii=False, indent=2))
            return int(bool(missing))
        if args.action == "smoke" and config["mode"] != "smoke":
            raise ValueError("smoke 命令只能使用样本验证配置")
        if args.action in {"smoke", "all"} and config["mode"] == "smoke":
            prepare_smoke_inputs(config)
        initialize_run(config)
        if args.action == "download":
            if config["mode"] != "formal":
                raise ValueError("样本验证请使用 smoke 命令，不需要下载正式语料")
            for name in names:
                for split in ("train", "valid"):
                    print(f"下载 {name}/{split}", flush=True)
                    receipt = download_dataset(config["datasets"][name][f"{split}_url"], source_path(config, name, split), args.force)
                    write_json(output_root(config) / "downloads" / f"{name}_{split}.json", receipt)
        elif args.action in {"all", "smoke"}:
            require_inputs(config)
            train(config, force=args.force)
            profile_training(config, force=args.force, full=args.profile_full)
            evaluate(config)
            encode_corpora(config, force=args.force)
        elif args.action == "train":
            train(config, names, args.force)
        elif args.action == "profile":
            profile_training(config, names, args.force, args.profile_full)
        elif args.action == "evaluate":
            evaluate(config)
        elif args.action == "encode":
            encode_corpora(config, names, args.force)
        from experiments.report import generate_report

        generate_report(config)
        print(f"报告：{output_root(config) / 'report.html'}", flush=True)
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
