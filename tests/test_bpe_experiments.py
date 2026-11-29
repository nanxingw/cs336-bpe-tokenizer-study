"""检查实验数据的可复现性、无损序列化、恢复运行及完整的小语料流程。"""

import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from cs336_basics.bpe import BYTE_VALUES
from cs336_basics.tokenizer import Tokenizer
from experiments.data import (
    DOCUMENT_SEPARATOR,
    download_dataset,
    encode_to_numpy,
    iter_documents,
    sample_documents,
)
from experiments.report import generate_report
from experiments.run_bpe import (
    ROOT,
    check_inputs,
    encode_corpora,
    evaluate,
    initialize_run,
    load_config,
    load_tokenizer,
    model_signature,
    profile_training,
    train,
)


def test_document_boundaries_and_reproducible_sampling(tmp_path):
    documents = [f" 文档 {index} 😀\r\n" for index in range(18)]
    path = tmp_path / "documents.txt"
    path.write_bytes((DOCUMENT_SEPARATOR.join(documents) + DOCUMENT_SEPARATOR).encode())
    assert list(iter_documents(path, chunk_chars=3)) == documents
    expected = sample_documents(path, 10, 336)
    assert sample_documents(path, 10, 336) == expected
    assert len({doc["index"] for doc in expected["documents"]}) == 10
    for doc in expected["documents"]:
        assert doc["text"] == documents[doc["index"]]
        assert doc["utf8_bytes"] == len(doc["text"].encode())
    with pytest.raises(ValueError, match="无法无放回抽样"):
        sample_documents(path, 19, 336)


@pytest.mark.parametrize("text", ["", "你好😀\r\nhello<|endoftext|>next\n"])
def test_numpy_output_is_standard_and_lossless(tmp_path, text):
    source = tmp_path / "source.txt"
    source.write_bytes(text.encode())
    tokenizer = Tokenizer(dict(enumerate(BYTE_VALUES)), [], [DOCUMENT_SEPARATOR])
    destination = tmp_path / "tokens.npy"
    stats = encode_to_numpy(tokenizer, source, destination, batch_tokens=3)
    array = np.load(destination, mmap_mode="r")
    assert array.dtype == np.dtype("uint16")
    assert array.tolist() == tokenizer.encode(text)
    assert tokenizer.decode(array) == text
    assert stats["token_count"] == len(array)
    assert stats["file_bytes"] == 256 + 2 * len(array)
    assert stats["token_data_sha256"] == hashlib.sha256(array.tobytes()).hexdigest()
    assert not destination.with_name(destination.name + ".partial").exists()


def test_uint16_export_rejects_large_ids(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("a", encoding="utf-8")
    tokenizer = Tokenizer({70000: b"a"}, [])
    with pytest.raises(ValueError, match="超过 uint16"):
        encode_to_numpy(tokenizer, source, tmp_path / "tokens.npy")


def test_download_gzip_stream_and_existing_file(tmp_path, monkeypatch):
    content = "你好，文本\n".encode()
    calls = []

    def response(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(gzip.compress(content))

    monkeypatch.setattr("urllib.request.urlopen", response)
    destination = tmp_path / "data/corpus.txt"
    record = download_dataset("https://example.test/corpus.txt.gz", destination)
    assert destination.read_bytes() == content
    assert record["sha256"] == hashlib.sha256(content).hexdigest()
    download_dataset("https://example.test/corpus.txt.gz", destination)
    assert len(calls) == 1


def experiment_config(tmp_path):
    """使用临时目录，避免测试覆盖用户已有的实验输出。"""
    raw = json.loads((ROOT / "experiments/configs/smoke.json").read_text(encoding="utf-8"))
    raw.update(output_dir=str(tmp_path / "results"), profile_documents=3, benchmark_repeats=2)
    for name, settings in raw["datasets"].items():
        settings["vocab_size"] = 280
        for split in ("train", "valid"):
            path = tmp_path / f"{name}_{split}.txt"
            docs = [f"{name} {split} document {i}: the cat ate. 你好😀\n" for i in range(16)]
            path.write_bytes((DOCUMENT_SEPARATOR.join(docs) + DOCUMENT_SEPARATOR).encode())
            settings[split] = str(path)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return load_config(path)


def test_experiment_workflow_and_resume(tmp_path, monkeypatch):
    config = experiment_config(tmp_path)
    output = Path(config["output_dir"])
    assert not check_inputs(config)
    initialize_run(config)
    report = generate_report(config)
    assert "待完成" in report.read_text(encoding="utf-8")
    train(config)
    profile_training(config)
    evaluate(config)
    encode_corpora(config)
    report = generate_report(config)
    assert "当前已完成 4/4" in report.read_text(encoding="utf-8")
    assert "不是真实 OpenWebText" in report.read_text(encoding="utf-8")
    metrics = json.loads((output / "evaluation/metrics.json").read_text(encoding="utf-8"))
    assert len(metrics["rows"]) == 4
    for row in metrics["rows"]:
        assert row["documents"] == 10
        assert row["bytes_per_token"] == row["utf8_bytes"] / row["tokens"]
        assert row["pile_825GB_seconds"] == 825 * 10**9 / row["bytes_per_second"]
    before = {path: path.stat().st_mtime_ns for path in (output / "tokens").glob("*.npy")}

    def unexpected_training(*args, **kwargs):
        raise AssertionError("恢复运行不应重新训练")

    monkeypatch.setattr("experiments.run_bpe._run_training", unexpected_training)
    train(config)
    encode_corpora(config)
    assert {path: path.stat().st_mtime_ns for path in before} == before
    for name, settings in config["datasets"].items():
        tokenizer = load_tokenizer(config, name)
        for split in ("train", "valid"):
            ids = np.load(output / "tokens" / f"{name}_{split}.npy")
            assert tokenizer.decode(ids) == Path(settings[split]).read_text(encoding="utf-8")
    # 修改源语料后，报告必须标明旧评估和旧数组不可继续当作当前结果。
    changed = Path(config["datasets"]["openwebtext"]["valid"])
    with changed.open("a", encoding="utf-8") as target:
        target.write("new document")
    assert "当前已完成 3/4" in generate_report(config).read_text(encoding="utf-8")
    assert "尚无与当前两套模型和样本来源匹配的评估结果" in report.read_text(encoding="utf-8")


def test_config_is_immutable_within_a_result_directory(tmp_path):
    config = experiment_config(tmp_path)
    initialize_run(config)
    config["seed"] += 1
    with pytest.raises(ValueError, match="更换 output_dir"):
        initialize_run(config)


def test_resume_rejects_modified_model_or_training_source(tmp_path):
    config = experiment_config(tmp_path)
    initialize_run(config)
    train(config, names=("tinystories",))
    path = Path(config["output_dir"]) / "models/tinystories/vocab.json"
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="与训练记录不一致"):
        model_signature(config, "tinystories")
    path.write_bytes(original)
    assert model_signature(config, "tinystories")
    source = Path(config["datasets"]["tinystories"]["train"])
    with source.open("a", encoding="utf-8") as target:
        target.write("changed source")
    with pytest.raises(ValueError, match="训练输入或代码已变化"):
        train(config, names=("tinystories",))


def test_formal_configuration_does_not_substitute_fixtures(tmp_path):
    raw = json.loads((ROOT / "experiments/configs/formal.json").read_text(encoding="utf-8"))
    for settings in raw["datasets"].values():
        settings["train"] = str(tmp_path / "missing_train.txt")
        settings["valid"] = str(tmp_path / "missing_valid.txt")
    path = tmp_path / "formal.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert len(check_inputs(load_config(path))) == 4
    raw["datasets"]["tinystories"]["train"] = str(ROOT / "tests/fixtures/corpus.en")
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="正式配置不能"):
        check_inputs(load_config(path))
