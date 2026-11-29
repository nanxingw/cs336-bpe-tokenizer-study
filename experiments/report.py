"""根据实际实验记录生成可浏览、可打印为 PDF 的中文报告。"""

from __future__ import annotations

import html
import json
from datetime import UTC, datetime
from pathlib import Path

from experiments.data import file_identity, sha256_file


def _read(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _table(headers: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{html.escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def generate_report(config: dict) -> Path:
    """缺失、失败或与当前输入不符的结果标为待完成，绝不生成虚构数值。"""
    root = config["_root"]
    output = (root / config["output_dir"]).resolve()
    names = ("tinystories", "openwebtext")
    models = {}
    signatures = {}
    for name in names:
        directory = output / "models" / name
        receipt = _read(directory / "train_run.json")
        if receipt is None or receipt.get("status") != "complete":
            continue
        source = (root / config["datasets"][name]["train"]).resolve()
        if not source.exists() or file_identity(source) != receipt["signature"]["source"]:
            continue
        if receipt["signature"]["training_code_sha256"] != sha256_file(root / "cs336_basics/bpe.py"):
            continue
        if not all((directory / filename).exists() for filename in ("vocab.json", "merges.json")):
            continue
        signature = {filename: sha256_file(directory / filename) for filename in ("vocab.json", "merges.json")}
        if receipt.get("model_sha256") != signature:
            continue
        models[name] = receipt
        signatures[name] = signature

    evaluation = _read(output / "evaluation/metrics.json")
    if evaluation and evaluation.get("model_signatures") != signatures:
        evaluation = None
    if evaluation and evaluation.get("tokenizer_code_sha256") != sha256_file(root / "cs336_basics/tokenizer.py"):
        evaluation = None
    if evaluation:
        for source in evaluation["sample_sources"].values():
            path = Path(source["path"])
            if not path.exists() or file_identity(path) != source:
                evaluation = None
                break
    cases = {(row["tokenizer"], row["corpus"]): row for row in evaluation["rows"]} if evaluation else {}
    arrays = []
    for name in names:
        for split in ("train", "valid"):
            receipt = _read(output / "tokens" / f"{name}_{split}.json")
            if receipt and receipt.get("status") == "complete":
                path = (root / config["datasets"][name][split]).resolve()
                current = receipt["signature"]
                valid = (
                    path.exists() and file_identity(path) == current["source"]
                    and signatures.get(name) == current["model"]
                    and current["tokenizer_code_sha256"] == sha256_file(root / "cs336_basics/tokenizer.py")
                    and current.get("export_code_sha256") == sha256_file(root / "experiments/data.py")
                    and Path(receipt["array"]["path"]).exists()
                )
                if valid:
                    arrays.append((name, split, receipt))

    answers = []
    training_rows = []
    profile_rows = []
    for name in names:
        receipt = models.get(name)
        if not receipt:
            training_rows.append([name, "待完成", "—", "—", "—", "—"])
            answers.append((f"2.5 {name} 训练", "待完成：尚无与当前配置和输入匹配的训练记录。"))
            continue
        stats = receipt["stats"]
        longest = stats["longest_tokens"][0] if stats["longest_tokens"] else None
        token = repr(longest["preview"]) if longest else "无普通 token"
        training_rows.append([
            name, f"{stats['actual_vocab_size']} / {stats['requested_vocab_size']}",
            f"{stats['training_seconds']:.3f}", f"{stats['peak_sampled_rss_bytes'] / 1024**2:.1f}",
            token, longest["byte_length"] if longest else 0,
        ])
        answers.append((f"2.5 {name} 训练", (
            f"训练耗时 {stats['training_seconds']:.3f} 秒，采样峰值 RSS 约 {stats['peak_sampled_rss_bytes'] / 1024**2:.1f} MiB，"
            f"最长普通 token 为 {token}（{longest['byte_length'] if longest else 0} 字节）。"
            "其语义与语料的关系需要结合词表和正文进一步解释。"
        )))
        profile = _read(output / "models" / name / "profile/profile_run.json")
        profile_ok = (
            profile is not None and profile.get("status") == "complete"
            and profile["signature"]["source"] == receipt["signature"]["source"]
            and profile["signature"]["code_sha256"] == receipt["signature"]["training_code_sha256"]
        ) if profile else False
        scope = "待完成"
        if profile_ok:
            scope = "完整训练语料" if profile["signature"]["scope"]["full_corpus"] else f"前 {profile['actual_documents']} 篇训练文档"
        profile_rows.append([name, f"{stats['pretokenization_seconds']:.3f}", f"{stats['merge_seconds']:.3f}", scope])
        bottleneck = "预分词阶段（包含读取与进程启动）" if stats["pretokenization_seconds"] >= stats["merge_seconds"] else "合并学习阶段"
        answers.append((f"2.5 {name} 性能分析", f"普通运行中主要开销为{bottleneck}；cProfile 的覆盖范围为：{scope}。剖析运行有额外开销，不作为正常训练耗时。"))

    if cases:
        tiny = cases[("tinystories", "tinystories")]
        web = cases[("openwebtext", "openwebtext")]
        cross = cases[("tinystories", "openwebtext")]
        answers.append(("2.7(a) 压缩率", f"在各自的 {tiny['documents']} 篇和 {web['documents']} 篇验证文档上，TinyStories 和 OpenWebText 分词器的压缩率分别为 {tiny['bytes_per_token']:.4f} 和 {web['bytes_per_token']:.4f} bytes/token。分子是 UTF-8 正文字节数，不包含文档分隔符。"))
        change = (cross["tokens"] / web["tokens"] - 1) * 100
        answers.append(("2.7(b) 跨语料编码", f"在完全相同的 OpenWebText 样本文档上，TinyStories 分词器得到 {cross['bytes_per_token']:.4f} bytes/token，而 OpenWebText 分词器为 {web['bytes_per_token']:.4f}。前者的 token 数相对变化为 {change:+.2f}%，可结合 token 预览观察切分差异。"))
        answers.append(("2.7(c) 吞吐量与 Pile 估算", f"两套分词器在各自样本上的吞吐量分别为 {tiny['bytes_per_second']:,.0f} 和 {web['bytes_per_second']:,.0f} bytes/s，按此估算 825 GB 需 {tiny['pile_825GB_seconds'] / 86400:.2f} 和 {web['pile_825GB_seconds'] / 86400:.2f} 天。这里按十进制 GB 计算，属于不含磁盘读取和模型加载的小样本外推，并非实际处理 Pile 的测量。"))
        answers.append(("2.5 两套分词器对比", f"同一组 OpenWebText 样本使用两套分词器时，token 数分别为 {cross['tokens']} 和 {web['tokens']}；词表大小和训练语料都可能影响这一差异。最长词项、训练耗时以及具体切分应与上述结果一起考察。"))
    else:
        for section in ("2.7(a) 压缩率", "2.7(b) 跨语料编码", "2.7(c) 吞吐量与 Pile 估算"):
            answers.append((section, "待完成：尚无与当前两套模型和样本来源匹配的评估结果。"))
    answers.append(("2.7(d) 语料编码与数据类型", f"当前已完成 {len(arrays)}/4 份语料的整数数组导出。uint16 可以表示 0～65535，而 10K 与 32K 词表的连续 token ID 均在此范围内；每个 ID 占 2 字节，导出前还会检查实际最大 ID，避免溢出。"))

    mode_label = "样本流程验证：不是真实 OpenWebText，也不是正式作业实验结果" if config["mode"] == "smoke" else "正式实验：缺失结果仍标为待完成"
    parts = [f"<h1>BPE 实验报告：{html.escape(config['name'])}</h1>", f"<p class='scope'>{html.escape(mode_label)}</p>"]
    parts.append(f"<p>生成时间：{datetime.now(UTC).isoformat()}；随机种子：{config['seed']}。</p>")
    parts.append("<h2>输入与实验范围</h2>" + _table(
        ["数据集", "说明", "训练文件", "验证文件"],
        [[name, config["datasets"][name]["description"], config["datasets"][name]["train"], config["datasets"][name]["valid"]] for name in names],
    ))
    parts.append("<h2>2.5 训练结果</h2>" + _table(["数据集", "实际/目标词表", "耗时/秒", "近似峰值/MiB", "最长普通 token", "字节数"], training_rows))
    parts.append("<h2>2.5 性能分析</h2>" + _table(["数据集", "预分词/秒", "合并/秒", "cProfile 范围"], profile_rows))
    parts.append("<p>内存为每 50 ms 采样的进程 RSS 之和；剖析进程的内存数字不用于推断峰值。详见各模型目录的 train.log 和 profile/profile.txt。</p>")
    if evaluation:
        parts.append("<h2>2.7(a)(b)(c) 抽样与编码评估</h2>" + _table(
            ["分词器", "语料", "篇数", "UTF-8 字节", "token 数", "bytes/token", "bytes/s", "825 GB 估算/天"],
            [[row["tokenizer"], row["corpus"], row["documents"], row["utf8_bytes"], row["tokens"],
              f"{row['bytes_per_token']:.4f}", f"{row['bytes_per_second']:,.0f}", f"{row['pile_825GB_seconds'] / 86400:.2f}"] for row in evaluation["rows"]],
        ))
        parts.append(f"<p>计时规则：{html.escape(evaluation['timing_policy'])}。跨语料对比使用同一份已保存样本。</p>")
    parts.append("<h2>2.7(d) 全量 token 数组</h2>" + _table(
        ["语料", "划分", "token 数", "dtype", "文件字节数"],
        [[name, split, receipt["array"]["token_count"], receipt["array"]["dtype"], receipt["array"]["file_bytes"]] for name, split, receipt in arrays],
    ))
    parts.append("<h2>书面回答草稿</h2>")
    for heading, text in answers:
        parts.append(f"<h3>{html.escape(heading)}</h3><p>{html.escape(text)}</p>")
    parts.append("<p>这是依据已记录指标生成的 BPE 部分草稿。请检查语义解释并与其他章节合并，再通过浏览器打印为 writeup.pdf。</p>")
    document = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>BPE 实验报告</title>
<style>body{font:15px/1.65 'Microsoft YaHei',sans-serif;max-width:1100px;margin:32px auto;padding:0 24px;color:#17212b}
h1{font-size:26px}h2{margin-top:32px;font-size:21px}h3{font-size:17px}.scope{background:#fff1cc;padding:12px;border-left:4px solid #b77900}
table{border-collapse:collapse;width:100%;font-size:13px;table-layout:fixed}th,td{border:1px solid #cfd7df;padding:8px;text-align:left;overflow-wrap:anywhere}th{background:#eef3f8}
@media print{@page{size:A4;margin:15mm}body{margin:0;padding:0;max-width:none;font-size:11px}table{font-size:10px}tr{break-inside:avoid}h2,h3{break-after:avoid}}</style><body>"""
    output.mkdir(parents=True, exist_ok=True)
    path = output / "report.html"
    path.write_text(document + "\n".join(parts) + "</body></html>", encoding="utf-8")
    (output / "answers.txt").write_text(mode_label + "\n\n" + "\n\n".join(f"{heading}\n{text}" for heading, text in answers), encoding="utf-8")
    return path
