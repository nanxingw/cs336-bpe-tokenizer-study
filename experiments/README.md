# 2.5 与 2.7：BPE 实验工作流

算法实现在 [bpe.py](../cs336_basics/bpe.py) 和 [tokenizer.py](../cs336_basics/tokenizer.py)。
[run_bpe.py](./run_bpe.py) 负责组织运行，[data.py](./data.py) 负责抽样、下载与整数数组导出，
[report.py](./report.py) 根据实际记录生成中文报告。代码注释和文档字符串使用中文。

## 先验证整个流程

在项目根目录的 PowerShell 中运行：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe smoke
```

此命令使用 [smoke.json](./configs/smoke.json)，从现有测试素材建立少量输入，
完成两套训练、两次小样本剖析、四组交叉评估和四份语料的整数数组导出。
结果位于 `output/bpe_experiments/smoke/`，可直接打开其中的 `report.html`。

**样本模式里的 OpenWebText 是来自课程 corpus.en 的流程占位文本，并不是真实 OpenWebText。**
两套小词表分别为 512 和 640，报告始终标注“样本流程验证”，不能作为正式实验结论。
生成的训练集各含 32 个片段，验证集各含 16 个片段，评估从验证集中抽取 10 篇。

## 准备正式语料

正式参数位于 [formal.json](./configs/formal.json)：TinyStories 10,000 词表、
OpenWebText 32,000 词表、4 个预分词进程、固定随机种子 336。
每个进程按 8 MiB 读取原始字节，增量解码并累计预分词频次，避免一次读取整个文件分区。
UTF-8 字符、CRLF、特殊 token 和普通预分词片段都允许跨读取块。
8 MiB 是单次读取上限，不是进程内存上限：不同片段的频次表、后续合并索引和极长未结束片段仍会占用内存。
默认数据路径为：

| 数据集 | 训练集 | 验证集 |
| --- | --- | --- |
| TinyStories | `data/TinyStoriesV2-GPT4-train.txt` | `data/TinyStoriesV2-GPT4-valid.txt` |
| OpenWebText | `data/owt_train.txt` | `data/owt_valid.txt` |

如果数据已保存在其他地方，修改配置中的路径，可使用绝对路径。
所有相对路径都基于项目根目录解析。

```powershell
# 只检查文件，不会自动下载。
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe check

# 需要下载时显式执行；地址来自课程 README，gzip 会边下载边解压。
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe download
```

下载保留来源 URL、本地文件身份和下载后内容的 SHA-256。
已有数据文件默认保留，`--force` 才会重新下载。网络中断会留下 `.partial` 文件，
再次下载会从头开始，不提供 HTTP 断点续传。

## 一次执行全部正式步骤

```powershell
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe all
```

运行顺序为：检查四份语料 → 两套正式训练 → 剖析 → 抽样和评估 → 四份整数数组 → 报告。
缺少正式文件时会直接报出路径，不会拿测试样本代替正式语料。
训练和全量编码可能耗时较长，日志与中间状态会分阶段保存。

## 分阶段执行

```powershell
# 2.5：可以先完成 TinyStories，再运行 OpenWebText。
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe train --dataset tinystories
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe train --dataset openwebtext

# 默认分别对前 1000 篇训练文档做 cProfile，强制单进程，报告会注明范围。
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe profile

# 如需完整训练语料的调用剖析，显式选择此选项，会重新训练一次。
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe profile --dataset tinystories --profile-full

# 2.7(a)(b)(c)：抽样、交叉语料压缩率、吞吐量和 Pile 耗时外推。
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe evaluate

# 2.7(d)：两个数据集各自的训练集和验证集，合计四份数组。
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe encode

# 可随时重新生成报告；未运行或已过期的结果显示为“待完成”。
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe report
```

如果先前 OpenWebText 因 `MemoryError` 失败，更新到流式读取实现后，直接重跑同一条训练命令即可。
失败记录不会被当作已完成训练复用。已成功完成的模型有代码哈希校验；训练代码更新后，
需在确认要重新训练时给对应 `train` 命令加 `--force`，才能用于当前代码版本的后续评估。

每个命令都可以通过 `--config experiments/configs/smoke.json` 选择小样本配置。
`all`、`evaluate` 和 `report` 同时涉及两套模型，不接受单数据集选择。

## 每个输出文件的用途

以正式运行的 `output/bpe_experiments/formal/` 为例：

| 相对位置 | 用途 |
| --- | --- |
| `config.json`、`environment.json` | 参数快照、Python/系统/依赖版本 |
| `downloads/` | 显式下载操作的来源和文件记录 |
| `models/<数据集>/vocab.json`、`merges.json` | 无损十六进制词表和有序合并规则 |
| `models/<数据集>/vocab.tsv`、`merges.tsv` | 人工查看词项和合并过程 |
| `models/<数据集>/train.log`、`train_run.json` | 子进程日志、运行状态、输入身份与模型哈希 |
| `models/<数据集>/stats.json` | 普通训练的时间、内存和最长普通 token |
| `models/<数据集>/profile/` | 剖析输入范围、调用统计和对应日志 |
| `evaluation/*_samples.json` | 抽中的文档、来源索引、正文、字节数和哈希 |
| `evaluation/metrics.json`、`metrics.csv` | 四组评估结果与 token 切分预览 |
| `tokens/*.npy` | 四份一维、小端 uint16 数组，适合后续 LM 训练 |
| `tokens/*.json` | 数组长度、原始来源、模型身份、数据哈希与编码耗时 |
| `report.html` | 带表格的中文报告，可用浏览器打印成 PDF |
| `answers.txt` | 根据已有指标产生的答题草稿，供人工核对和补充分析 |

生成的报告是 BPE 部分的报告草稿。正式数据运行完毕后，再核对结果并补充定性解释，
将本节与其他作业章节整合成最终的 `writeup.pdf`。脚本不会虚构未运行实验的结论。
仓库的打包脚本也已排除原始数据与输出目录，并显式纳入两份 JSON 配置，避免实验入口缺少配置文件。

## 指标口径与复现方式

- 抽样来自验证集，按 `<|endoftext|>` 划分文档，采用固定种子的蓄水池抽样。
  为使抽样覆盖整份语料，需要流式遍历整个验证文件，但只保存 10 篇正文。
- 压缩率为 **正文 UTF-8 总字节数 / 总 token 数**，不是各篇文档比率的平均值。
  正文保留空白，不包含文档分隔符。跨语料对比使用相同的 OpenWebText 文档。
- 吞吐量取 3 次编码的耗时中位数。每次在计时前重新构造分词器，缓存从空开始，
  排除加载模型、读取磁盘、抽样及解码校验。825 GB 按 `825 × 10^9` 字节计算，
  对 Pile 的时间仅为相同吞吐量假设下的外推。
- 普通训练的 RSS 是近似采样峰值；cProfile 会增加运行开销，且只统计父进程。
  默认剖析前 1000 篇是为了便于迭代，不能把它标成完整语料的调用剖析。
- 配置默认保留原始换行，训练、剖析、评估和导出采用一致规则。
  如果选择统一换行，需要更改配置并使用新的结果目录。
- `uint16` 导出前检查最大 token ID 不超过 65535。输出为标准 NPY 2.0，
  预留固定长度头部，token 数据仅写一次，不需要临时复制整份数组。
- 同一输出目录只接受相同的配置。参数变化时选择新的 `output_dir`，
  不同实验不会混用同一份记录。
- 重复运行时，输入文件路径/大小/修改时间、训练代码、模型哈希等身份一致才复用训练与编码结果。
  输入或代码变化时，需要 `--force` 重算，或使用新的输出目录；评估每次重新执行。
  大语料的身份使用文件元数据，并非每次都对整个语料重新计算哈希。

后续读取数组示例：

```python
import numpy as np

ids = np.load("output/bpe_experiments/formal/tokens/tinystories_train.npy", mmap_mode="r")
print(ids.shape, ids.dtype)
```

## 测试

```powershell
.\.venv\Scripts\python.exe -X utf8 -m pytest tests/test_train_bpe.py tests/test_bpe_training_extra.py tests/test_tokenizer.py tests/test_tokenizer_extra.py tests/test_bpe_experiments.py -q
```

两个课程内存限制测试仅在 Linux 执行；Windows 上按原测试条件跳过。
