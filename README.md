# CS336 BPE 分词器自学实验

基于 [Stanford CS336 Assignment 1](https://github.com/stanford-cs336/assignment1-basics) 的个人学习项目，
实现字节级 BPE 训练、分词器和第 2.5、2.7 节的实验流程，代码注释与实验说明使用中文。
当前完成范围是 BPE 部分，其他课程组件仍保留课程提供的接口。
课程原始代码与材料保留其来源及 [MIT 许可证](./LICENSE)。

## 查看实验结果

- [中文实验回答与分析](./output/bpe_experiments/formal/answers.txt)
- [HTML 实验报告](./output/bpe_experiments/formal/report.html)（下载后用浏览器打开）
- [评估指标 CSV](./output/bpe_experiments/formal/evaluation/metrics.csv)
- [实验运行指南](./experiments/README.md)

| 训练语料 | 词表大小 | 训练耗时 | 近似峰值 RSS | 自身验证样本 bytes/token |
| --- | ---: | ---: | ---: | ---: |
| TinyStories | 10,000 | 53.386 秒 | 266.9 MiB | 4.147 |
| OpenWebText | 32,000 | 665.225 秒 | 7,599.1 MiB | 4.459 |

压缩率分别基于验证集中的 10 篇文档；随机种子为 336。
同一组 OpenWebText 样本使用 TinyStories 分词器时，token 数比 OpenWebText 分词器多 33.52%。
吞吐量使用三次编码耗时的中位数，825 GB 处理时间为小样本外推，不包含磁盘读取或模型加载。
当前报告的 cProfile 和全量整数数组导出仍标为待完成。

预分词使用 4 个工作进程，每次按 8 MiB 增量读取，支持跨块 UTF-8 字符、换行和特殊 token。
相关测试已通过 70 项，2 项按平台条件跳过。原始数据、模型、虚拟环境与缓存不上传，
可按运行指南在本地重新生成。

以下保留课程原始设置说明及本项目的详细操作步骤。

## 原课程说明：CS336 Assignment 1 Basics

For a full description of the assignment, see the assignment handout at
[cs336_assignment1_basics.pdf](./cs336_assignment1_basics.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## Setup

### Environment
We manage our environments with `uv` to ensure reproducibility, portability, and ease of use.
Install `uv` [here](https://github.com/astral-sh/uv#installation) (recommended), or run `pip install uv`/`brew install uv`.
We recommend reading a bit about managing projects in `uv` [here](https://docs.astral.sh/uv/guides/projects/#managing-dependencies) (you will not regret it!).

You can now run any code in the repo using
```sh
uv run <python_file_path>
```
and the environment will be automatically solved and activated when necessary.

### Run unit tests


```sh
uv run pytest
```

Initially, all tests should fail with `NotImplementedError`s.
To connect your implementation to the tests, complete the
functions in [./tests/adapters.py](./tests/adapters.py).

### Download data
Download the TinyStories data and a subsample of OpenWebText

``` sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```

## BPE 训练与分析（本地复习）

训练实现在 [cs336_basics/bpe.py](./cs336_basics/bpe.py)，测试入口已接到
[tests/adapters.py](./tests/adapters.py)。在项目根目录的 PowerShell 中运行以下命令。
已有的虚拟环境可以直接使用，不必重新安装依赖。

### 运行已有测试和小样本训练

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_train_bpe.py tests/test_bpe_training_extra.py -q
.\.venv\Scripts\python.exe -m cs336_basics.bpe tests/fixtures/tinystories_sample_5M.txt --vocab-size 1000 --output-dir output/bpe_sample
```

这里只使用仓库自带的约 5 MB 样本，不是完整 TinyStories 数据集。
拿到完整训练集之后，替换输入路径，并将 `--vocab-size` 改为 `10000`。
可以增加 `--workers 4` 并行执行预分词；合并学习仍在单进程中执行。
小样本上，Windows 启动多个进程的成本可能超过收益，请实测比较。
未提供特殊 token、特殊 token 多于一个或分隔符可能自重叠时，使用安全的串行读取路径。
每个工作进程会读取自己的整个分块，仍应注意大语料的内存占用。

默认特殊 token 为 `<|endoftext|>`。可重复使用 `--special-token` 指定其他特殊字符串，
或用 `--no-special-tokens` 禁用。默认把 CRLF/CR 转成 LF，以便 Windows/Linux 文本实验一致；
需要保留文件中的原始换行字节时，加上 `--preserve-newlines`。

### 查看训练结果

输出目录包含：

| 文件 | 用途 |
| --- | --- |
| `stats.json` | 各阶段耗时、预分词数量、高频预分词示例、最长普通 token、内存采样值 |
| `vocab.tsv` | 可读词表，包含 ID、字节长度、字节表示与文本预览 |
| `merges.tsv` | 按学习顺序排列的合并规则；rank 从 0 开始 |
| `vocab.json` | ID 到十六进制字节串的映射，用于无损保存 |
| `merges.json` | 用十六进制字节串保存的有序合并规则 |

JSON 中的 hex 必须用 `bytes.fromhex` 还原，不能直接当作 token 文本。
部分字节 token 不能单独解码为 UTF-8；TSV 中的转义预览仅用于阅读，JSON 才是无损数据。

分析时先看 `stats.json`：

- 检查词表大小：256 个初始字节 + 不重复的特殊 token 数量 + 合并次数。
  没有可合并的相邻对时会提前结束，因此实际词表可能小于上限。
- 比较预分词总次数与唯一预分词数，理解为什么可以用带权计数代替反复扫描语料。
- 查看 `most_common_pretokens`，观察空格、标点和缩写是怎样被预分词的。
- 比较 `pretokenization_seconds` 和 `merge_seconds`，定位当前实验的主要开销。
- 查看 `longest_tokens`，这里已排除特殊 token；长度按字节计算。
  英文词前有空格是正则规则允许的结果。

普通运行的内存值是每 50 毫秒采样一次的父进程与子进程 RSS 之和，属于近似峰值，
不等同于精确的内存分配峰值。训练耗时不包含最后保存结果的时间。

### 分析性能瓶颈

```powershell
.\.venv\Scripts\python.exe -m cs336_basics.bpe tests/fixtures/tinystories_sample_5M.txt --vocab-size 1000 --output-dir output/bpe_profile --profile
```

该命令额外生成 `profile.txt` 和 `profile.prof`。
先阅读 `profile.txt`，它已按 `cumtime` 排序：

- `ncalls`：函数调用次数。
- `tottime`：函数自身耗时，不包含它调用的其他函数。
- `cumtime`：函数及其调用的其他函数的累计耗时；上下级函数的时间不能直接相加。

优先定位自己的 `_pretokenize_and_count` 和 `_learn_merges`。
比较性能时使用没有 `--profile` 的运行，因为剖析本身有额外开销。
剖析模式会关闭后台内存采样，内存数字只有训练前后的采样，不能用它估计训练峰值。
cProfile 只记录父进程，因此分析预分词函数时应保持 `--workers 1`。

### 阅读代码的顺序

1. `train_bpe`：串起词表初始化、预分词计数和合并学习。
2. `_pretokenize_and_count`：特殊 token 硬边界 → 正则匹配 → UTF-8 字节元组及频率。
3. `_learn_merges`：带权相邻对计数、受影响的单词索引、优先队列和增量更新。
4. `_merge_word`：从左到右合并不重叠的相邻对，例如重复字符的处理。

训练代码负责学习词表和规则；下面的 Tokenizer 使用训练结果对新文本进行编码和解码。

## Tokenizer 编码、解码与流式处理

实现位于 [cs336_basics/tokenizer.py](./cs336_basics/tokenizer.py)，所有新增注释和文档字符串使用中文。
提供 `Tokenizer`、`from_files`、`encode`、`decode` 和 `encode_iterable`，
课程测试入口 `get_tokenizer` 已接通。

### 直接运行演示

先运行上面的样本训练命令，得到词表和规则，然后执行：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m cs336_basics.tokenizer --text "Hello, world!"
```

默认读取 `output/bpe_sample/vocab.json` 和 `output/bpe_sample/merges.json`，
输出 token ID、每个 token 的原始字节，以及是否成功还原文本。
可以通过 `--vocab` 和 `--merges` 指定其他训练结果。
默认识别 `<|endoftext|>`；使用 `--special-token` 指定其他特殊字符串，
或用 `--no-special-tokens` 将所有输入作为普通文本处理。

### 在 Python 中调用

```python
from cs336_basics.tokenizer import Tokenizer

tokenizer = Tokenizer.from_files(
    "output/bpe_sample/vocab.json",
    "output/bpe_sample/merges.json",
    special_tokens=["<|endoftext|>"],
)
text = "你好，the cat ate! 😀<|endoftext|>"
ids = tokenizer.encode(text)
assert tokenizer.decode(ids) == text

# 逐行消费语料，并直接统计 token 数，不把整份文本或全部 ID 保存在内存中。
with open("tests/fixtures/tinystories_sample_5M.txt", encoding="utf-8", newline="") as stream:
    token_count = sum(1 for _ in tokenizer.encode_iterable(stream))
```

编码时先识别完整特殊 token，再正则预分词、转换为 UTF-8 字节，并选择当前可用的
最高优先级合并规则；不重新计算频率，也不简单采用词表最长匹配。
解码时先拼接字节，再统一 UTF-8 解码；非法字节会变成替换字符 U+FFFD。
编码不会自动转换换行，能保留传入字符串的 CRLF/CR。

`encode_iterable` 支持单词、缩写和特殊 token 横跨输入块，不会简单逐块独立编码。
它会暂存尚不能确定边界的末尾片段，缓存的预分词结果最多为 1024 项。
内存取决于输入块和未完成片段的大小，不会累计整个已处理语料；
如果单个预分词片段持续增长而没有边界，尾部缓冲区也会相应增长。

### 验证编码与训练

```powershell
.\.venv\Scripts\python.exe -X utf8 -m pytest tests/test_train_bpe.py tests/test_bpe_training_extra.py tests/test_tokenizer.py tests/test_tokenizer_extra.py -q
```

`-X utf8` 避免中文 Windows 的默认文本编码影响课程测试数据的读取。
课程的两个内存限制测试仅在 Linux 运行；Windows 上按原测试条件跳过。
补充测试覆盖任意位置切块、重叠特殊 token、中文与 emoji、非法 UTF-8、
稀疏 ID 词表，以及训练文件加载后的往返还原。

训练和 Tokenizer 的实现完成，不代表正式语料实验已经完成：
TinyStories 的 10K 词表训练、OpenWebText 的 32K 词表训练及后续实验分析仍需单独运行。

## 统一运行 2.5 和 2.7 实验

完整流程见 [experiments/README.md](./experiments/README.md)。
入口为 [experiments/run_bpe.py](./experiments/run_bpe.py)，
提供 [正式配置](./experiments/configs/formal.json) 与 [样本验证配置](./experiments/configs/smoke.json)。

```powershell
# 用现有素材验证训练、评估、数组导出和报告生成。
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe smoke

# 检查正式语料是否就绪；需要下载时显式执行 download。
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe check
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe download

# 数据就绪后运行正式实验，支持分阶段恢复。
.\.venv\Scripts\python.exe -X utf8 -m experiments.run_bpe all
```

样本验证的 OpenWebText 为占位文本，报告明确区分样本与正式运行。
正式数据尚未下载时，可以先运行 `report` 查看标为“待完成”的正式报告结构。

