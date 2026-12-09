<div align="center">

<h1>
  <img src="assets/recap_logo.png" alt="RECAP Logo" width="48" align="absmiddle" />
  &nbsp;RECAP
</h1>
<p><strong>面向多模态推测解码的上下文感知预测回收框架（无需训练 · 无需草稿模型）</strong></p>

<p>
  Hengjie Zhu<sup>1,2</sup> &middot;
  Dayan Wu<sup>1*</sup> &middot;
  Xinze Liu<sup>1,2</sup> &middot;
  Peng Fu<sup>1</sup> &middot;
  Zheng Lin<sup>1</sup> &middot;
  Weiping Wang<sup>1</sup><br />
  <sub><sup>1</sup>中国科学院信息工程研究所 &nbsp;&middot;&nbsp; <sup>2</sup>中国科学院大学网络空间安全学院</sub>
</p>

[![arXiv](https://img.shields.io/badge/arXiv-2611.05894-B31B1B?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.05894)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](#installation)
[![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1%20%C2%B7%20CUDA%2012.6-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#installation)
[![Transformers 4.57.1](https://img.shields.io/badge/Transformers-4.57.1-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](#installation)
[![Backends](https://img.shields.io/badge/Tree%20Engine-Python%20%7C%20C%2B%2B17%20%28--O3%29-0F766E?style=flat-square)](#configuration)
[![Backbones](https://img.shields.io/badge/VLM-Qwen2.5--VL%20%7C%20LLaVA-2563EB?style=flat-square)](#architecture)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square)](LICENSE)

[English](README.md) | **简体中文**

[核心特性](#highlights) · [方法架构](#architecture) · [主要结果](#results) · [环境安装](#installation) · [单请求推理](#inference) · [配对评测](#紧凑评测) · [配置与接口](#保留的算法与命名) · [引用](#citation)

</div>

---

> [**RECAP**（arXiv:2611.05894）](https://arxiv.org/abs/2611.05894) 官方代码实现：**无需训练（Training-Free）、无需额外草稿模型（Draft-Model-Free）**的多模态推测解码框架，仅复用目标视觉语言模型（VLM）自身经过验证的预测分布加速自回归生成，带来 **0 额外参数**与 **0 GiB 额外显存权重开销**。

现有的单 token 预测回收方法仅以最后一个 token 为键索引历史预测，在不同图像内容与文本前缀下极易产生**条件混叠（Condition Aliasing）**，在视觉敏感的解码步尤为容易失效。**RECAP**（*REcycling Context-Aware Predictions*）通过将**跨请求持久保留的一元记忆**（`U`）与**请求内隔离的二元、三元上下文记忆**（`C`、`G`）相结合，依据上下文具体度与基于信息熵的置信度动态融合多源预测，构建结合后缀自动机连续匹配的混合候选树，并通过**单次目标模型前向传播**完成整棵候选树的并行验证与全树记忆回收。

<a id="highlights"></a>
## 核心特性

- **零训练成本、单模型显存占用** — 无损加速 VLM 贪心解码，无需训练或部署辅助 Draft Model（默认配置下主机端候选状态内存占用 ≤ 8.70 MiB）。
- **双作用域多粒度记忆（`U / C / G`）** — 通过 1 / 2 / 3-token 键区分局部文本前缀，以请求内局部记忆 `C`、`G` 隐式绑定当前图像语义，并以跨请求持久记忆 `U` 保持高覆盖率。
- **具体度与信息熵联合加权融合** — 按可用源具体度顺序 `(G → C → U)` 分配先验 `(0.70, 0.20, 0.10)`，并乘以集中度因子 $\exp(-H(p))$，强化多源共识候选并抑制高熵弥散分布。
- **Python / C++17 双后端混合建树引擎** — 结合最佳优先搜索（`node_budget=63`、`depth=10`）与请求内后缀自动机连续匹配（最多 `+4` 节点），提供**免编译纯 Python 实现**与**逐位一致的 C++17（`-O3`）PyBind11 加速扩展**。
- **全树预测回收与原位 KV 压缩** — 单次目标前向验证的所有树节点（含未进入最终提交路径的分支）均会回写刷新 `U / C / G`，配合 `RecapKVCache` 实现动态扩容与非连续路径原位压缩。

---

<a id="architecture"></a>
## 方法与系统架构

### 研究动机：多模态预测回收中的条件混叠

<p align="center">
  <img src="assets/recap_intro.png" alt="论文 Fig. 1：多模态预测回收中的上下文作用与条件混叠分析" width="85%" />
</p>
<p align="center">
  <sub><em>论文 Figure 1：仅按单 token 索引的预测回收在不同前缀与图像下易发生条件混叠，且在视觉强依赖步更易失效；RECAP 通过多粒度检索与置信度融合解决该问题。</em></sub>
</p>

### RECAP 框架总览

<p align="center">
  <img src="assets/recap_overview.png" alt="论文 Fig. 2：RECAP 端到端多模态推测解码框架" width="100%" />
</p>
<p align="center">
  <sub><em>论文 Figure 2：涵盖双作用域上下文记忆（A）、置信度加权融合（B）、最佳优先建树（C）、后缀序列复用（D）与单次目标前向验证（E）的端到端推测解码闭环。</em></sub>
</p>

RECAP 直接在目标 VLM 上按如下五阶段闭环迭代执行：

1. **（A）双作用域上下文记忆** — Prefill 编码输入图像与文本前缀，以每个唯一 prompt token 的首次出现分布初始化跨请求持久记忆 `U`；请求内局部记忆 `C`、`G` 在每次请求开始时清空，从而隐式绑定当前图像上下文。
2. **（B）置信度加权融合** — 以 `(t-2, t-1, t)` 检索 `G`、`C`、`U`，按可用源的具体度排名先验 `(0.70, 0.20, 0.10)` 与逆困惑度置信度 $\exp(-H(p))$ 加权融合并归一化为 Top-8 候选转移。
3. **（C）最佳优先建树** — 结合经验深度命中权重 `(0.68, 0.63, 0.50, 0.43, 0.40, 0.38)`，在每个候选节点的路径上下文下递归检索与融合，扩展至多 `node_budget=63`、`depth=10` 的候选树。
4. **（D）后缀序列复用** — 基于请求内在线后缀自动机（`RecapSuffixIndex`）检索 prompt 与已提交历史中的连续延续，共享前缀注入最多 4 个节点，并打包 4D 祖先 `tree_mask` 与骨干专属位置编码。
5. **（E）单次目标验证与全树回收** — 目标 VLM 单次前向并行验证整棵候选树，提交最长贪心匹配路径与 1 个目标修正 token；**所有**已评估节点（含未提交分支）的 Top-8 分布均回写刷新 `U / C / G`，同时由 `RecapKVCache` 原位压缩 KV 缓存。

### 记忆层级与生命周期

| 记忆组件 | 检索键粒度 | 作用域范围 | 初始化与更新策略 | 清空时机 |
| :--- | :--- | :--- | :--- | :--- |
| **`G`（三元记忆）** | `(t-2, t-1, t)` | 请求内局部（Request-local） | 所有经过目标模型验证的树节点实时写入 | 每次请求结束自动清空（`reset_request()`） |
| **`C`（二元记忆）** | `(t-1, t)` | 请求内局部（Request-local） | 所有经过目标模型验证的树节点实时写入 | 每次请求结束自动清空（`reset_request()`） |
| **`U`（一元记忆）** | `t` | 跨请求持久（Persistent） | Prefill 首次出现初始化 + 所有验证节点持续更新 | 显式调用 `model.reset_recap_cache()`（warmup / 数据集边界） |
| **`RecapSuffixIndex`** | Prompt + 已提交序列 | 请求内局部（Request-local） | 在线后缀自动机维护当前请求精确历史 | 每次生成调用重新构建 |

### 支持的视觉语言模型骨干

| 模型家族 | Hugging Face 架构类 | 默认注意力实现 | 树位置编码与掩码适配 | 屏蔽视觉占位符 |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-VL** | `Qwen2_5_VLForConditionalGeneration` | `sdpa` | 3D M-RoPE（`rope_deltas`）+ 4D `tree_mask` | `config.image_token_id` |
| **LLaVA 1.5 / 1.6** | `LlavaForConditionalGeneration` | `eager` | 1D 因果位置偏移 + 4D 加性 `tree_mask` | `config.image_token_index` |
| **LLaVA-Next** | `LlavaNextForConditionalGeneration` | `eager` | 1D 因果位置偏移 + 4D 加性 `tree_mask` | `config.image_token_index` |

---

<a id="results"></a>
## 主要实验结果

下表汇总了论文（[arXiv:2611.05894](https://arxiv.org/abs/2611.05894) Table 1 & Table 2）在 NVIDIA A100-SXM4-80GB 上贪心解码（`batch_size=1`、最多 200 新 token）的核心结果。**单轮 7 基准均值**覆盖 MMT-Bench、SEED-Bench、ScienceQA、OCRBench、ChartQA、MathVista 与 TextVQA（各 1,000 样本）；**MMSpec 总体**为 6 大类别（含多轮对话，共 723 轮生成）按轮次加权的平均值。

| 骨干模型 | 方法 | 单轮 7 基准平均加速比 $S$ ($\times$) | 单轮平均接受长度 $\tau$ | MMSpec 总体加速比 $S$ ($\times$) | MMSpec 总体接受长度 $\tau$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Qwen2.5-VL-7B** | PLD | 1.16 | 1.16 | 1.23 | 1.22 |
| | Lookahead | 1.12 | 1.60 | 1.36 | 1.71 |
| | SAM | 1.14 | 1.35 | 1.10 | 1.24 |
| | Tree Recycling | 1.22 | 1.57 | 1.22 | 1.51 |
| | Token Recycling | 1.51 | 2.71 | 1.56 | 2.57 |
| | **RECAP（本文）** | **1.66** | **3.02** | **1.89** | **2.77** |
| **LLaVA-1.6-7B** | PLD | 1.06 | 1.30 | 1.21 | 1.48 |
| | Lookahead | 0.79 | 1.73 | 0.92 | 1.46 |
| | SAM | 1.16 | 1.32 | 1.14 | 1.29 |
| | Tree Recycling | 1.25 | 1.55 | 1.27 | 1.56 |
| | Token Recycling | 1.37 | 2.55 | 1.43 | 2.55 |
| | **RECAP（本文）** | **1.56** | **2.92** | **1.59** | **2.85** |

<sub><em>注：论文表格中的接受长度 $\tau = 1 + \bar{a}$ 包含目标模型追加的修正 token。单任务最高加速比在 Qwen2.5-VL-7B 上可达 <strong>2.19&times;</strong>（MathVista）与 <strong>2.09&times;</strong>（MMSpec 多轮对话），在 LLaVA-1.6-7B 上可达 <strong>1.81&times;</strong>（OCRBench）与 <strong>1.73&times;</strong>（MMSpec 多轮对话）。</em></sub>

---

<a id="installation"></a>
## 环境安装

> [!IMPORTANT]
> **已验证运行环境**：Python `3.10`、PyTorch `2.7.1` / CUDA `12.6`、Transformers `4.57.1`。由于底层打包树注意力依赖 Transformers 内部掩码接口，请保持 `transformers==4.57.1`。

先根据机器 CUDA 环境安装匹配的 PyTorch 与 `torchvision`，随后安装本包并运行离线 CPU 自检：

```bash
git clone https://github.com/Senmo996/RECAP-official-code.git recap
cd recap
python -m pip install -e .
python -m recap self-check
```

### 可选 C++17 加速树构建器（推荐实验开启）

纯 Python 树构建器无需任何编译器即可运行。若需启用论文主实验使用的 C++17（`-O3`）加速路径，请确保系统装有 C++17 编译器与 `ninja`：

```bash
python -m pip install -e '.[cpp,test]'
python -m recap self-check --backend cpp
```

- **首次运行即时编译（JIT）**：编译产物默认缓存至当前工作目录下的 `outputs/cache/recap_tree/`（可通过环境变量 `RECAP_BUILD_DIR` 自定义）；编译耗时严格排除在推理计时区域之外。
- **免安装直接运行**：在本目录下可直接通过 `PYTHONPATH=src python -m recap ...` 启动。

---

<a id="inference"></a>
## 单请求多模态推理

需自行提供本地模型目录或 Hugging Face 模型 ID（本代码库不包含模型权重）。

### 命令行生成

```bash
python -m recap generate \
  --model /path/to/Qwen2.5-VL-7B-Instruct \
  --device cuda:0 \
  --backend cpp \
  --local-files-only \
  --image examples/shapes.png \
  --prompt 'What are the colors and shapes in this image?' \
  --max-new-tokens 64
```

- **切换 LLaVA / LLaVA-Next**：将 `--model` 替换为对应的 Hugging Face 格式模型目录即可（Qwen 默认采用 `sdpa`，LLaVA 默认采用 `eager`）。
- **纯文本请求**：直接省略 `--image` 参数。
- **在线拉取权重**：去掉 `--local-files-only` 可允许从 Hugging Face Hub 下载。

### Python 接口调用

```python
from PIL import Image
from recap import RecapConfig, RecapModel

model = RecapModel.from_pretrained(
    "/path/to/Qwen2.5-VL-7B-Instruct",
    device="cuda:0",
    config=RecapConfig(backend="cpp"),
    local_files_only=True,
)

image = Image.open("examples/shapes.png").convert("RGB")
inputs = model.prepare_inputs("Describe this image.", image)

result = model.recap_generate(**inputs, max_new_tokens=64)
answer = model.tokenizer.decode(
    result.sequences[0, result.prompt_length:],
    skip_special_tokens=True,
)
print(answer)
print(f"生成 {result.generated_tokens} tokens，吞吐 {result.tokens_per_second:.2f} tok/s")

# 在基准切换边界、warmup 结束后或需要隔离独立请求流时清空跨请求持久记忆 U
model.reset_recap_cache()
```

---

<a id="紧凑评测"></a>
<a id="evaluation"></a>
## 紧凑配对评测

`recap evaluate` 读取有序 JSONL 请求清单，逐样本交替对比 `target` 与 `recap` 的端到端性能与输出一致性。`image` 字段路径相对于该 JSONL 文件所在目录解析；每条记录既可提供单轮 `prompt`，也可通过处理器 chat template 支持的 `messages` 字段传入完整多轮对话历史：

```json
{"id": "sample-1", "image": "shapes.png", "prompt": "Describe the image."}
```

每次生成调用都会重建全新的上下文记忆（`C`、`G` 与后缀自动机）；显式传入多轮 `messages` 不会复用上一条请求的 KV cache。

### 小规模前台运行

```bash
python -m recap evaluate \
  --model /path/to/Qwen2.5-VL-7B-Instruct \
  --device cuda:0 \
  --backend cpp \
  --local-files-only \
  --input examples/requests.jsonl \
  --output outputs/eval/example \
  --max-new-tokens 64 \
  --require-token-match
```

### 长时评测（命名 `tmux` 启动器）

长时评测推荐使用 `tmux` 启动脚本，确保完整留存日志与退出状态码：

```bash
PYTHON_BIN=/path/to/python bash scripts/launch_recap.sh \
  --model /path/to/Qwen2.5-VL-7B-Instruct \
  --device cuda:0 \
  --backend cpp \
  --local-files-only \
  --input /path/to/requests.jsonl \
  --output outputs/eval/my-run
```

- **会话与日志规范**：启动后立即打印 `tmux_session`、`run_tag`、`launcher_log` 与 `status_file`，日志统一按时间戳前缀归档于 `outputs/logs/eval/`。
- **监控与终止**：使用 `tmux attach -t <session>` 查看实时输出，使用 `tmux kill-session -t <session>` 停止任务。
- **防覆盖与状态校验**：正常结束时 `.status` 写入 `exit_code=0`；已存在的评测输出目录不会被覆盖。

### 输出文件与核心指标

评测器在样本间交替执行 `(target, recap)` 与 `(recap, target)` 以消除显卡负载波动偏差，并在 warmup 后自动清空预测记忆：

| 输出文件 | 包含的核心字段 |
| :--- | :--- |
| **`results.jsonl`** | 逐样本记录 `generated_tokens`、`elapsed_seconds`、`tokens_per_second`、`speedup`、`iterations`、`average_accept_length`、`average_tokens_per_iteration`、逐步 `acceptance_lengths` 与 `candidate_counts`、SHA-256 token 哈希、`output_token_match` 及 `execution_order`。 |
| **`summary.json`** | 汇总 `num_records`、均值/中位数/P90/最大接受长度、`avg_tokens_per_iteration`、均值/中位数/最大样本加速比、`sample_speedup_gt_1_ratio`、`accept_le_0_5_ratio`、`output_token_match_ratio` 以及完整运行配置元数据。 |

<details>
<summary><strong>评测输出策略、计时口径与论文实验协议说明</strong></summary>

- **紧凑无解码默认策略**：评测默认不将生成的 token ID 解码为文本，也不在 `results.jsonl` 中写入 `decoded_output`；仅在显式传入 `--save-decoded-output` 时保存生成文本。启用 `--require-token-match` 时，若任意配对样本输出不一致将以非零状态码退出，同时完整保留结果文件供诊断。
- **指标口径**：
  - 单请求 `speedup` = `recap.tokens_per_second / target.tokens_per_second`。
  - `average_accept_length` 统计每步验证命中的草稿节点数（不含已提交的 root 节点与目标模型追加的修正 token；加 1 即对应论文中的 $\tau$）。
  - `average_tokens_per_iteration` = `(generated_tokens - 1) / iterations`（不含 prefill 阶段产出的首个 token）。
- **计时边界**：包含图像编码、prefill、候选树构建、树前向验证与提交；不包含输入预处理、模型加载、KV 缓冲区预分配及 C++ 扩展编译。
- **与原论文完整实验的关系**：本入口用于可运行性验证与配对性能检查，不能直接替代原论文的固定数据集清单、请求流顺序及跨轮图像特征缓存评测器。由于 `float16` / `bfloat16` 下打包矩阵乘与逐 token 矩阵乘存在轻微浮点舍入差异，`summary.json` 会如实报告观测到的 `output_token_match_ratio`。

</details>

---

<a id="保留的算法与命名"></a>
<a id="configuration"></a>
## 算法配置与公共接口

`RecapConfig` 默认采用论文主实验配置：

| 配置项 | 默认值 | 取值范围 / 可选值 | 功能说明 |
| :--- | :---: | :---: | :--- |
| `top_k` | `8` | `>= 1` | 每个记忆键保留的预测候选宽度及树每层分支上限 |
| `depth` | `10` | `>= 1` | 候选树自根节点起的最大扩展深度 |
| `node_budget` | `63` | `>= 1` | 最佳优先转移候选节点预算（不含 root；后缀匹配可额外补充最多 `+4` 节点） |
| `suffix_tokens` | `4` | `0 .. 4` | 后缀自动机单步最多注入的连续匹配节点数 |
| `fusion` | `"prior_confidence"` | `"prior_confidence"` \| `"fixed"` | 按可用源具体度分配 `(0.70, 0.20, 0.10)` 先验并乘以 $\exp(-H(p))$，或使用 `fixed` 固定先验对照 |
| `backend` | `"python"` | `"python"` \| `"cpp"` | 免编译纯 Python 建树后端，或 C++17 PyBind11 CPU 加速后端 |

### 核心模块与运行契约

- **`RecapMemory`** — 维护跨请求持久记忆 `U` 与请求内记忆 `C` / `G`；prefill 仅初始化 `U`。所有经目标模型验证的树节点（含未提交分支）均更新预测记忆；同一次目标模型前向中，同一记忆 key 的首个预测行生效。
- **`recap_fuse()`** — 多粒度上下文预测行的具体度与熵置信度融合。
- **`build_recap_tree()`** — Python / C++ 最佳优先候选树构建、后缀延续路径注入与 4D 拓扑掩码缓存。
- **`RecapSuffixIndex`** — 仅索引当前请求 prompt 与已提交 token 的在线后缀自动机。
- **`RecapModel.recap_generate()`** — 单次目标前向验证整棵树并提交最长匹配路径与目标修正 token（亦支持 `method="target"` 同基建逐 token 对照）。
- **`RecapModel.reset_recap_cache()`** — 清空跨请求持久记忆 `U` 与拓扑缓存。

> [!WARNING]
> **解码运行约束**：当前实现面向**无 padding 输入、batch size = 1、单设备、贪心解码（Greedy）**，不支持温度或采样参数。停止条件严格沿用原评测器约定：`EOS`、`EOD` 及 tokenizer 的全部特殊 token 均为停止边界（即使出现在候选树匹配路径内部也会立即截断）。模型实例带有可变持久状态，请按顺序串行调用。

---

<a id="validation"></a>
## 目录结构与一致性验证

```text
recap/
├── assets/                   # 项目 Logo 与论文原图（方法动机 Fig. 1 与框架总览 Fig. 2）
├── examples/                 # 自包含几何示例图片与示例 JSONL 请求
├── scripts/                  # 命名 tmux 评测启动脚本（自动管理日志与 .status 状态）
├── src/recap/
│   ├── model.py              # RecapModel 封装与推测解码主循环
│   ├── config.py             # RecapConfig 参数校验与论文默认配置
│   ├── memory.py             # U/C/G 双作用域记忆与置信度加权融合
│   ├── tree.py               # 最佳优先建树、拓扑打包与贪心路径验证
│   ├── recap_tree.cpp        # 可选 C++17 (-O3) PyBind11 CPU 建树热点实现
│   ├── fast_tree.py          # C++ 扩展按需编译加载器
│   ├── suffix.py             # 请求内在线后缀自动机（RecapSuffixIndex）
│   ├── cache.py              # 支持动态扩容与非连续原位压缩的 RecapKVCache
│   ├── backbones/            # Qwen2.5-VL 与 LLaVA / LLaVA-Next 树注意力适配层
│   ├── evaluation.py         # 配对评测统计指标、哈希校验与 summary 汇总
│   └── cli.py                # 独立命令行入口（self-check / generate / evaluate）
└── tests/                    # 记忆作用域、Python/C++ 树一致性、KV 缓存与微型模型测试
```

### 运行单元测试

```bash
mkdir -p outputs
RECAP_TEST_CPP=1 python -m pytest -q --basetemp=outputs/test-tmp
```

未设置 `RECAP_TEST_CPP=1` 时自动跳过依赖编译器的 C++ 一致性测试；其余全部测试均在 CPU 上离线运行，无需下载任何模型权重。

### 一致性验证摘要

| 验证维度 | 验证范围与结果 |
| :--- | :--- |
| **自动化测试套件** | 11/11 项单元与集成测试全部通过（覆盖记忆隔离、KV 扩容压缩、中途特殊 token 截断等） |
| **双后端算法等价性** | 160 组随机树构建与 200 次后缀自动机更新与原始实验库逐项完全一致 |
| **端到端模型对齐** | `Qwen2.5-VL-7B-Instruct` 与 `LLaVA-1.6-7B` 各完成文本与图像请求验证（上限 32 tokens），均与同模型逐 token 贪心解码完全一致 |
| **独立打包验证** | 构建 wheel 并在隔离目录安装后，独立导入与 `--backend cpp` 自检全部通过 |

*（注：上述记录为独立发布版的功能与数值一致性检查，不等同于论文完整基准数据集的性能复现实验。）*

---

<a id="citation"></a>
## 引用

如果本工作对你的研究有所帮助，欢迎引用我们的论文（[arXiv:2611.05894](https://arxiv.org/abs/2611.05894)）：

```bibtex
@article{zhu2026recap,
  title   = {RECAP: Context-Aware Prediction Recycling with Request-Local and Persistent Memories for Multimodal Speculative Decoding},
  author  = {Zhu, Hengjie and Wu, Dayan and Liu, Xinze and Fu, Peng and Lin, Zheng and Wang, Weiping},
  journal = {arXiv preprint arXiv:2611.05894},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.05894}
}
```

---

## 来源说明与开源协议

本项目基于 [Apache-2.0 许可证](LICENSE) 开源。代码抽取来源说明及骨干适配模块的第三方版权声明详见 [NOTICE.md](NOTICE.md)。
