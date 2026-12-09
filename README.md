<div align="center">

<h1>
  <img src="assets/recap_logo.png" alt="RECAP Logo" width="48" align="absmiddle" />
  &nbsp;RECAP
</h1>
<p><strong>Context-Aware Prediction Recycling with Request-Local and Persistent Memories for Multimodal Speculative Decoding</strong></p>

<p>
  Hengjie Zhu<sup>1,2</sup> &middot;
  Dayan Wu<sup>1*</sup> &middot;
  Xinze Liu<sup>1,2</sup> &middot;
  Peng Fu<sup>1</sup> &middot;
  Zheng Lin<sup>1</sup> &middot;
  Weiping Wang<sup>1</sup><br />
  <sub><sup>1</sup>Institute of Information Engineering, Chinese Academy of Sciences &nbsp;&middot;&nbsp; <sup>2</sup>School of Cyber Security, University of Chinese Academy of Sciences</sub>
</p>

[![arXiv](https://img.shields.io/badge/arXiv-2611.05894-B31B1B?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.05894)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](#installation)
[![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1%20%C2%B7%20CUDA%2012.6-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#installation)
[![Transformers 4.57.1](https://img.shields.io/badge/Transformers-4.57.1-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](#installation)
[![Backends](https://img.shields.io/badge/Tree%20Engine-Python%20%7C%20C%2B%2B17%20%28--O3%29-0F766E?style=flat-square)](#configuration)
[![Backbones](https://img.shields.io/badge/VLM-Qwen2.5--VL%20%7C%20LLaVA-2563EB?style=flat-square)](#architecture)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

[Highlights](#highlights) · [Method](#architecture) · [Results](#results) · [Installation](#installation) · [Inference](#inference) · [Evaluation](#compact-evaluation) · [API](#algorithm-and-api) · [Citation](#citation)

</div>

---

> **Official Implementation** of [**RECAP** (arXiv:2611.05894)](https://arxiv.org/abs/2611.05894): a **training-free, draft-model-free** multimodal speculative decoding framework that accelerates vision-language models (VLMs) using only the target model's own verified predictions—adding **0 extra parameters** and **0 GiB GPU draft weights**.

Existing token-only prediction recycling indexes cached predictions solely by the last token, causing **condition aliasing** across distinct images and text prefixes—especially at visually sensitive decoding states. **RECAP** (*REcycling Context-Aware Predictions*) resolves this by combining a **cross-request persistent unigram memory** (`U`) with **request-local bigram and trigram memories** (`C`, `G`), fusing multi-granularity predictions via specificity priors and entropy-based confidence, expanding a best-first candidate tree augmented with suffix continuations, and verifying the entire tree in a **single target-model forward pass**.

<a id="highlights"></a>
## Key Highlights

- **Zero Training & Single-Model Footprint** — Accelerates lossless greedy VLM decoding without auxiliary draft checkpoints, distillation data, or extra GPU model memory (host proposal state ≤ 8.70 MiB at default budget).
- **Dual-Scope Multi-Granularity Memory (`U / C / G`)** — Separates lexical prefixes via 1-, 2-, and 3-token keys while isolating image-conditioned transitions in request-local `C` and `G` and retaining broad coverage in persistent `U`.
- **Specificity & Entropy-Confidence Fusion** — Ranks available `(G → C → U)` hits with priors `(0.70, 0.20, 0.10)` modulated by concentration $\exp(-H(p))$ to reinforce consensus candidates while suppressing diffuse distributions.
- **Dual-Backend Hybrid Tree Engine** — Combines best-first expansion (`node_budget=63`, `depth=10`) with request-local Suffix Automaton continuations (`+4` nodes) via a **compiler-free Python backend** or a bit-exact **C++17 (`-O3`) PyBind11 extension**.
- **Full-Tree Recycling & In-Place KV Compaction** — Recycles predictions from every verified node (including off-path branches) back into `U / C / G`, while `RecapKVCache` compacts accepted KV slots in place.

---

<a id="architecture"></a>
## Method & Architecture

### Motivation: Condition Aliasing in Multimodal Recycling

<p align="center">
  <img src="assets/recap_intro.png" alt="The role of context in multimodal prediction recycling (Paper Fig. 1)" width="85%" />
</p>
<p align="center">
  <sub><em>Figure 1 from the paper: token-only recycling conflates predictions across prefixes and images, failing most often at image-sensitive states. RECAP retrieves and fuses multi-granularity context memories.</em></sub>
</p>

### The RECAP Framework

<p align="center">
  <img src="assets/recap_overview.png" alt="The RECAP framework (Paper Fig. 2)" width="100%" />
</p>
<p align="center">
  <sub><em>Figure 2 from the paper: end-to-end speculative decoding loop spanning dual-scope context memory (A), confidence-aware fusion (B), best-first tree construction (C), suffix sequence reuse (D), and single-pass target verification (E).</em></sub>
</p>

Each speculative step runs a five-stage closed loop directly on the target VLM:

1. **(A) Dual-Scope Context Memory** — Prefill encodes the RGB image(s) and text prompt, seeding persistent unigram memory `U` from each unique prompt token's first occurrence; request-local bigram/trigram maps `C` and `G` reset per request so their entries stay implicitly conditioned on the current image.
2. **(B) Confidence-Aware Fusion** — Keys `(t-2, t-1, t)` query `G`, `C`, and `U`; available Top-8 rows are fused by specificity rank priors `(0.70, 0.20, 0.10)` weighted by inverse perplexity $\exp(-H(p))$ and renormalized.
3. **(C) Best-First Tree Construction** — Expands candidate paths prioritized by path probability modulated by empirical depth hit-masses `(0.68, 0.63, 0.50, 0.43, 0.40, 0.38)`, re-querying and fusing under each node's path context up to `node_budget=63` and `depth=10`.
4. **(D) Sequence Reuse** — A request-local suffix automaton (`RecapSuffixIndex`) over the prompt and committed history merges up to 4 contiguous continuation tokens via shared prefixes, packed with a 4D ancestral `tree_mask` and backbone-specific position IDs.
5. **(E) Target Verification & Full-Tree Recycling** — One packed target forward pass verifies all branches in parallel, commits the longest greedy-matching path plus one target-selected token, refreshes `U / C / G` from **all** evaluated nodes (including uncommitted branches), and compacts live KV buffers via `RecapKVCache`.

### Memory Scope Hierarchy

| Memory Tier | Lookup Key | Lifecycle Scope | Seeding & Update Policy | Reset Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **`G` (Trigram)** | `(t-2, t-1, t)` | Request-local | Updated from all target-verified tree nodes | Cleared automatically per request (`reset_request()`) |
| **`C` (Bigram)** | `(t-1, t)` | Request-local | Updated from all target-verified tree nodes | Cleared automatically per request (`reset_request()`) |
| **`U` (Unigram)** | `t` | Persistent across requests | Seeded at prefill + updated from all verified nodes | Explicit `model.reset_recap_cache()` (warmup / dataset boundary) |
| **`RecapSuffixIndex`** | Prompt + committed tokens | Request-local | Online suffix automaton over exact committed history | Rebuilt fresh per generation call |

### Supported VLM Backbones

| Family | Hugging Face Architecture | Default Attention | Tree Position & Mask Adapter | Blocked Visual Token |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-VL** | `Qwen2_5_VLForConditionalGeneration` | `sdpa` | 3D M-RoPE (`rope_deltas`) + 4D `tree_mask` | `config.image_token_id` |
| **LLaVA 1.5 / 1.6** | `LlavaForConditionalGeneration` | `eager` | Causal 1D offset + 4D additive `tree_mask` | `config.image_token_index` |
| **LLaVA-Next** | `LlavaNextForConditionalGeneration` | `eager` | Causal 1D offset + 4D additive `tree_mask` | `config.image_token_index` |

---

<a id="results"></a>
## Main Results

Summary of paper results (Tables 1 & 2 in [arXiv:2611.05894](https://arxiv.org/abs/2611.05894)) under greedy decoding (batch size 1, max 200 new tokens, NVIDIA A100-SXM4-80GB). **Single-Turn Avg** averages across 7 benchmarks (MMT-Bench, SEED-Bench, ScienceQA, OCRBench, ChartQA, MathVista, TextVQA; 1,000 inputs each); **MMSpec Overall** reports turn-weighted averages across 6 categories (723 turns including multi-turn dialogues).

| Backbone | Method | Single-Turn Avg $S$ ($\times$) | Single-Turn Avg $\tau$ | MMSpec Overall $S$ ($\times$) | MMSpec Overall $\tau$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Qwen2.5-VL-7B** | PLD | 1.16 | 1.16 | 1.23 | 1.22 |
| | Lookahead | 1.12 | 1.60 | 1.36 | 1.71 |
| | SAM | 1.14 | 1.35 | 1.10 | 1.24 |
| | Tree Recycling | 1.22 | 1.57 | 1.22 | 1.51 |
| | Token Recycling | 1.51 | 2.71 | 1.56 | 2.57 |
| | **RECAP (Ours)** | **1.66** | **3.02** | **1.89** | **2.77** |
| **LLaVA-1.6-7B** | PLD | 1.06 | 1.30 | 1.21 | 1.48 |
| | Lookahead | 0.79 | 1.73 | 0.92 | 1.46 |
| | SAM | 1.16 | 1.32 | 1.14 | 1.29 |
| | Tree Recycling | 1.25 | 1.55 | 1.27 | 1.56 |
| | Token Recycling | 1.37 | 2.55 | 1.43 | 2.55 |
| | **RECAP (Ours)** | **1.56** | **2.92** | **1.59** | **2.85** |

<sub><em>Note: In the paper tables, acceptance length $\tau = 1 + \bar{a}$ includes the target-selected correction token. Peak speedups reach <strong>2.19&times;</strong> on MathVista and <strong>2.09&times;</strong> on MMSpec Multi-turn (Qwen2.5-VL-7B), and <strong>1.81&times;</strong> on OCRBench and <strong>1.73&times;</strong> on MMSpec Multi-turn (LLaVA-1.6-7B).</em></sub>

---

<a id="installation"></a>
## Installation

> [!IMPORTANT]
> **Validated Environment**: Python `3.10`, PyTorch `2.7.1` / CUDA `12.6`, and Transformers `4.57.1`. `transformers==4.57.1` is pinned because packed tree attention interfaces directly with internal attention mask hooks.

Install a matching PyTorch and `torchvision` build for your CUDA platform, then install `recap-vlm` and run the offline CPU smoke check:

```bash
git clone https://github.com/Senmo996/RECAP-official-code.git recap
cd recap
python -m pip install -e .
python -m recap self-check
```

### Optional C++17 Tree Builder (Recommended for Experiments)

The pure Python tree builder works out of the box with no compiler. To enable the optimized C++17 (`-O3`) PyBind11 tree builder used in the paper's main experiments (requires a C++17 compiler and `ninja`):

```bash
python -m pip install -e '.[cpp,test]'
python -m recap self-check --backend cpp
```

- **JIT Build Cache**: Compiled automatically on first use under `outputs/cache/recap_tree/` (override via `RECAP_BUILD_DIR`). JIT compilation is strictly excluded from timed inference regions.
- **Zero-Install Execution**: Run directly from a source checkout via `PYTHONPATH=src python -m recap ...`.

---

<a id="inference"></a>
## Single-Request Inference

Provide either a local Hugging Face model directory or a Hub model ID (model weights are not bundled).

### Command-Line Interface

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

- **LLaVA / LLaVA-Next**: Pass the corresponding Hugging Face model directory to `--model` (Qwen defaults to `sdpa`; LLaVA defaults to `eager`).
- **Text-Only Requests**: Omit `--image`.
- **Hub Downloads**: Omit `--local-files-only` to allow downloading weights from Hugging Face Hub.

### Python SDK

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
print(f"Generated {result.generated_tokens} tokens at {result.tokens_per_second:.2f} tok/s")

# Clear persistent unigram memory (U) after warmup, between benchmarks,
# or whenever separate request streams require isolated memory state.
model.reset_recap_cache()
```

---

<a id="compact-evaluation"></a>
<a id="evaluation"></a>
## Paired Compact Evaluation

`recap evaluate` runs interleaved paired comparisons (`target` vs. `recap`) over an ordered JSONL manifest. Image paths are resolved relative to the JSONL file's parent directory. Each record accepts either a single-turn `prompt` or a multi-turn `messages` list formatted for the processor's chat template:

```json
{"id": "sample-1", "image": "shapes.png", "prompt": "Describe the image."}
```

Every generation call initializes fresh request-local memories (`C`, `G`, and `RecapSuffixIndex`); passing multi-turn `messages` re-encodes the conversation without reusing prior KV caches.

### Foreground Evaluation (Quick Checks)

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

### Background Evaluation via Named `tmux` Session

For long benchmark runs, use the `tmux` launcher so logs and exit statuses are reliably persisted:

```bash
PYTHON_BIN=/path/to/python bash scripts/launch_recap.sh \
  --model /path/to/Qwen2.5-VL-7B-Instruct \
  --device cuda:0 \
  --backend cpp \
  --local-files-only \
  --input /path/to/requests.jsonl \
  --output outputs/eval/my-run
```

- **Session & Log Management**: Prints `tmux_session`, `run_tag`, `launcher_log`, and `status_file` (`outputs/logs/eval/<timestamp>-recap-<pid>.*`).
- **Live Inspection**: Attach via `tmux attach -t <session>` or stop cleanly via `tmux kill-session -t <session>`.
- **Safety Guarantees**: Successful runs record `exit_code=0` in `.status`; existing `--output` directories are never overwritten.

### Evaluation Artifacts & Metrics

Between samples, the evaluator alternates execution order—`(target, recap)` on even indices, `(recap, target)` on odd indices—and clears persistent memory after warmup.

| Artifact | Key Recorded Fields |
| :--- | :--- |
| **`results.jsonl`** | Per-sample `generated_tokens`, `elapsed_seconds`, `tokens_per_second`, `speedup`, `iterations`, `average_accept_length`, `average_tokens_per_iteration`, per-step `acceptance_lengths` & `candidate_counts`, SHA-256 token hashes, `output_token_match`, and `execution_order`. |
| **`summary.json`** | `num_records`, `avg_accept_length`, `median_accept_length`, `p90_accept_length`, `max_accept_length`, `avg_tokens_per_iteration`, `avg_sample_speedup`, `median_sample_speedup`, `max_sample_speedup`, `sample_speedup_gt_1_ratio`, `accept_le_0_5_ratio`, `output_token_match_ratio`, and full run metadata. |

<details>
<summary><strong>Evaluation Protocol, Compact Output Policy & Timing Boundaries</strong></summary>

- **Compact No-Decode Default**: By default, `evaluate` neither decodes generated token IDs into text nor writes `decoded_output` to `results.jsonl`. Pass `--save-decoded-output` only when qualitative text inspection is needed.
- **Strict Token Parity Check**: With `--require-token-match`, any mismatch between paired `target` and `recap` token sequences exits with a non-zero status code after saving `results.jsonl` and `summary.json` for diagnosis.
- **Metric Definitions**:
  - Per-request `speedup` = `recap.tokens_per_second / target.tokens_per_second`.
  - `average_accept_length` counts accepted draft nodes per verification step (excluding the already-committed root token and the target correction token; adding 1 yields the paper's $\tau$).
  - `average_tokens_per_iteration` = `(generated_tokens - 1) / iterations` (excluding the initial token produced by prefill).
- **Timing Region**: Includes vision encoding, prefill, candidate tree construction, packed tree verification, and KV commitment. Excludes input preprocessing, model loading, initial KV buffer preallocation, and C++ extension compilation.
- **Scope vs. Paper Benchmarks**: This compact evaluator provides self-contained functional and paired speedup checks; it does not replace the paper's full dataset manifests, fixed benchmark request streams, or cross-turn image feature cache. Because packed matrix multiplications and token-by-token GEMVs can differ slightly under `float16` / `bfloat16` rounding, `summary.json` explicitly reports `output_token_match_ratio`.

</details>

---

<a id="algorithm-and-api"></a>
<a id="configuration"></a>
## Configuration & Public API

Default settings in `RecapConfig` match the main configuration reported in the paper:

| Parameter | Default | Valid Range / Options | Role in RECAP |
| :--- | :---: | :---: | :--- |
| `top_k` | `8` | `>= 1` | Top-$k$ prediction candidates retained per memory key and tree expansion level |
| `depth` | `10` | `>= 1` | Maximum candidate tree depth from root |
| `node_budget` | `63` | `>= 1` | Maximum best-first transition nodes (root excluded; suffix branch adds up to `+4`) |
| `suffix_tokens` | `4` | `0 .. 4` | Maximum continuation nodes appended from `RecapSuffixIndex` |
| `fusion` | `"prior_confidence"` | `"prior_confidence"` \| `"fixed"` | `(0.70, 0.20, 0.10)` rank priors × $\exp(-H(p))$, or fixed-prior control |
| `backend` | `"python"` | `"python"` \| `"cpp"` | Pure Python builder or C++17 PyBind11 CPU extension |

### Core Symbols & Runtime Contracts

- **`RecapMemory`** — Manages persistent `U` and request-local `C` / `G` tables. Prefill seeds only `U`. Every target-verified node updates `U / C / G`, including off-path nodes; within a single forward pass, the first occurrence of each key takes precedence.
- **`recap_fuse()`** — Confidence-weighted multi-order prediction fusion across available `(G, C, U)` sources.
- **`build_recap_tree()`** — Best-first transition tree construction, suffix continuation insertion, and cached 4D topology packing.
- **`RecapSuffixIndex`** — Request-local suffix automaton indexing only the prompt and committed tokens.
- **`RecapModel.recap_generate()`** — Runs single-pass packed verification (`method="recap"`) or matched-infrastructure autoregressive decoding (`method="target"`).
- **`RecapModel.reset_recap_cache()`** — Clears persistent memory `U` and cached tree topologies.

> [!WARNING]
> **Runtime Constraints**: Decoding supports **greedy generation**, **batch size 1**, **unpadded inputs**, and a **single device** (sampling arguments such as `temperature` or `top_p` are intentionally rejected). Generation halts immediately at `EOS`, `EOD`, or any tokenizer special token—even when encountered mid-path inside a verified tree. Because `RecapModel` maintains mutable KV and memory state, invoke it sequentially rather than concurrently across threads.

---

<a id="validation"></a>
## Repository Layout & Verification

```text
recap/
├── assets/                   # Project logo and paper figures (motivation Fig. 1 and framework overview Fig. 2)
├── examples/                 # Self-contained synthetic image fixture + sample JSONL requests
├── scripts/                  # Named tmux launcher with structured logs and .status files
├── src/recap/
│   ├── model.py              # RecapModel, input preparation, and speculative decoding loop
│   ├── config.py             # Validated RecapConfig dataclass
│   ├── memory.py             # Persistent U, request-local C/G, and confidence fusion
│   ├── tree.py               # Best-first tree builder, topology packing, and greedy verifier
│   ├── recap_tree.cpp        # Optional C++17 (-O3) PyBind11 tree construction hot path
│   ├── fast_tree.py          # Lazy JIT loader for the C++ extension
│   ├── suffix.py             # Request-local Suffix Automaton (RecapSuffixIndex)
│   ├── cache.py              # Rewindable RecapKVCache with live capacity growth & compaction
│   ├── backbones/            # Qwen2.5-VL (3D M-RoPE) and LLaVA / LLaVA-Next tree adapters
│   ├── evaluation.py         # Paired metrics, SHA-256 digests, and summary aggregation
│   └── cli.py                # Standalone CLI (self-check / generate / evaluate)
└── tests/                    # Memory scope, tree backend parity, cache, and tiny-model tests
```

### Running the Test Suite

```bash
mkdir -p outputs
RECAP_TEST_CPP=1 python -m pytest -q --basetemp=outputs/test-tmp
```

Omitting `RECAP_TEST_CPP=1` skips compiler-dependent C++ parity checks; all remaining tests execute offline on CPU without downloading model weights.

### Verification Summary

| Verification Dimension | Scope & Result |
| :--- | :--- |
| **Automated Test Suite** | 11/11 unit and integration tests passing on CPU and C++ backends |
| **Algorithmic Parity** | 160 randomized tree constructions and 200 suffix automaton updates bit-exact with original implementation |
| **End-to-End VLM Parity** | `Qwen2.5-VL-7B-Instruct` and `LLaVA-1.6-7B` verified on text + image prompts (up to 32 tokens), matching greedy `target` decoding token-for-token |
| **Packaging Check** | Built wheel verified in an isolated environment for standalone `import recap` and `--backend cpp` self-checks |

*(Note: Verification checks validate functional and algorithmic equivalence rather than reproducing full-scale benchmark timing runs.)*

---

<a id="citation"></a>
## Citation

If you find RECAP useful in your research, please consider citing our paper ([arXiv:2611.05894](https://arxiv.org/abs/2611.05894)):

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

## Provenance & License

Released under the [Apache-2.0 License](LICENSE). Source provenance, extraction notes, and third-party copyright notices for adapted backbone modules are documented in [NOTICE.md](NOTICE.md).
