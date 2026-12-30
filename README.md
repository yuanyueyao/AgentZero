<div align="center">

<h1>AgentZero: Recursive Environment–Agent Co-Evolution from Zero Data</h1>

<p>
  <strong>A single pretrained language model autonomously builds and solves its own interactive POMDP worlds from zero human-curated data.</strong>
</p>

<p>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.4+-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://github.com/yuanyueyao/AgentZero/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-237F78" alt="MIT License"></a>
  <a href="#-quick-start"><img src="https://img.shields.io/badge/Tests-CPU%20Smoke%20Verified-1B7837" alt="CPU Smoke Verified"></a>
</p>

<p>
  <a href="#-overview">Overview</a> •
  <a href="#-framework">Framework</a> •
  <a href="#-main-results">Main Results</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-training--ablations">Training</a> •
  <a href="#-evaluation">Evaluation</a> •
  <a href="#-citation">Citation</a>
</p>

</div>

---

<p align="center">
  <img src="assets/teaser.png" alt="AgentZero paradigm comparison and benchmark gains" width="66%">
</p>

## 🌟 Overview

Training LLM agents conventionally relies on human-built simulators, curated tasks, demonstrations, and hand-crafted verifiers. **AgentZero** removes this human data dependency through **zero-data recursive environment–agent co-evolution**:

- **Zero External Data & Zero Seed Worlds:** Training starts directly from a pretrained base model (e.g., `Qwen3-4B/8B-Base`, `OctoThinker-8B`, `LLaMA-3.1-8B`) and an empty environment pool ($\mathcal{P}_0 = \emptyset$).
- **Information Asymmetry as a Learning Engine:** Under partial observability, a model can specify a self-contained executable Python POMDP with complete knowledge of its hidden state while still finding the task challenging to solve over multi-turn interaction when that code and internal state remain hidden.
- **Single Shared Policy, Two Alternating Roles:** One model with a single shared LoRA adapter alternates between a **Builder** ($\pi_\theta^{\mathrm{env}}$) that synthesizes Gym-style executable environments and an **Agent** ($\pi_\theta^{\mathrm{agent}}$) that learns via multi-turn RLVR (GRPO) with observation masking.
- **Broad Zero-Shot Generalization:** Across **16 unseen benchmarks**, AgentZero improves average interactive performance by **+9.71 pp** on `Qwen3-4B-Base` and **+9.95 pp** on `Qwen3-8B-Base` after 5 rounds (and reaches **30.10%** at Round 8 on 8B), outperforms a static external teacher pool (`DeepSeek-V4-Pro`), transfers to mathematical reasoning, and preserves general knowledge.

<p align="center">
  <img src="assets/pomdp_example.png" alt="Self-built Gym-style POMDP and information boundary" width="66%">
</p>

---

## 🧩 Framework

<p align="center">
  <img src="assets/framework.png" alt="AgentZero three-phase recursive co-evolution framework" width="100%">
</p>

Each co-evolution round $k$ alternates cleanly across three phases with a single shared set of model parameters $\theta$:

| Phase | Role | Objective & Mechanism | Key Modules |
| :--- | :--- | :--- | :--- |
| **Phase 1: Builder Training** | Builder ($\pi_\theta^{\mathrm{env}}$) | Optimizes environment generation via GRPO with a composite reward: **Staged Contract Reward** (progressive format/AST/reset/step validity) + **Learnability Reward** ($4\bar{s}(1-\bar{s})$ over $K$ frozen-Agent probes, peaking at $\bar{s}=0.5$) − **Repetition Penalty** (token-set Jaccard cluster penalty). | [`training/alternating/train.py`](training/alternating/train.py)<br>[`training/self_play/format_reward.py`](training/self_play/format_reward.py)<br>[`training/coevolve_v05/diversity.py`](training/coevolve_v05/diversity.py) |
| **Phase 2: Curriculum Construction** | Frozen Builder & Agent | Generates fresh candidates, validates them in a restricted Python AST sandbox (blocking filesystem, network, and arbitrary imports), deduplicates by code & public prompt hashes, and retains only error-free mixed-outcome worlds ($0 < \bar{s} < 1$). | [`training/gym_style/runtime.py`](training/gym_style/runtime.py)<br>[`training/gym_style/admission.py`](training/gym_style/admission.py)<br>[`agent_zero/restricted_python.py`](agent_zero/restricted_python.py) |
| **Phase 3: Agent Training** | Agent ($\pi_\theta^{\mathrm{agent}}$) | Collects fresh multi-turn rollout groups over $\mathcal{P}_k$ and optimizes the Agent via GRPO with observation-token masking and verifiable terminal success and per-turn formatting / environment-accepted tool feedback ($0.8\,s(\tau) + 0.1\,\bar{f} + 0.1\,\bar{a}$). | [`training/coevolve_v04/rollout.py`](training/coevolve_v04/rollout.py)<br>[`training/self_play/torch_ops.py`](training/self_play/torch_ops.py) |

---

## 📊 Main Results

### 1. Zero-Shot Generalization Across 16 Unseen Benchmarks

All self-evolving baselines are reproduced from the exact same `Qwen3-4B-Base` and `Qwen3-8B-Base` checkpoints under an identical evaluation protocol (greedy decoding, zero training overlap).

| Backbone / Method | ALFWorld | WebShop | TextCraft | TWC | TW-Simp | Crafter | **Agent AVG (6)** | Gen. AVG (5) | Math AVG (5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-4B-Base`** | | | | | | | | | |
| Base Model | 3.73 | 4.80 | 2.00 | 27.63 | 6.74 | 3.45 | 8.06 | 75.00 | 18.74 |
| Absolute Zero (AZR) | 5.97 | 5.20 | 3.00 | 30.57 | 1.47 | 3.18 | 8.23 | **75.22** | 20.15 |
| R-Zero | 4.48 | 4.80 | 3.00 | 28.54 | 2.61 | 5.00 | 8.07 | 75.17 | 19.91 |
| R-Diverse | 4.48 | 5.80 | 1.00 | 25.55 | 4.42 | 3.73 | 7.50 | 75.06 | 19.27 |
| Agent0 | 5.22 | 4.40 | 1.00 | 36.29 | 7.71 | 4.09 | 9.79 | 75.15 | 19.79 |
| SPADE-Games | 5.22 | 3.60 | **4.00** | 35.37 | 5.76 | 5.73 | 9.95 | 74.95 | 19.41 |
| **AgentZero (Ours)** | **11.19** | **13.00** | 3.00 | **46.31** | **26.29** | **6.82** | **17.77** *(+9.71)* | 74.95 | **21.86** |
| *Qwen3-4B (Post-trained Ref.)* | *11.94* | *34.80* | *51.00* | *53.12* | *63.55* | *5.82* | *36.71* | *73.51* | *43.57* |
| **`Qwen3-8B-Base`** | | | | | | | | | |
| Base Model | 6.72 | 6.40 | 10.00 | 55.57 | 14.69 | 4.82 | 16.37 | 78.92 | 23.65 |
| Absolute Zero (AZR) | 5.97 | 8.00 | 11.00 | 55.40 | 17.70 | **5.82** | 17.32 | 78.61 | 21.86 |
| R-Zero | 6.72 | 7.40 | 3.00 | 52.40 | 14.74 | 4.36 | 14.77 | 78.75 | **25.82** |
| R-Diverse | 5.97 | 5.60 | 0.00 | 54.20 | 13.59 | 4.91 | 14.05 | 78.56 | 25.47 |
| Agent0 | 4.48 | 9.00 | 5.00 | 52.88 | 16.28 | 4.73 | 15.40 | **79.20** | 24.96 |
| SPADE-Games | 11.19 | 8.40 | 5.00 | 56.78 | 10.94 | 5.09 | 16.23 | 78.63 | 23.76 |
| **AgentZero (Ours)** | **16.42** | **15.80** | **14.00** | **60.23** | **45.91** | 5.55 | **26.32** *(+9.95)* | 78.84 | 24.09 |
| *Qwen3-8B (Post-trained Ref.)* | *35.07* | *18.60* | *55.00* | *72.61* | *77.36* | *2.45* | *43.52* | *77.72* | *46.17* |

### 2. Adaptive Co-Evolution vs. Static External Teacher & Cross-Family Transfer

<table>
<tr>
<td valign="top" width="50%">

**Ablations & External Teacher (6-Suite Agent AVG)**

| Method | 4B AVG | 8B AVG |
| :--- | :---: | :---: |
| **AgentZero (Ours)** | **17.77** | **26.32** |
| ├ w/o Learnability Bonus | 13.94 | 21.44 |
| ├ w/o Dynamic Refresh | 9.96 | 21.85 |
| └ Static Teacher Pool (`DeepSeek-V4-Pro`) | 10.38 | 19.20 |
| Base Model | 8.06 | 16.37 |

</td>
<td valign="top" width="50%">

**Cross-Family Generalization (Llama Backbones)**

| Backbone | Agent (6) | Gen. (5) | Math (5) |
| :--- | :---: | :---: | :---: |
| `OctoThinker-8B` (0-shot) | 8.71 | **75.27** | 15.30 |
| **+ AgentZero** | **18.16** | 75.20 | **16.77** |
| `LLaMA-3.1-8B` (1-shot fmt) | 1.16 | **74.80** | **7.54** |
| **+ AgentZero** | **21.73** | 74.25 | 7.21 |
| `OctoThinker-3B` (1-shot fmt) | 0.47 | 61.26 | 10.49 |
| **+ AgentZero** | **1.40** | **61.45** | **11.04** |

</td>
</tr>
</table>

### 3. Scaling Behavior & Co-Evolution Dynamics

Extending co-evolution to 8 rounds reveals scale-dependent scaling trajectories (8B rises to **30.10%** at Round 8 while 4B peaks at **21.87%** at Round 6) and a fundamental long-term challenge: **learnability-driven curriculum specialization** (semantic diversity `Vendi@100` declines from `23.3` → `15.9` → `8.8` as single-`move` worlds rise from `21.6%` → `31.7%` → `63.5%`).

<p align="center">
  <img src="assets/scaling.png" alt="Iteration scaling and per-suite divergence across 8 rounds" width="96%">
</p>

<p align="center">
  <img src="assets/specialization.png" alt="Curriculum specialization in 2D t-SNE semantic space across rounds" width="96%">
</p>

---

## 📁 Repository Structure

```text
AgentZero/
├── assets/                                 # Paper figures for README display
├── configs/
│   └── protocol_default.json               # Exact default hyperparameters (Table 4)
├── prompts/
│   ├── m_environment_gym_style_wire_v3.md  # Verbatim Builder prompt (Appendix F)
│   └── m_agent_required_think_v2.md        # Verbatim Agent prompt (Appendix F)
├── agent_zero/                             # Restricted Python AST sandbox, validator, worker
├── training/
│   ├── alternating/                        # Main 3-phase co-evolution loop (train.py, core.py, ...)
│   ├── gym_style/                          # Gym-style class lowering, runtime, admission probe
│   ├── self_play/                          # GRPO trainer, vLLM backend, staged contract rewards
│   ├── coevolve_v04/                       # Restricted interpreter and multi-turn rollout engine
│   ├── coevolve_v05/                       # Jaccard repetition penalty, diagnostics, pool selection
│   ├── eval_alfworld_required_think_budget.py
│   ├── eval_webshop_native_required_think_budget.py
│   ├── eval_gsm8k.py
│   └── protocol_*_service.py               # Frozen vLLM evaluation service wrappers
├── tests/
│   └── test_smoke.py                       # Standalone CPU smoke tests (sandbox, rewards, prompts)
├── requirements.txt
└── LICENSE
```

---

## 🚀 Quick Start

### 1. Environment Setup

```bash
git clone https://github.com/yuanyueyao/AgentZero.git
cd AgentZero

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Hardware Note:** Full co-evolution training uses a single CUDA GPU (80 GB VRAM recommended for 8B) with `vllm`, `torch`, `transformers`, and `peft`. Benchmark packages (`alfworld`, `web_agent_site`) are only required when running those external evaluators.

### 2. Standalone CPU Smoke Test

Verify the restricted Python sandbox, Gym-style class lowering & execution, admission probe, monotonic staged contract reward, Jaccard repetition penalty, and role prompts on CPU in under 1 second:

```bash
python3 -m unittest discover -s tests -v
```

---

## 🏋️ Training & Ablations

1. Copy [`configs/protocol_default.json`](configs/protocol_default.json) to `<RUN_DIR>/protocol.json` and fill in:
   - `"model"`: local path to the pretrained base model (e.g., `Qwen3-8B-Base` or `Qwen3-4B-Base`),
   - `"tokenizer"`: local path to the input tokenizer with protocol tags tokenized as plain text,
   - `"source_sha256"`: optional SHA-256 map for strict source pinning (or `{}`).
2. Create an empty exclusion manifest at `<RUN_DIR>/inputs/exclusions.json`:
   ```json
   {"codes": [], "prompts": []}
   ```
3. Compute the protocol digest and launch recursive co-evolution:

```bash
PROTO_SHA=$(sha256sum <RUN_DIR>/protocol.json | awk '{print $1}')
CUDA_VISIBLE_DEVICES=0 python3 training/alternating/train.py \
    --run <RUN_DIR> \
    --protocol-sha256 "${PROTO_SHA}"
```

### Key Ablation Switches (`protocol.json`)

| Variant | Configuration in `protocol.json` |
| :--- | :--- |
| **AgentZero (Full)** | `"ablation": {"remove_agent_answer_reward": false}`, `"fixed_agent_pool": null` |
| **w/o Learnability Bonus** | `"ablation": {"remove_agent_answer_reward": true}` |
| **w/o Dynamic Refresh** | `"fixed_agent_pool": "<PATH_TO_ROUND1_POOL_JSON>"` |

---

## 🧪 Evaluation

All 16 evaluation suites are strictly held out from co-evolution training and evaluated with deterministic greedy decoding (`temperature=0.0`, `top_p=1.0`) under the exact `<think>` + `<tool_call>` protocol:

- **ALFWorld:** [`training/eval_alfworld_required_think_budget.py`](training/eval_alfworld_required_think_budget.py)
- **WebShop:** [`training/eval_webshop_native_required_think_budget.py`](training/eval_webshop_native_required_think_budget.py)
- **GSM8K:** [`training/eval_gsm8k.py`](training/eval_gsm8k.py)
- **Frozen vLLM Solver Services:** [`training/protocol_tool_solver_service.py`](training/protocol_tool_solver_service.py), [`training/protocol_gsm8k_native_service.py`](training/protocol_gsm8k_native_service.py)

---

## 📝 Citation

If you find **AgentZero** useful in your research, please consider citing our work:

```bibtex
@article{agentzero2026,
  title   = {AgentZero: Recursive Environment--Agent Co-Evolution from Zero Data},
  author  = {Anonymous Authors},
  journal = {ACL ARR Submission},
  year    = {2026}
}
```

## 📄 License

This repository is released under the [MIT License](LICENSE).
