# MatCalc-Agent

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Version: v0.3.0](https://img.shields.io/badge/Version-v0.3.0-informational.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MCP Tools: 6](https://img.shields.io/badge/MCP%20Tools-6-purple.svg)](mcp_server/SKILL.md)
[![Tests: 42/42](https://img.shields.io/badge/Tests-42%2F42-brightgreen.svg)](tests/)
[![Offline Eval: 28/28 (100%)](https://img.shields.io/badge/Offline%20Eval-28%2F28%20(100%25)-brightgreen.svg)](evals/EVAL_REPORT.md)

**AI-Driven DFT / VASP Automation, Diagnostics KB, Safe Patching, OER CHE Energetics & MCP Server**

> **中文简介**：`MatCalc-Agent` 是面向计算材料学（DFT / VASP / Slurm）与高熵金属有机框架（High-Entropy MOFs）、电催化（OER）研究场景的轻量级自动化工具链与 MCP Agent 后端。项目以纯 Python 3.13 精简依赖构建，打通「结构准备与多步衔接 → 共用账号安全 Slurm 串联 → `OUTCAR`/`vasprun.xml`/VASPKIT 解析与报错知识库诊断 → Unified Diff 预览与显式确认后安全改参 → 出版级 TDOS/PDOS 绘图 → OER 四步自由能（CHE）与理论过电位计算 → 下游 ML 特征导出与批量聚合 → 离线自动化评测集」全链路。
>
> **English Summary**: `MatCalc-Agent` is a lightweight, zero-bloat Python 3.13 toolkit and Model Context Protocol (MCP) server for automated VASP/Slurm workflows (tailored to High-Entropy MOFs and OER electrocatalysis). It provides safe multi-step workflow preparation (`relax -> scf -> dos`), shared-HPC-safe Slurm pipeline generation, local VASP error diagnostics KB, two-step diff-preview & explicitly confirmed `INCAR` patching, publication-grade TDOS/PDOS plotting, CHE 4-step OER overpotential analysis, ML feature export & dataset summarization, and a deterministic offline evaluation suite.

---

## Architecture / 架构流程

```mermaid
flowchart LR
    S["Structure (POSCAR / CIF)"] --> P1["prepare_vasp_step\n(relax -> scf -> dos)"]
    P1 --> SL["generate_slurm_pipeline\n(run_all.sh, Job-ID isolated)"]
    SL --> HPC["HPC Slurm Execution\n(Manual / User-controlled)"]
    HPC --> P2["parse_vasp_calc\n(OUTCAR / vasprun.xml / VASPKIT)"]
    P2 --> KB["diagnostics_kb.py\n(6 Fingerprints + HE-MOF/OER)"]
    KB --> DIFF["propose_incar_patch\n(confirmed=False: Diff Preview)"]
    DIFF -->|"Explicit Confirmation\n(confirmed=True)"| PATCH["Safe Patched INCAR\n(output_dir or .bak + Pure LF)"]
    P2 --> PLOT["plot_vasp_dos\n(TDOS / PDOS + d-band center)"]
```

---

## MCP Tools Quick Reference / 6 个核心 MCP Tool 速查表

| # | Tool Name | Core Responsibility | Safety Gate / Key Contract |
| :-: | :--- | :--- | :--- |
| 1 | `prepare_vasp_step` | 生成 `POSCAR`/`INCAR`/`KPOINTS`/`POTCAR.spec`/`sub.sh`，支持 `relax -> scf -> dos` 衔接 | 默认 `overwrite=False` 原子防覆盖；`CONTCAR` 缺失/损坏自动回退 `POSCAR`；检测 `CHGCAR` |
| 2 | `parse_vasp_calc` | 解析计算目录、`OUTCAR`、`vasprun.xml` 或 VASPKIT `TDOS.dat`/`PDOS_*.dat` | 纯只读；自动附带 6 类报错诊断与 `kb_matches`（含 `NBANDS` 动态 `ceil(N*1.2)` 建议） |
| 3 | `plot_vasp_dos` | 绘制出版级 TDOS/PDOS 图（PNG/PDF），自动计算带隙与 d 带中心 $\varepsilon_d$ | 自动对齐 $E - E_{\mathrm{F}} = 0\ \text{eV}$，支持自旋极化镜像绘制 |
| 4 | `generate_slurm_pipeline` | 生成三步串联脚本 `run_all.sh` | 仅使用 `sbatch --parsable` + `squeue -h -j "$JOB_ID"`，严禁 `squeue -u`/`scancel -u` |
| 5 | `propose_incar_patch` | 基于 `OUTCAR` 诊断或显式键值生成 Unified Diff 并在确认后安全写入 `INCAR` | 默认 `confirmed=False` 仅预览不写盘；支持独立 `output_dir` 或原地 `.bak` 自动备份 |
| 6 | `compute_oer_overpotential` | 基于 CHE 模型计算 OER 四步自由能 $\Delta G_1\text{--}\Delta G_4$、决速步（PDS）与理论过电位 $\eta$ | 纯内存只读计算，支持自定义 `zpe_tds_corr`、电极电位 $U$ 与 pH |

---

## Safety Guardrails / 核心安全红线

1. **Shared-Account Slurm Isolation（多人共用超算隔离）**：生成的 `run_all.sh` 严格按 `sbatch --parsable` 返回的精确 `$JOB_ID` 轮询（`squeue -h -j "$JOB_ID"`），严禁出现 `squeue -u` / `scancel -u`；工具绝不自动登录超算或在登录节点跑计算。
2. **Two-Step Explicit Confirmation（两段式显式确认门禁）**：诊断阶段与写盘严格解耦；CLI 必须同时传 `--apply --confirm`、MCP 必须显式传 `confirmed=True` 才允许写入 `INCAR`，且优先推荐写入独立 `output_dir`；原地修改默认自动生成防重名 `.bak` 备份。
3. **Atomic Overwrite Protection（原子防覆盖）**：所有输入与脚本生成默认 `overwrite=False`，存在目标冲突时在写入任何文件之前直接抛出 `FileExistsError`。
4. **Pure Linux LF（全仓纯 `\n` 换行）**：所有生成的 VASP 输入文件、`sub.sh`、`run_all.sh` 及项目源码均强制 UTF-8 + LF（`\n`），杜绝 Windows CRLF 导致超算 `sbatch` 报错。

---

## Quick Start / 一键命令

### 1. Environment / 安装环境
```bash
# Minimal stdlib core (diagnostics, patcher, pipeline, MCP check, evals) works on Python 3.10+
# Optional full dependencies (CIF/XYZ parsing & DOS plotting):
pip install -r requirements.txt
```

### 2. CLI Commands / 常用 CLI
```bash
# Prepare initial calculation or next step (relax -> scf -> dos)
python -m matcalc_m1 prepare -s POSCAR -o ./01_relax --task oer_slab
python -m matcalc_m1 next-step --prev-dir ./01_relax -o ./02_scf --target-step scf
python -m matcalc_m1 pipeline -o ./run_all.sh --relax-dir 01_relax --scf-dir 02_scf --dos-dir 03_dos

# Read-only OUTCAR diagnosis & KB search
python -m matcalc_m1 diagnose --outcar ./02_scf/OUTCAR --json

# Safe INCAR patch: preview diff first (default read-only), then apply with explicit --apply --confirm
python -m matcalc_m1 patch-incar --incar ./02_scf/INCAR --from-diag ./02_scf/OUTCAR --output-dir ./02_scf_patched
python -m matcalc_m1 patch-incar --incar ./02_scf/INCAR --from-diag ./02_scf/OUTCAR --output-dir ./02_scf_patched --apply --confirm

# Plot publication-grade TDOS / PDOS
python -m matcalc_m1 plot-dos ./03_dos --output ./dos.png --elements Fe Co O --orbital d --d-band-center --d-band-element Fe

# Compute 4-step OER CHE free energies & theoretical overpotential
python -m matcalc_m1 oer-summary --input ./examples/oer_sample_energies.json

# Export parsed DFT features to JSONL / CSV for downstream ML / GNN pipelines
python -m matcalc_m1 export-features --input ./02_scf --output ./features.jsonl --format jsonl
```

### 3. MCP Server / MCP 服务自检与启动
```bash
python -m mcp_server.server --check
python -m mcp_server.server --list-tools
# Start stdio MCP server (requires `pip install mcp`)
python -m mcp_server.server
```

### 4. End-to-End Offline Demo / 离线端到端演示
```bash
python examples/demo_he_mof_workflow.py --output-dir ./examples/demo_output
```

![Synthetic HE-MOF OER Slab TDOS / PDOS Demo](docs/assets/dos_demo.png)

> *Figure: Publication-grade spin-polarized TDOS/PDOS with automated Fe $d$-band center ($\varepsilon_d$) annotation generated offline by `examples/demo_he_mof_workflow.py`.*
> *图注：由离线 Demo 脚本针对脱敏合成高熵 MOF/OER 表面体系自动绘制的自旋极化 TDOS/PDOS 与 Fe $d$ 带中心（$\varepsilon_d$）标注效果图。*

### 5. Offline Eval Suite & Unit Tests / 离线评测与单测
```bash
python -m evals.run_eval
python -m unittest discover -s tests -v
```

---

## M4 Offline Evaluation Summary / M4 离线评测实测摘要

评测集定义见 [evals/cases.json](evals/cases.json)，完整自动生成报告见 [evals/EVAL_REPORT.md](evals/EVAL_REPORT.md)：

| Eval Dimension | Cases | Passed | Pass Rate | Covered Capabilities |
| :--- | :---: | :---: | :---: | :--- |
| `kb_diagnostics` | 10 | 10 | 100.00% | 6 类报错指纹、动态 `NBANDS` 计算与回退、高熵 MOF / 3d 自旋 / OER Slab KB 检索 |
| `patcher_safety` | 7 | 7 | 100.00% | 只读 Diff、`confirmed=False` 拦截、`output_dir` 防覆盖、原地 `.bak`、纯 LF、MCP 两段门禁 |
| `workflow_transition` | 6 | 6 | 100.00% | `relax` 生成、原子防覆盖、`CONTCAR` 优先/缺失/空文件回退、`CHGCAR` 与 `ICHARG=11` 校验 |
| `slurm_isolation` | 5 | 5 | 100.00% | `sbatch --parsable`、`squeue -h -j`、禁用 `squeue -u`/`scancel -u`、`POTCAR.spec` 提醒 |
| **Total** | **28** | **28** | **100.00%** | **纯标准库离线确定性验证** |

---

## Project Layout / 目录结构

```text
MatCalc-Agent/
├── README.md
├── LICENSE
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── .github/
│   └── workflows/
│       └── ci.yml          # GitHub Actions CI (Python 3.11 & 3.13)
├── docs/
│   └── assets/
│       └── dos_demo.png    # Demo TDOS/PDOS rendered preview
├── matcalc_m1/
│   ├── generator.py        # Structure I/O, VASP/Slurm generation, next-step & overwrite guard
│   ├── pipeline.py         # Shared-account-safe 3-step Slurm run_all.sh generator
│   ├── parser.py           # OUTCAR / vasprun.xml / VASPKIT parser + error diagnostics + dynamic NBANDS
│   ├── diagnostics_kb.py   # Pure-Python VASP error & HE-MOF/OER convergence KB
│   ├── patcher.py          # Read-only unified diff preview & confirmed safe INCAR patcher
│   ├── plotter.py          # Publication-grade TDOS/PDOS plotting & d-band center
│   ├── oer_energetics.py   # CHE 4-step OER free energies (dG1-dG4) & theoretical overpotential
│   ├── exporter.py         # Lightweight JSONL/CSV ML feature exporter & dataset summarizer
│   └── cli.py              # Unified CLI (prepare / next-step / pipeline / parse / plot-dos / diagnose / patch-incar / export-features / oer-summary)
├── mcp_server/
│   ├── server.py           # 6-tool MCP server (stdio + pure-Python registry & self-check)
│   └── SKILL.md            # Agent usage & safety guide
├── evals/
│   ├── cases.json          # 28 structured offline evaluation cases
│   ├── run_eval.py         # Pure-stdlib eval runner
│   ├── eval_report.json    # Machine-readable eval report
│   └── EVAL_REPORT.md      # Human-readable eval report
├── examples/
│   ├── demo_he_mof_workflow.py  # Offline end-to-end HE-MOF OER workflow demo
│   ├── case_study_template.md   # Sanitized real-case reproducibility template
│   └── oer_sample_energies.json # Sanitized synthetic OER energies sample
└── tests/
    ├── test_m1_smoke.py
    ├── test_m2_workflow_and_mcp.py
    ├── test_m2_pipeline_and_cli.py
    ├── test_m3_kb_and_patcher.py
    ├── test_m4_eval_and_demo.py
    ├── test_m5_release_hygiene.py
    ├── test_m6_light_export.py
    └── test_m7_oer_and_dataset.py
```
