# MatCalc-Agent MCP Server Skill Guide

本指南面向调用 `MatCalc-Agent` MCP Server（`python -m mcp_server.server`）的 Agent 与开发者，说明 6 个核心 Tool 的职责边界、标准工作流顺序以及高危防错约束。

---

## 1. 核心 Tool 清单

### 1.1 `prepare_vasp_step`
- **适用场景**：
  - 首次搭建 VASP 计算目录（传 `structure_path` + `task`，支持 `relax` / `scf` / `dos` / `oer_slab`）。
  - 多步工作流衔接（传 `prev_dir` + `next_step`，例如 `relax -> scf`、`scf -> dos`）。
- **关键输入**：
  - `output_dir`（必填）：目标计算目录。
  - `structure_path`（首次模式）或 `prev_dir`（衔接模式），二选一。
  - `task` / `next_step`：计算预设或下一步名称。
  - `overwrite`（默认 `False`）：防覆盖开关。
  - `user_incar_settings`：任意 `INCAR` 键值覆盖字典（如 `{"NEDOS": 4001, "ISMEAR": 0}`）。
  - 常用 Slurm 参数：`job_name`、`partition`、`nodes`、`ntasks_per_node`、`walltime`、`vasp_cmd`。
- **关键输出**：
  - `files`：`POSCAR`、`INCAR`、`KPOINTS`、`POTCAR.spec`、`sub.sh` 的路径映射。
  - 衔接模式额外返回 `structure_source`、`used_fallback`、`chgcar_ready`、`notes`。

### 1.2 `parse_vasp_calc`
- **适用场景**：
  - 解析完整计算目录（自动发现 `OUTCAR`、`vasprun.xml` 或 VASPKIT `TDOS.dat`）。
  - 单独解析 `OUTCAR`（收敛状态、能量、受力、磁矩、VASP 报错指纹）、`vasprun.xml` 或 `TDOS.dat`。
- **关键输入**：`target_path`（必填）、`use_pymatgen`（默认 `True`）、`output_json`（可选）。
- **关键输出**：JSON 友好字典，包含 `target_type` 以及 `outcar` / `dos` 结构化结果；当存在 `OUTCAR` 时自动附带只读诊断列表 `diagnostics`（调用 `diagnose_vasp_errors`，覆盖 `ZBRENT`、`EDDDAV`、`Sub-Space-Matrix`、`BRMIX`、`SGRCON`、`TOO FEW BANDS` 6 类指纹的 `INCAR` 修复建议，严禁在诊断阶段自动改写文件）。

### 1.3 `plot_vasp_dos`
- **适用场景**：
  - 将 `vasprun.xml`、VASPKIT 目录（含 `TDOS.dat` / `PDOS_*.dat`）或 `parse_vasp_calc` 导出的 JSON 绘制为出版级 TDOS/PDOS 图（PNG/PDF）。
- **关键输入**：`source_path`、`output_path`（必填）；可选 `elements`、`orbital`（`tot`/`s`/`p`/`d`/`f`）、`xlim`、`ylim`、`sigma`、`dpi`、`show_d_band_center`、`d_band_element`、`title`。
- **关键输出**：`output_path`、`efermi_ev`、`band_gap_ev`、`is_spin_polarized`、`elements_available`、`elements_plotted`、`d_band_element`、`d_band_center_ev`。

### 1.4 `generate_slurm_pipeline`
- **适用场景**：
  - 在三步目录（`relax` / `scf` / `dos`）准备完毕后，生成适用于**多人共用 Slurm 账号**的总控串联脚本 `run_all.sh`。
- **关键输入**：`output_path`（默认 `run_all.sh`）、`relax_dir`、`scf_dir`、`dos_dir`、`poll_interval_s`、`timeout_s`、`run_vaspkit`、`fallback_poscar_on_empty_contcar`、`overwrite`（默认 `False`）。
- **关键输出**：`output_path`、各步目录配置、轮询与超时参数及安全提示 `notes`。
- **安全红线**：脚本仅通过 `sbatch --parsable` 提取当前作业 `JOB_ID` 并使用 `squeue -h -j "$JOB_ID"` 轮询，严禁使用 `squeue -u`；自动在步骤间校验 `CONTCAR`/`CHGCAR` 非空，且绝不实际执行 `sbatch` 或在登录节点跑计算。

### 1.5 `propose_incar_patch`
- **适用场景**：
  - 基于 `OUTCAR` 报错诊断（`from_outcar_path`）或显式参数字典（`updates`），对现有 `INCAR` 生成统一 Diff 预览，并在用户显式确认后安全落盘。
- **关键输入**：`incar_path`（必填）、`updates`（可选）、`from_outcar_path`（可选）、`output_dir`（优先推荐独立输出目录）、`confirmed`（默认 `False`）、`backup`（默认 `True`）、`overwrite`（默认 `False`）。
- **两段式确认门禁**：
  - 默认 `confirmed=False` 时，**仅执行纯只读 Diff 预览**，返回 `applied=False`、`requires_confirmation=True`、`diff`、`changed_keys`、`added_keys`，绝不写盘；
  - 必须先向用户展示 `diff` 并征得确认，再显式传入 `confirmed=True` 落盘；若未提供 `output_dir`，默认自动在同目录生成带时间戳的 `.bak` 备份文件后才写入纯 LF `INCAR`。

### 1.6 `compute_oer_overpotential`
- **适用场景**：
  - 基于已收敛 DFT 电子能（`slab` / `oh` / `o` / `ooh` / `h2o` / `h2`）计算 CHE 模型下的 OER 四步反应自由能（$\Delta G_1 \text{--} \Delta G_4$）、决速步（PDS）与理论过电位 $\eta = \max(\Delta G_i^0)/e - 1.23\ \text{V}$。
- **关键输入**：`energies_ev`（必填）、`zpe_tds_corr`（可选）、`u_electrode_v`（默认 `0.0`）、`ph`（默认 `0.0`）、`label`、`include_markdown`（默认 `False`）。
- **只读契约**：纯内存计算，绝不写入任何本地文件。

---

## 2. 典型 `relax -> scf -> dos` 调用顺序

1. **结构优化 (`relax`)**：
   - 调用 `prepare_vasp_step(structure_path="POSCAR", output_dir="01_relax", task="relax")`。
   - 上传至超算提交作业，完成后调用 `parse_vasp_calc(target_path="01_relax")` 检查 `converged_ionic == True` 且 `errors == []`。
2. **静态自洽 (`scf`)**：
   - 调用 `prepare_vasp_step(prev_dir="01_relax", output_dir="02_scf", next_step="scf")`。
   - 确认输出中 `LCHARG = .TRUE.`（默认预设已开启），提交作业并等待收敛。
3. **非自洽态密度 (`dos`)**：
   - 调用 `prepare_vasp_step(prev_dir="02_scf", output_dir="03_dos", next_step="dos")`。
   - 检查返回的 `chgcar_ready` 与 `notes`；在超算提交前复制 `02_scf/CHGCAR` 到 `03_dos/CHGCAR`。
4. **解析与绘图**：
   - 调用 `parse_vasp_calc(target_path="03_dos")` 验证完成与无报错。
   - 调用 `plot_vasp_dos(source_path="03_dos/vasprun.xml", output_path="03_dos/dos.png", elements=["Fe", "O"], orbital="d", show_d_band_center=True, d_band_element="Fe")`。

---

## 3. 关键衔接规则与安全约束

1. **`CONTCAR` 优先与自动回退**：
   - `prepare_next_step` 优先读取 `prev_dir/CONTCAR`。
   - 若 `CONTCAR` 缺失、为空或解析失败，自动回退读取 `prev_dir/POSCAR`，并在返回结果中设置 `used_fallback = True` 及具体原因（写入 `notes`）。调用方应向用户显式提示已回退，避免在未收敛结构上盲目继续计算。
2. **`CHGCAR` 衔接规则（DOS 步骤）**：
   - `dos` 预设默认设置 `ICHARG = 11`、`LORBIT = 11`、`NEDOS = 3001`。
   - 工具会检测 `prev_dir/CHGCAR` 是否存在且非空并设置 `chgcar_ready`；因 `CHGCAR` 体积较大，不自动在本地硬拷贝，务必按 `notes` 提示在超算上执行 `cp prev_dir/CHGCAR next_dir/CHGCAR`。
3. **防覆盖保护 (`overwrite=False`)**：
   - 默认 `overwrite=False`。若目标目录已存在 `POSCAR`、`INCAR`、`KPOINTS`、`POTCAR.spec` 或 `sub.sh` 中任意文件，会在**写入任何文件之前**直接抛出 `FileExistsError`，防止误覆盖已有计算输入或留下半成品目录。
   - 仅在明确确认需要重生成时显式传入 `overwrite=True`。
4. **超算 LF 换行与共用账号规范**：
   - 所有生成的 VASP 输入文件与 `sub.sh` 均强制使用 UTF-8 编码与 Linux LF（`\n`）换行，避免 Windows CRLF（`\r\n`）导致 Slurm `sbatch` 报错。
   - 若使用多人共用超算账号（如并行超算 Slurm），禁止高频轮询 `squeue` 或无条件批量取消作业；建议按个人子目录隔离（如 `~/<user_workspace>/...`），通过 `sbatch` 返回的精确 Job ID 查询作业状态。
