# Case Study Template: High-Entropy MOF / OER DFT Workflow Reproducibility Log

> **脱敏说明 / Sanitization Notice**：本模板面向真实科研算例复盘与技术博客整理。所有超算路径、账号名称、未发表实验/计算数据均已保留为 `<placeholder>` 占位符，填写并公开前请再次确认无敏感凭据或未公开数据泄露。

---

## 1. System Overview / 体系说明（脱敏）

| Field | Placeholder / Fill-in |
| :--- | :--- |
| **System Label** | `<SYSTEM_LABEL, e.g., HE-MOF-OER-Slab-01>` |
| **Composition / Stoichiometry** | `<ELEMENTS_AND_COUNTS, e.g., Fe1Co1Ni1Cr1Cu1-Linker-Slab>` |
| **Active Site & Intermediate** | `<SITE_AND_ADSORBATE, e.g., Fe-top / *OH, *O, *OOH>` |
| **VASP Version & Functional** | `<VASP_VERSION, e.g., VASP 6.x / PBE + DFT-D3(BJ) + U>` |
| **HPC Partition / Cores** | `<PARTITION_NAME> / <NODES> node(s) x <NTASKS_PER_NODE> cores` |
| **Workspace Path (Sanitized)** | `~/<your_workspace>/<project_slug>/` |
| **Pseudopotentials (`POTCAR.spec`)** | `<PAW_PBE_SPECIES_LIST>` |

---

## 2. Three-Step Workflow Runtime & Convergence / `relax -> scf -> dos` 耗时与收敛记录

| Step | Directory | `ENCUT` (eV) | `KPOINTS` | `ISPIN` / `IVDW` | Ionic / Electronic Converged | Total Energy (eV) | Max Force (eV/Å) | Walltime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **01_relax** | `./01_relax` | `<520>` | `<3x3x1>` | `2 / 12` | `<True/False>` | `<E_RELAX>` | `<MAX_F>` | `<HH:MM:SS>` |
| **02_scf** | `./02_scf` | `<520>` | `<5x5x1>` | `2 / 12` | `<True/False>` | `<E_SCF>` | `<MAX_F>` | `<HH:MM:SS>` |
| **03_dos** | `./03_dos` | `<520>` | `<7x7x1>` | `2 / 12` | `<True/False>` | `<E_DOS>` | `N/A` | `<HH:MM:SS>` |

- **Transition Verification**：
  - `01_relax -> 02_scf`：`CONTCAR` 有效性校验 = `<VALID / FALLBACK_TO_POSCAR>`
  - `02_scf -> 03_dos`：`CHGCAR` 复用状态 = `<READY / PENDING>`（`ICHARG = 11`, `LORBIT = 11`, `NEDOS = 3001`）

---

## 3. Real Error Diagnostics & Safe `INCAR` Patching / 真实报错诊断与修复记录

### 3.1 Detected Fingerprints & KB Matches
- **Observed Fingerprint(s)**：`<e.g., BRMIX / ZBRENT / TOO FEW BANDS>`
- **Diagnostic Command**：
  ```bash
  python -m matcalc_m1 diagnose --outcar ./02_scf/OUTCAR --json
  ```
- **Root Cause Summary**：`<简要记录报错原因，例如高熵 3d 过渡金属自旋极化体系电荷密度振荡，或 NBANDS 不足>`

### 3.2 Unified Diff Preview (`propose_incar_patch`, `confirmed=False` -> `confirmed=True`)
```diff
--- ./02_scf/INCAR
+++ ./02_scf_patched/INCAR
@@ -1,6 +1,11 @@
-ALGO = Fast
+ALGO = Normal
+IMIX = 4
+AMIX = 0.1
+BMIX = 0.0001
+AMIX_MAG = 0.4
+BMIX_MAG = 0.0001
+NBANDS = <SUGGESTED_NBANDS>
```

- **Patch Mode**：`<Isolated output_dir ./02_scf_patched (preferred) | In-place with .bak backup>`
- **Post-Patch Outcome**：`<修复后电子步数 / 收敛状态对比>`

---

## 4. Electronic Structure & Electrocatalytic Analysis / TDOS/PDOS 与 d 带中心结论

- **Figure Path**：`<./docs/assets/your_case_dos.png>`
- **Key Descriptors**：
  - Fermi Level ($E_{\mathrm{F}}$)：`<E_FERMI_EV> eV`（作图已对齐至 $E - E_{\mathrm{F}} = 0\ \text{eV}$）
  - Band Gap：`<BAND_GAP_EV> eV`
  - Total Magnetization：`<TOT_MAG> uB`
  - Active-Site $d$-Band Center ($\varepsilon_d$)：`<ELEMENT>: <D_BAND_CENTER_EV> eV`（积分窗口 `<WINDOW_MIN, WINDOW_MAX> eV`）
- **Mechanistic Takeaway**：
  - `<总结多金属协同对 d 带中心位置、*OH/*O/*OOH 中间体吸附强度及 OER 过电位的调控规律>`

---

## 5. Downstream ML Feature Export / 下游特征导出记录

```bash
# Export parsed calculation results to JSONL or CSV for downstream PyTorch / GNN pipelines
python -m matcalc_m1 export-features --input ./02_scf --output ./features.jsonl --format jsonl
python -m matcalc_m1 export-features --input ./02_scf --output ./features.csv --format csv
```

- **Exported File**：`<./features.jsonl / ./features.csv>`
- **Record Count**：`<N_RECORDS>`
