# MatCalc-Agent M4 Offline Eval Suite — Report

- **Total Cases**: `28`
- **Passed**: `28`
- **Failed**: `0`
- **Pass Rate**: `100.00%`
- **Total Runtime**: `140.08 ms`

## Category Breakdown

| Category | Passed | Total | Pass Rate |
| :--- | :---: | :---: | :---: |
| `kb_diagnostics` | 10 | 10 | 100.00% |
| `patcher_safety` | 7 | 7 | 100.00% |
| `workflow_transition` | 6 | 6 | 100.00% |
| `slurm_isolation` | 5 | 5 | 100.00% |

## Failure Attribution

All cases passed (`0` failures). No failure attribution required.

## Detailed Results

| Case ID | Category | Status | Time (ms) | Detail |
| :--- | :--- | :---: | :---: | :--- |
| `KB-01` | `kb_diagnostics` | **PASS** | 4.38 | Matched ZBRENT -> kb_zbrent (POTIM=0.2) |
| `KB-02` | `kb_diagnostics` | **PASS** | 1.48 | Matched EDDDAV -> kb_edddav (ALGO=Normal) |
| `KB-03` | `kb_diagnostics` | **PASS** | 1.25 | Matched Sub-Space-Matrix -> kb_sub_space_matrix (LREAL=False) |
| `KB-04` | `kb_diagnostics` | **PASS** | 1.23 | Matched BRMIX -> kb_brmix (AMIX=0.1) |
| `KB-05` | `kb_diagnostics` | **PASS** | 1.32 | Matched SGRCON -> kb_sgrcon (ISYM=0) |
| `KB-06` | `kb_diagnostics` | **PASS** | 1.2 | Matched TOO FEW BANDS -> kb_too_few_bands (NBANDS=increase_by_20_percent) |
| `KB-07` | `kb_diagnostics` | **PASS** | 1.51 | Matched TOO FEW BANDS -> kb_too_few_bands (NBANDS=116) |
| `KB-08` | `kb_diagnostics` | **PASS** | 1.43 | Top matches include kb_he_mof_spin_lmaxmix (ids=['kb_he_mof_spin_lmaxmix', 'kb_brmix', 'kb_nelm_nonconvergence']) |
| `KB-09` | `kb_diagnostics` | **PASS** | 1.34 | Top matches include kb_magnetic_init_magmom (ids=['kb_magnetic_init_magmom', 'kb_he_mof_spin_lmaxmix', 'kb_brmix']) |
| `KB-10` | `kb_diagnostics` | **PASS** | 1.28 | Top matches include kb_oer_slab_dipole_vdw (ids=['kb_oer_slab_dipole_vdw', 'kb_he_mof_spin_lmaxmix', 'kb_brmix']) |
| `PATCH-01` | `patcher_safety` | **PASS** | 3.76 | Read-only diff generated (changed=['ALGO'], added=['AMIX']) |
| `PATCH-02` | `patcher_safety` | **PASS** | 2.31 | Blocked unconfirmed write with PermissionError |
| `PATCH-03` | `patcher_safety` | **PASS** | 5.28 | Isolated pure-LF INCAR written to INCAR |
| `PATCH-04` | `patcher_safety` | **PASS** | 5.22 | Refused overwriting existing output_dir/INCAR with FileExistsError |
| `PATCH-05` | `patcher_safety` | **PASS** | 5.13 | Created backup INCAR.20261223_184918.bak and wrote pure-LF INCAR |
| `PATCH-06` | `patcher_safety` | **PASS** | 2.35 | Refused unbacked in-place overwrite with FileExistsError |
| `PATCH-07` | `patcher_safety` | **PASS** | 7.9 | MCP two-step patch verified (NBANDS=80 -> 96, pure LF) |
| `WF-01` | `workflow_transition` | **PASS** | 9.57 | All 5 relax files generated with pure LF |
| `WF-02` | `workflow_transition` | **PASS** | 9.56 | Atomic overwrite=False guard triggered FileExistsError |
| `WF-03` | `workflow_transition` | **PASS** | 11.84 | mode=valid -> source=CONTCAR, used_fallback=False |
| `WF-04` | `workflow_transition` | **PASS** | 10.02 | mode=missing -> source=POSCAR, used_fallback=True |
| `WF-05` | `workflow_transition` | **PASS** | 11.81 | mode=empty -> source=POSCAR, used_fallback=True |
| `WF-06` | `workflow_transition` | **PASS** | 24.16 | CHGCAR detection and ICHARG=11 verified |
| `SLURM-01` | `slurm_isolation` | **PASS** | 3.26 | Verified required tokens ['sbatch --parsable', 'squeue -h -j'] and pure LF |
| `SLURM-02` | `slurm_isolation` | **PASS** | 2.72 | Verified zero shared-account unsafe Slurm commands |
| `SLURM-03` | `slurm_isolation` | **PASS** | 2.74 | Verified required tokens ['POTCAR.spec', 'CONTCAR', 'CHGCAR'] and pure LF |
| `SLURM-04` | `slurm_isolation` | **PASS** | 2.94 | Refused overwriting existing run_all.sh with FileExistsError |
| `SLURM-05` | `slurm_isolation` | **PASS** | 2.91 | MCP generate_slurm_pipeline contract and pure LF verified |
