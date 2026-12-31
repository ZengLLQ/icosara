# Icosara

[![CI](https://github.com/ZengLLQ/icosara/actions/workflows/ci.yml/badge.svg)](https://github.com/ZengLLQ/icosara/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Domain](https://img.shields.io/badge/domain-AAV%20Gene%20Therapy%20%26%20Bioprocess%20Simulation-teal.svg)](#)

**Adeno-associated virus capsid biophysics, genome packaging mechanics, analytical ultracentrifugation Lamm PDE deconvolution, gene-therapy PBPK, and automated BSL-2 bioprocess PLC control simulator.**

---

## Table of Contents

1. [Executive Scientific Overview](#1-executive-scientific-overview)
2. [System Architecture & Digital Thread](#2-system-architecture--digital-thread)
3. [Mathematical Formulations & Constitutive Laws](#3-mathematical-formulations--constitutive-laws)
4. [Subsystem-by-Subsystem Breakdown](#4-subsystem-by-subsystem-breakdown)
5. [Installation & Quick Start](#5-installation--quick-start)
6. [Command-Line Interface Reference](#6-command-line-interface-reference)
7. [Python SDK Walkthrough](#7-python-sdk-walkthrough)
8. [Quantitative Verification, Convergence & Benchmark Tables](#8-quantitative-verification-convergence--benchmark-tables)
9. [Sample 7-Bit ASCII Terminal Output](#9-sample-7-bit-ascii-terminal-output)
10. [Architectural Trade-Offs, Assumptions & Regulatory Scope](#10-architectural-trade-offs-assumptions--regulatory-scope)

---

## 1. Executive Scientific Overview

Translating an Adeno-Associated Virus (AAV) gene therapy from rational capsid engineering to clinical release requires bridging six tightly coupled physical, biological, analytical, and industrial-control scales:

1. **Structural Capsid Design ($T=1$ 60-mer Biophysics)**: Modifying variable-region surface loops (VR-IV and VR-VIII) to retarget organ tropism (e.g., CNS blood-brain barrier LY6A/TfR1 transcytosis or cardiac integrin binding) and evade pre-existing human neutralizing antibodies (NAbs) without destabilizing Zlotnick 60-subunit assembly ($K_d^{\text{pseudo}}$) or nanoDSF thermal melting ($T_m$).
2. **Genome Packaging Mechanics (The 4.7 kb Cliff)**: Encapsidating single-stranded (`ssAAV`) or self-complementary (`scAAV`) DNA inside a $25\text{ nm}$ icosahedral cavity generates tens of atmospheres of internal osmotic pressure $P_{\text{int}}(L)$ from Worm-Like Chain bending, divalent $\text{Mg}^{2+}$-screened electrostatic repulsion, and entropic crowding, eventually stalling the Rep68/78 AAA+ helicase motor and yielding truncated partial or empty capsids.
3. **Upstream & Downstream Bioprocess Engineering**: Suspension HEK293 triple-transfection bioreactors (`pTransgene : pRepCap : pHelper`) produce crude mixtures rich in empty and partially filled capsids. Downstream **Anion-Exchange (AEX) chromatography** exploits subtle surface isoelectric-point shifts ($\Delta\text{pI} \approx 0.4$ from internal DNA phosphate charge leakage) governed by **Steric Mass Action (SMA)** convective-dispersive PDEs to enrich full capsids above the $\ge 80\%$ clinical specification.
4. **Gold-Standard Empty/Full Characterization (SV-AUC)**: Quantifying `% Empty` (~64 S), `% Partial` (~82 S), `% Full` (~102 S), and `% Aggregate` (~138 S) capsids requires solving the cylindrical sector **Lamm PDE** and deconvolving noisy radial optical scans via Tikhonov-regularized non-negative least squares ($c(s)$) cross-checked against multi-wavelength Beer-Lambert $A_{260}/A_{280}$ unmixing.
5. **Clinical Gene-Therapy PBPK-PD-Toxicity**: Systemic empty-capsid burden directly drives total injected capsid particles ($N_{\text{total}} = N_{\text{full}} / f_{\text{full}}$), elevating complement alternative-pathway thrombotic microangiopathy (TMA) and CD8+ T-cell hepatotoxicity (ALT), while pre-existing NAb titers blunt systemic transduction and sensory neuron transduction drives Dorsal Root Ganglion (DRG) axonopathy.
6. **Automated BSL-2 Plant Control & cGMP Traceability**: Closed-system viral-vector suites require formally proven IEC 61131-3 Structured Text / Ladder Logic safety interlocks (negative-pressure containment lock, bioreactor HEPA venting, AEX overpressure diversion, CIP/product mutual exclusion, hardware E-Stop dominance), ISA-88 batch orchestration, PAT SVD-PCA statistical monitoring, FDA 21 CFR Part 11 SHA-256 Merkle electronic batch records, DSCSA serialization, and cryogenic cold-chain stability modeling.

`Icosara` couples all eight domains into a self-contained, deterministic, cross-platform simulation platform built strictly on NumPy, SciPy, and the Python standard library.

---

## 2. System Architecture & Digital Thread

### End-to-End Discovery-to-GMP Dataflow

```mermaid
flowchart TD
    A["1. Capsid Engineering (capsid.py)<br/>T=1 60-mer, Zlotnick, NSGA-II"] --> B["2. Packaging Biophysics (packaging.py)<br/>ITR Hairpin, WLC+Elec+Ent, Rep68 Stall"]
    B --> C["3. Bioprocess Twin (bioprocess.py)<br/>HEK293 Triple-Transfection + SMA AEX PDE"]
    C --> D["4. SV-AUC Analytics (auc_analytics.py)<br/>Scharfetter-Gummel Lamm PDE + Tikhonov c(s)"]
    A --> E["5. Gene-Therapy PBPK (pbpk.py)<br/>Intracellular Cascade + 14-State Whole-Body ODE"]
    C --> E
    C --> F["6. BSL-2 PLC Verifier (plc_verifier.py)<br/>IEC 61131-3 ST/LD + 1024-State Formal Prover"]
    F --> G["7. GMP Traceability (gmp_trace.py)<br/>ISA-88 + PAT SVD-PCA + 21 CFR Part 11 Merkle EBR"]
    B --> H["8. Calibration, UQ & Audit (calibration_uq.py)<br/>TRF+FIM, Morris/Sobol GSA, 8-Point Invariant Audit"]
    D --> H
    E --> H
    G --> H
    H --> I["Orchestrator, 7-Bit ASCII Viz & CLI<br/>(pipeline.py, ascii_viz.py, cli.py)"]
```

### BSL-2 Automated Viral-Vector Suite PLC Interlock Architecture

```mermaid
flowchart LR
    S["10 Discrete Safety & Process Inputs<br/>(E-Stop, Room dP, HEPA, Airlock,<br/>Bio P, Rupture Disc, AEX dP, Cond, CIP, Xfer)"] --> ST["IEC 61131-3 ST AST Engine<br/>(Lexer -> Parser -> Evaluator)"]
    ST --> LD["Hardwired Ladder Logic Network<br/>(7 Safety Override Rungs R01-R07)"]
    LD --> ACT["Suite Actuators<br/>(Sparge, Emergency HEPA Vent,<br/>Harvest Pump, Transfer Valve, AEX Pump,<br/>Pool Diverter, CIP Chemical Valve)"]
    LD --> VER["Exhaustive 2^10 = 1,024-State<br/>Formal Safety Invariant Prover<br/>(INV-1 through INV-5)"]
```

---

## 3. Mathematical Formulations & Constitutive Laws

### 3.1 T=1 Icosahedral Capsid Assembly & Surface Electrostatics (`capsid.py`)

In Zlotnick's equilibrium law of mass action for a $T=1$ icosahedral 60-subunit capsid ($N = 60$ VP monomers in canonical `5:5:50` VP1:VP2:VP3 stoichiometry), capsid concentration obeys:

$$[\text{Capsid}] = K_{\text{capsid}} [\text{VP}]^{60}, \qquad [\text{VP}]_{\text{tot}} = [\text{VP}] + 60 K_{\text{capsid}} [\text{VP}]^{60}$$

where $K_{\text{capsid}} = \frac{1}{60}\exp\left(-\frac{N_{\text{contacts}} \Delta G_{\text{contact}} + \Delta G_{\text{ent}}}{R T}\right)$ defines the sharp pseudo-critical concentration $K_d^{\text{pseudo}} = (60 K_{\text{capsid}})^{-1/59}$ at which 50% of monomers assemble. Thermal unfolding measured by nanoDSF follows the two-state Gibbs-Helmholtz equation:

$$\Delta G_U(T) = \Delta H_m \left(1 - \frac{T}{T_m}\right) - \Delta C_p \left[(T_m - T) + T \ln\left(\frac{T}{T_m}\right)\right], \qquad f_U(T) = \frac{e^{-\Delta G_U / RT}}{1 + e^{-\Delta G_U / RT}}$$

The Debye-Huckel electrostatic surface patch potential around a 3-fold VR-VIII receptor protrusion of effective radius $a$ and net charge $q_{\text{eff}}$ in ionic strength $I$ is:

$$\psi_{\text{patch}} = \frac{k_B T}{e} \cdot \frac{q_{\text{eff}} \ell_B}{a (1 + \kappa a)}, \qquad \kappa = 3.29\sqrt{I \cdot \frac{298.15}{T}}\;\text{nm}^{-1}$$

### 3.2 Confined DNA Polymer Mechanics & Rep68/78 Stall Kinetics (`packaging.py`)

Encapsidating a genome of effective contour length $L$ inside a spherical capsid cavity of radius $R_{\text{in}} \approx 10.55\text{ nm}$ ($V_{\text{in}} = \frac{4}{3}\pi R_{\text{in}}^3$) incurs three additive free energy penalties:

$$\frac{F_{\text{conf}}(L)}{k_B T} = \underbrace{0.45\,\frac{\ell_p L}{r_{\text{spool}}^2(\phi)}}_{\text{WLC Bending}} + \underbrace{F_0(\text{Mg}^{2+}) \frac{L}{100} \exp\!\left(-\frac{d_s(L) - 1.55 r_{\text{DNA}}}{c_{\text{screen}}(I, \text{Mg}^{2+})}\right)}_{\text{Manning-Oosawa / Debye-Huckel Repulsion}} + \underbrace{0.16\,\frac{L}{\ell_p}\left[(1 - \phi)^{-1.65} - 1\right]}_{\text{Entropic Confinement}}$$

where $\phi = \pi r_{\text{DNA}}^2 L / V_{\text{in}}$ is the hydrated DNA volume fraction and $d_s = \sqrt{\frac{2}{\sqrt{3}} V_{\text{in}} / L}$ is the mean hexagonal inter-strand spacing. Exact thermodynamic resisting force and internal osmotic pressure are evaluated consistently via:

$$F_{\text{res}}(L) = \frac{\partial F_{\text{conf}}}{\partial L}, \qquad P_{\text{int}}(L) = -\frac{\partial F_{\text{conf}}}{\partial V_{\text{in}}}$$

The Rep68/78 AAA+ helicase motor translocates DNA against $F_{\text{res}}(L)$ with Bell-Evans force-velocity kinetics and force-accelerated dissociation hazard $\lambda(L)$:

$$v(L) = \frac{v_{\max}}{1 + \exp\!\left(\frac{(F_{\text{res}}(L) - F_{\text{stall}})\delta}{k_B T}\right)}, \qquad \frac{dS}{dL} = -\frac{k_{\text{off},0} \exp\!\left(\frac{F_{\text{res}}(L)\delta_{\text{off}}}{k_B T}\right) \Psi_{\text{jam}}(L)}{v(L)}\, S(L)$$

generating the steep **4.7–5.0 kb AAV packaging cliff** and exact full, partial/truncated, and empty capsid proportions.

### 3.3 Cylindrical Sector Lamm PDE & Tikhonov $c(s)$ Deconvolution (`auc_analytics.py`)

Radial sedimentation of each capsid species $(s, D)$ in a sector-shaped ultracentrifuge cell $r \in [r_m, r_b]$ spinning at angular velocity $\omega = 2\pi \cdot \text{RPM}/60$ obeys the cylindrical **Lamm Partial Differential Equation**:

$$\frac{\partial c}{\partial t} = \frac{1}{r}\frac{\partial}{\partial r}\left[r \left(D\frac{\partial c}{\partial r} - s\omega^2 r c\right)\right], \qquad \left.\left(D\frac{\partial c}{\partial r} - s\omega^2 r c\right)\right|_{r_m, r_b} = 0$$

`Icosara` discretizes the Lamm equation using a **conservative finite-volume Scharfetter-Gummel scheme** over exact cylindrical cell volumes $V_i = \frac{1}{2}(r_{i+1/2}^2 - r_{i-1/2}^2)$ with exponentially fitted Bernoulli fluxes $B(x) = x / (e^x - 1)$ at every interior face $\text{Pe}_{i+1/2} = s\omega^2 r_{i+1/2}\Delta r / D$:

$$J_{i+1/2} = \frac{r_{i+1/2} D}{\Delta r}\left[B(-\text{Pe}_{i+1/2}) c_i - B(\text{Pe}_{i+1/2}) c_{i+1}\right]$$

Because interior fluxes telescope identically and boundary fluxes vanish, total radial sector mass $M(t) = \sum_i V_i c_i(t)$ is conserved to **$< 10^{-14}$ relative error** while preserving strict positivity at arbitrary Peclet numbers. Observed noisy radial scans $y$ are inverted for the non-negative sedimentation distribution $c(s) \ge 0$ via second-derivative Tikhonov-regularized NNLS:

$$\hat{c} = \arg\min_{c \ge 0} \left\| K c - y \right\|_2^2 + \lambda \left\| D_2 c \right\|_2^2$$

cross-checked against orthogonal 2x2 Beer-Lambert $A_{260}/A_{280}$ spectral unmixing.

### 3.4 Gene-Therapy Intracellular Cascade & Whole-Body PBPK (`pbpk.py`)

Intracellular transduction tracks 9 coupled ODE species from AAVR receptor binding through VP1u PLA2 endosomal escape, nuclear uncoating, second-strand conversion ($k_{2\text{nd}}^{\text{scAAV}} = 20 \times k_{2\text{nd}}^{\text{ssAAV}}$), and protein synthesis. Whole-body biodistribution solves a 14-state stiff `Radau` ODE coupling plasma clearance, pre-existing neutralizing antibody Hill elimination, saturable Kupffer uptake, hepatocyte / CNS (BBB or direct intrathecal CSF) / muscle / DRG episomal conversion, capsid-specific CD8+ T-cell cytolysis (modulated by steroid prophylaxis), and complement TMA risk scaling with total capsid particle load $N_{\text{total}} = D_{\text{vg/kg}} / f_{\text{full}}$:

$$\text{Risk}_{\text{TMA}} = \frac{\left(N_{\text{total}} / N_{50}\right)^{2.1} (1 + 0.15\ln(1 + \text{NAb}))}{1 + \left(N_{\text{total}} / N_{50}\right)^{2.1} (1 + 0.15\ln(1 + \text{NAb}))}$$

### 3.5 Triple-Transfection Bioreactor & 1D SMA Anion-Exchange PDE (`bioprocess.py`)

Upstream HEK293 growth follows Monod-Haldane kinetics on glucose/glutamine with lactate/ammonia inhibition, PEI polyplex stoichiometric capsid/vg synthesis, chemical lysis, and Benzonase enzymatic host-cell DNA digestion. Downstream AEX empty/full polishing solves the 1D convective-dispersive **Steric Mass Action (SMA)** chromatography PDE across species $i \in \{\text{Empty}, \text{Partial}, \text{Full}\}$:

$$\frac{\partial c_i}{\partial \tau} + \frac{\partial c_i}{\partial \xi} = \frac{1}{\text{Pe}}\frac{\partial^2 c_i}{\partial \xi^2} - \frac{1 - \varepsilon_b}{\varepsilon_b}\frac{\partial q_i}{\partial \tau}, \qquad \frac{\partial q_i}{\partial \tau} = k_{\text{kin}}\left[K_{\text{eq},i}\left(\frac{\Lambda - \sum_j (\nu_j + \sigma_j) q_j}{c_{\text{salt}}}\right)^{\nu_i} c_i - q_i\right]$$

solved via a two-phase exact-boundary **sparse-Jacobian BDF** method-of-lines integrator (`jac_sparsity` CSC pattern) achieving $< 0.01\%$ mass-balance error and $R_s \approx 2.36$ Empty-Full resolution.

### 3.6 Formal Safety Invariants, PAT SVD-PCA & 21 CFR Part 11 Integrity (`plc_verifier.py`, `gmp_trace.py`)

- **Exhaustive BSL-2 Formal Safety Proof**: Every bit-vector $x \in \{0, 1\}^{10}$ ($1,024$ states) is evaluated through the compiled IEC 61131-3 ST AST + 7 hardwired Ladder Logic rungs to prove 5 temporal-logic safety invariants (`INV-1` through `INV-5`) with zero counterexamples.
- **PAT SVD-PCA Control Limits**: Standardized telemetry $z = (x - \mu)/\sigma$ projected onto $k$ principal components $P_k$ yields Hotelling's $T^2 = \sum_{j=1}^k t_j^2 / \lambda_j$ (bounded by Fisher $F_{k, n-k, 0.99}$) and residual $Q = \|z - P_k P_k^T z\|_2^2$ (bounded by Box/Jackson-Mudholkar $\chi^2_{0.99}$).
- **21 CFR Part 11 Merkle Chain**: Every ISA-88 phase record links $H_k = \text{SHA256}(\text{canonical}(k, \text{lot}, \text{phase}, \text{operator}, t_k, \text{payload}_k, H_{k-1}))$, aggregated into a binary SHA-256 Merkle root.

---

## 4. Subsystem-by-Subsystem Breakdown

| Module | Role & Primary Algorithms | Key Outputs & Invariants |
| --- | --- | --- |
| [`src/icosara/capsid.py`](src/icosara/capsid.py) | 8 clinical AAV serotypes, exact 60-mer $T=1$ icosahedral geometry, Debye-Huckel surface patch electrostatics, Zlotnick 60-mer assembly + nanoDSF melting, 3-objective NSGA-II capsid optimizer | Exact shell radius norm ($\sigma_R < 10^{-12}\text{ nm}$), subunit mass balance, rank-0 Pareto frontier & 3D hypervolume |
| [`src/icosara/packaging.py`](src/icosara/packaging.py) | SantaLucia nearest-neighbor ITR hairpin thermodynamics, CpG/TLR9 scoring, WLC + Manning-Oosawa + entropic DNA confinement physics, Rep68/78 Bell-Evans stall kinetics | Monotone osmotic pressure $P_{\text{int}}(L)$, 4.7–5.0 kb packaging cliff, exact $\sum f_i = 1$ population & truncation histograms |
| [`src/icosara/auc_analytics.py`](src/icosara/auc_analytics.py) | Svedberg hydrodynamic catalog, Scharfetter-Gummel Crank-Nicolson cylindrical Lamm PDE solver, Tikhonov NNLS $c(s)$ deconvolution, Beer-Lambert $A_{260}/A_{280}$ unmixing | Machine-precision radial mass conservation ($< 10^{-14}$), strict $c(s) \ge 0$, $< 3\%$ abs error on `% Full` recovery |
| [`src/icosara/pbpk.py`](src/icosara/pbpk.py) | 9-state intracellular transduction cascade (`ssAAV` vs `scAAV`), 14-state stiff `Radau` whole-body gene-therapy PBPK-PD-Tox across 4 clinical presets | Organ `vg/dg` trajectories, `% normal` transgene expression, Peak ALT, Complement TMA & DRG axonopathy risk, therapeutic index |
| [`src/icosara/bioprocess.py`](src/icosara/bioprocess.py) | 10-state HEK293 triple-transfection bioreactor ODE + two-phase sparse-Jacobian BDF 1D Steric Mass Action AEX empty/full chromatography PDE + USP/FDA CQA gate | Harvest titer/viability, UV260/280 chromatograms, $R_s$, automated peak-cut `% Full`, hcDNA/HCP/Benzonase release verification |
| [`src/icosara/plc_verifier.py`](src/icosara/plc_verifier.py) | IEC 61131-3 ST lexer/parser/AST runtime, `TON`/`CTU`/`PID` function blocks, 7-rung hardwired Ladder Logic engine, 1,024-state exhaustive formal safety prover, 6-mode fault injection | 5/5 BSL-2/cGMP invariants proven over all 1,024 discrete states (0 violations) + 6/6 closed-loop fault mitigations |
| [`src/icosara/gmp_trace.py`](src/icosara/gmp_trace.py) | ISA-88 hierarchical batch state machine, PAT SVD-PCA Hotelling $T^2/Q$ SPC, FDA 21 CFR Part 11 SHA-256 hash-chained & Merkle EBR, DSCSA 2D-GS1 serialization, Arrhenius cold-chain model | Strict ISA-88 transitions, tamper-detection proof, nominal vs. faulted PAT separation, cryostorage + thaw excursion potency |
| [`src/icosara/calibration_uq.py`](src/icosara/calibration_uq.py) | Multimodal bounded TRF + Fisher Information Matrix calibration, Morris elementary effects ($\mu^*, \sigma$), Saltelli-Jansen Sobol global variance decomposition ($S_1, S_T$), 8-point formal audit | Cramér-Rao 95% CIs ($R^2 > 0.99$), global sensitivity tornado ranking, 8/8 formal system invariants |
| [`src/icosara/pipeline.py`](src/icosara/pipeline.py) | Coupled discovery-to-GMP digital thread orchestrator & JSON telemetry serializer | Unified `IntegratedCampaignResult` linking all 8 subsystems |
| [`src/icosara/ascii_viz.py`](src/icosara/ascii_viz.py) | Pure 7-bit ASCII (0–127) plots, spectra, chromatograms, ladder logic diagrams & audit scorecards | Zero `UnicodeEncodeError` on Windows cp1252 and `PYTHONIOENCODING=ascii` |
| [`src/icosara/cli.py`](src/icosara/cli.py) | 9-subcommand `argparse` CLI (`icosara` / `python -m icosara.cli`) | Reproducible headless execution & optional `--json-out` export |

---

## 5. Installation & Quick Start

Requires Python `3.11+`, `numpy >= 1.26.0`, and `scipy >= 1.12.0`.

```bash
git clone https://github.com/ZengLLQ/icosara.git
cd icosara
pip install -e ".[dev]"
```

Run the full verification suite locally:

```bash
python -m compileall -q src
flake8 src tests examples --max-line-length=120 --extend-ignore=E203,W503
mypy src
pytest -v
```

Execute the complete end-to-end viral-vector discovery-to-GMP digital thread:

```bash
icosara demo --preset sma_cns_aav9 --seed 42
```

---

## 6. Command-Line Interface Reference

All subcommands can be invoked via `icosara <subcommand>` or `python -m icosara.cli <subcommand>`:

| Subcommand | Description | Key Options |
| --- | --- | --- |
| `design` | 3-objective NSGA-II AAV capsid VR-VIII/VR-IV loop optimization | `--serotype AAV9 --target cns_bbb --generations 12 --pop-size 20 --seed 42` |
| `package` | ITR hairpin thermodynamics, confined DNA osmotic pressure & Rep68 stall | `--serotype AAV9 --genome-kb 4.5 --modality ssAAV --mg-mm 2.0` |
| `auc` | Cylindrical Lamm PDE SV-AUC forward simulation & Tikhonov $c(s)$ NNLS | `--empty-frac 0.25 --partial-frac 0.10 --full-frac 0.62 --agg-frac 0.03 --rpm 15000` |
| `pbpk` | Whole-body gene-therapy PBPK-PD-Tox across 4 clinical presets | `--preset sma_cns_aav9 --dose-vg-kg 1.1e14 --full-frac 0.85 --nab-titer 5.0` |
| `bioprocess` | 200 L HEK293 triple-transfection bioreactor + SMA AEX empty/full PDE | `--serotype AAV9 --volume-l 200 --genome-kb 4.5 --modality ssAAV` |
| `plc-audit` | IEC 61131-3 ST/LD 1,024-state formal BSL-2 safety proof & 6-fault campaign | `--steps 80 --inject-fault hepa_exhaust_loss` |
| `gmp-batch` | ISA-88 lifecycle, PAT SVD-PCA SPC, 21 CFR Part 11 Merkle EBR & cold chain | `--lot-id LOT-AAV9-2026-001 --full-pct 86.5 --storage-c -80 --excursion-h 6` |
| `uq` | Multimodal TRF+FIM calibration, Morris/Sobol GSA & 8-point formal audit | `--samples 16 --seed 42` |
| `demo` | Full integrated discovery-to-GMP digital thread with optional JSON export | `--preset sma_cns_aav9 --seed 42 --json-out summary.json` |

---

## 7. Python SDK Walkthrough

```python
from icosara import (
    optimize_capsid_nsga2,
    simulate_packaging_kinetics,
    run_bioprocess_campaign,
    simulate_and_deconvolve_sv_auc,
    simulate_gene_therapy_pbpk,
    run_complete_plc_audit,
    run_gmp_batch_traceability,
    run_eight_point_invariant_audit,
)

# 1. Engineer CNS-tropic, NAb-evading AAV9 capsid via NSGA-II
design = optimize_capsid_nsga2("AAV9", target_tissue="cns_bbb", generations=10, population_size=18, seed=42)
best = design.best_balanced
print(f"Lead capsid: {best.vr8_insertion}/{best.vr4_mutation}, Tm={best.tm_celsius:.1f} C")

# 2. Evaluate confined DNA osmotic pressure & Rep68 stall kinetics
pkg = simulate_packaging_kinetics("AAV9", genome_length_kb=4.5, modality="ssAAV", mg_mm=2.0)
print(f"P_int={pkg.terminal_state.internal_pressure_atm:.1f} atm, Full={pkg.full_capsid_fraction*100:.1f}%")

# 3. Simulate 200 L HEK293 triple-transfection + SMA AEX empty/full polishing
bio = run_bioprocess_campaign("AAV9", working_volume_l=200.0, genome_length_kb=4.5)
print(f"AEX Rs={bio.aex.resolution_rs:.2f}, Pool Full={bio.final_full_fraction*100:.1f}%, Release={bio.batch_released}")

# 4. Verify drug substance via Lamm PDE SV-AUC & clinical PBPK safety window
auc = simulate_and_deconvolve_sv_auc(empty_frac=0.25, partial_frac=0.10, full_frac=0.62, agg_frac=0.03)
pbpk = simulate_gene_therapy_pbpk("sma_cns_aav9", full_capsid_fraction=bio.final_full_fraction)
print(f"SV-AUC drift={auc.mass_conservation_error:.2e}, Day-120 Expr={pbpk.target_expression_pct[-1]:.1f}%")

# 5. Formally verify all 1,024 BSL-2 PLC states, 21 CFR Part 11 EBR & 8-point system audit
plc = run_complete_plc_audit(steps=60)
gmp = run_gmp_batch_traceability("LOT-AAV9-2026-001", full_capsid_pct=bio.final_full_fraction * 100.0)
audit = run_eight_point_invariant_audit(seed=42)
assert plc.formal_proof.all_proven and gmp.tamper_detection_verified and audit.all_passed
```

Four standalone end-to-end example scripts are provided in [`examples/`](examples/):
- `examples/run_capsid_design_and_packaging.py`
- `examples/run_auc_deconvolution_and_pbpk.py`
- `examples/run_bioprocess_plc_and_gmp.py`
- `examples/run_calibration_uq_and_audit.py`

---

## 8. Quantitative Verification, Convergence & Benchmark Tables

### 8.1 Formal Mathematical, Physical & Regulatory Invariant Scorecard (8/8 Passed)

| Check ID | Subsystem | Invariant Statement | Measured Verification Metric | Status |
| --- | --- | --- | --- | --- |
| `INV-A1` | Capsid Geometry | 60-mer $T=1$ shell preserves 12 five-fold, 20 three-fold axes & exact spherical norm | $N=60$, $\sigma_R = 4.59 \times 10^{-16}\text{ nm}$ | PASS |
| `INV-A2` | Packaging Biophysics | Internal osmotic pressure rises monotonically & 5.3 kb exhibits steep packaging cliff | $P(4.9\text{ kb}) = 59.4\text{ atm} > P(3.5\text{ kb}) = 4.2\text{ atm}$; Full $73\% \to 5\%$ | PASS |
| `INV-A3` | SV-AUC Lamm PDE | Scharfetter-Gummel FVM Lamm solver conserves sector radial mass identically | $\max |\Delta M / M_0| = 2.80 \times 10^{-15}$ | PASS |
| `INV-A4` | SV-AUC $c(s)$ NNLS | Tikhonov NNLS $c(s)$ is strictly $\ge 0$ & recovers `% Full` accurately | $\hat{f}_{\text{full}} = 0.626$ vs. $f_{\text{true}} = 0.620$ ($+0.6\%$ abs) | PASS |
| `INV-A5` | Gene-Therapy PBPK | Polished 92% Full lot reduces complement TMA risk vs. 35% Full lot & conserves mass | $\text{TMA}: 0.245\;(92\%) < 0.711\;(35\%)$ | PASS |
| `INV-A6` | SMA AEX PDE | Two-phase sparse-BDF 1D SMA AEX PDE conserves mass ($<2\%$) & enriches Full $>80\%$ | Mass err $= 0.0000$, Pool Full $= 97.3\%$, $R_s = 2.36$ | PASS |
| `INV-A7` | IEC 61131-3 PLC | All 5 BSL-2/cGMP safety invariants formally proven across all $2^{10}$ discrete states | `5/5 PROVEN` (`1,024` states, `0` counterexamples) | PASS |
| `INV-A8` | 21 CFR Part 11 / NSGA-II | SHA-256 Merkle EBR rejects tampering & NSGA-II Pareto frontier is strictly rank-0 | `chain=True`, `tamper_caught=True`, `pareto=12` | PASS |

### 8.2 Subsystem Wall-Clock Runtime Benchmarks (Single-Core Python 3.11–3.15 / NumPy / SciPy)

| Subsystem Engine | Problem Size / Solver | Measured Runtime | Accuracy / Conservation Metric |
| --- | --- | --- | --- |
| Capsid NSGA-II + $T=1$ Geometry | 60-mer symmetry + 4 gens x 10 pop | `0.009 s` | $\sigma_R = 4.59 \times 10^{-16}\text{ nm}$ |
| Packaging Cliff + Rep68 Motor | 48-point continuum WLC+Elec+Ent | `0.001 s` | $\sum f_i = 1.000000000$ |
| SV-AUC Lamm PDE + Tikhonov $c(s)$ | 64 radial FV cells x 36 $c(s)$ basis | `0.074 s` | Mass drift $= 2.80 \times 10^{-15}$, RMSD $= 0.0039\text{ OD}$ |
| Gene-Therapy PBPK-PD-Tox | 14-state stiff `Radau` (120 days) | `0.303 s` | Dose overshoot $< 10^{-6}$ |
| HEK293 Triple-Transfection Bioreactor | 10-state stiff `Radau` (96 h) | `0.067 s` | Smooth C-inf fed-batch glucose control |
| 1D SMA AEX Chromatography PDE | 252-state two-phase sparse `BDF` | `0.318 s` | Mass balance err $= 3.1 \times 10^{-5}$, $R_s = 2.36$ |
| BSL-2 PLC Formal Prover + 6 Faults | 1,024 states + 6 x 60 OB1 scans | `0.014 s` | 5/5 proven, 100–400 ms safe-state latency |
| ISA-88 + PAT PCA + Merkle EBR | 48 golden batches + SHA-256 tree | `0.007 s` | Nominal $T^2=0.91$ vs. Faulted $T^2=439.32$ |
| Multimodal TRF + FIM Calibration | 14 residuals (`ssAAV` + AFM pressure) | `0.208 s` | $R^2 = 0.9992$, $F_{\text{stall}}$ err $= 0.99\%$ |

---

## 9. Sample 7-Bit ASCII Terminal Output

```text
==============================================================================
ICOSARA BIOPROCESS & SMA AEX POLISHING | AAV9 (200 L)
==============================================================================
Upstream Harvest: 8.70e+11 vg/mL | Harvest Full=72.4% | Spec Prod=4.1e+05 vg/cell
AEX Polishing: Peak_E=15.15 CV | Peak_F=21.38 CV | Rs=2.36 | Pool Full=98.6% (1.36x)
Final DP: 4.28e+13 vg/mL | Doses(1e14vg)=1283.5 | hcDNA=0.54 ng/dose | HCP=48.4 ng/dose | RELEASE=PASS

=== AEX Anion-Exchange UV260 Elution Chromatogram ===
 377.65 |                                                 **       
        |                                                *         
        |                                                * *       
        |                                                   *      
        |                                               *   *      
 188.82 |                                               *          
        |                                                    *     
        |                                              *     *     
        |                                              *      *    
        |                                             **      **   
   0.00 |*********************************************         ****
        +----------------------------------------------------------
         0.00               Column Volumes (CV)               24.70  (mAU)
------------------------------------------------------------------------------
USP / FDA CQA Release Checklist:
  [PASS] full_capsid_purity_ge_80pct
  [PASS] aex_resolution_rs_ge_1_0
  [PASS] titer_ge_1e13_vg_ml
  [PASS] hcdna_le_10ng_per_1e14vg
  [PASS] hcp_le_100ng_per_1e14vg
  [PASS] benzonase_lt_1ng_ml
  [PASS] sma_mass_balance_lt_2pct
```

```text
==============================================================================
8-POINT FORMAL INVARIANT AUDIT: 8/8 PASSED
------------------------------------------------------------------------------
  [PASS] INV-A1 (Capsid Geometry       ): N=60, sigma_R=4.59e-16 nm
  [PASS] INV-A2 (Packaging Biophysics  ): P(4.9kb)=59.4 atm > P(3.5kb)=4.2 atm; Full: 0.73 -> 0.05
  [PASS] INV-A3 (SV-AUC Lamm PDE       ): max_rel_drift=2.80e-15
  [PASS] INV-A4 (SV-AUC c(s) NNLS      ): est_full=0.626 vs true=0.620
  [PASS] INV-A5 (Gene-Therapy PBPK     ): TMA: 0.245 (92%) < 0.711 (35%)
  [PASS] INV-A6 (SMA AEX PDE           ): mb_err=0.0000, pool_full=97.3%, Rs=2.36
  [PASS] INV-A7 (IEC 61131-3 PLC       ): 5/5 proven (1024 states)
  [PASS] INV-A8 (21 CFR Part 11 / NSGA-II): chain=True, tamper_caught=True, pareto=12
```

---

## 10. Architectural Trade-Offs, Assumptions & Regulatory Scope

### Key Engineering Trade-Offs
- **Reduced-Order Continuum Physics vs. All-Atom MD**: Capsid loop scoring and DNA confinement use analytical Debye-Huckel electrostatics, Zlotnick 60-mer thermodynamics, and continuum inverse-spool WLC polymer mechanics rather than multi-million-atom explicit-solvent molecular dynamics so NSGA-II optimization and Sobol UQ execute in milliseconds on CPU-only environments.
- **Deterministic Sparse-BDF SMA PDE vs. High-Order WENO**: The 1D Steric Mass Action AEX column uses conservative upwind advection + central axial dispersion with an exact CSC Jacobian sparsity pattern, guaranteeing unconditional stability and $<0.01\%$ mass balance across steep salt gradients.
- **Combinational + Scan-Cycle PLC Verification**: Exhaustive formal verification covers all $2^{10} = 1,024$ discrete safety input states over the compiled IEC 61131-3 ST AST and 7 hardwired Ladder rungs, complemented by 6 closed-loop dynamic fault-injection scenarios rather than continuous-time hybrid timed-automata reachability.

### Known Limitations
- VR-VIII/VR-IV capsid scoring models receptor binding and NAb epitope masking via physicochemical loop descriptors rather than full Cryo-EM atomic docking or experimental deep mutational scanning libraries.
- DNA confinement treats single-stranded and self-complementary AAV genomes via continuum inverse-spool thermodynamics without sequence-specific base-pair secondary-structure folding inside the cavity beyond the ITR hairpins.
- Whole-body gene-therapy PBPK models representative clinical parameterizations across four therapeutic presets rather than individual patient nonlinear mixed-effects (NLME) population variability.
- PAT SVD-PCA monitoring trains on synthetic correlated Golden Batch trajectories rather than live OPC-UA historian streams.
- **Research & Educational Disclaimer**: `Icosara` is an in-silico computational biophysics, bioprocess engineering, and control-verification simulation platform. It is **not** a validated FDA 21 CFR Part 11 GxP clinical release tool, certified IEC 61508 SIL safety PLC firmware, or medical dosing device; all engineered viral vectors, clinical dosing regimens, and plant safety interlocks require wet-lab verification and formal regulatory qualification.
