"""Intracellular AAV transduction kinetics and whole-body gene-therapy PBPK-PD-Tox simulator.

Models the complete physiological journey of an AAV gene-therapy drug product from
systemic intravenous (IV) or intrathecal (IT) administration through organ biodistribution,
intracellular trafficking, episomal persistence, transgene protein expression, and
dose-limiting clinical safety risks:
  1. Intracellular AAV Transduction Cascade (8-state stiff ODE):
       Extracellular -> Receptor-Bound -> Early Endosome -> Late Endosome (VP1u PLA2
       endosomal escape) -> Cytoplasmic Microtubule Transport -> Nuclear Uncoated ssDNA ->
       Double-Stranded Episome (rate-limiting second-strand synthesis for ssAAV vs. rapid
       intramolecular annealing for scAAV) -> Transgene mRNA -> Therapeutic Protein.
  2. Whole-Body Gene-Therapy PBPK-PD-Toxicity Model (14-state stiff Radau ODE):
       - Plasma free full capsids & pre-existing neutralizing antibody (NAb IgG) binding
         sink (demonstrating why baseline NAb titer > 1:50 severely blunts IV transduction).
       - Liver Kupffer macrophage clearance sink + Hepatocyte episomal transduction +
         capsid-specific CD8+ T-cell hepatotoxicity (ALT elevation & steroid prophylaxis).
       - Target tissues: CNS/Brain Parenchyma (saturable BBB transcytosis + direct IT CSF
         depot), Cardiac/Skeletal Muscle, Dorsal Root Ganglia (DRG sensory axonopathy
         toxicity compartment), and Spleen/RES.
       - Complement alternative-pathway activation & Thrombotic Microangiopathy (TMA) risk
         scaling with TOTAL capsid particle load N_total = N_full / full_capsid_fraction,
         quantitatively linking downstream AEX empty/full polishing to clinical safety!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from icosara.capsid import SerotypeSpec, get_serotype


@dataclass(frozen=True)
class ClinicalTherapyPreset:
    """Clinical AAV gene-therapy dosing and physiological scenario preset.

    Attributes:
        preset_id: Short identifier (e.g., 'sma_cns_aav9', 'hemophilia_b_aav8').
        indication: Clinical indication description.
        serotype: AAV serotype name.
        modality: 'ssAAV' or 'scAAV'.
        target_organ: Primary efficacy organ ('cns', 'liver', 'muscle').
        route: Administration route ('iv' or 'intrathecal').
        default_dose_vg_kg: Standard clinical vector genome dose (vg / kg).
        body_weight_kg: Reference patient body weight (kg).
        therapeutic_threshold_pct: Minimum transgene protein % of normal for clinical efficacy.
        steroid_prophylaxis: Whether prophylactic prednisolone suppresses CD8+ T-cell clearance.
    """

    preset_id: str
    indication: str
    serotype: str
    modality: str
    target_organ: str
    route: str
    default_dose_vg_kg: float
    body_weight_kg: float
    therapeutic_threshold_pct: float
    steroid_prophylaxis: bool = True


THERAPY_PRESETS: Dict[str, ClinicalTherapyPreset] = {
    "sma_cns_aav9": ClinicalTherapyPreset(
        preset_id="sma_cns_aav9",
        indication="Spinal Muscular Atrophy (SMN1 CNS motor neurons)",
        serotype="AAV9",
        modality="scAAV",
        target_organ="cns",
        route="iv",
        default_dose_vg_kg=1.1e14,
        body_weight_kg=8.5,
        therapeutic_threshold_pct=25.0,
        steroid_prophylaxis=True,
    ),
    "hemophilia_b_aav8": ClinicalTherapyPreset(
        preset_id="hemophilia_b_aav8",
        indication="Hemophilia B (Factor IX-Padua hepatic expression)",
        serotype="AAV8",
        modality="ssAAV",
        target_organ="liver",
        route="iv",
        default_dose_vg_kg=2.0e13,
        body_weight_kg=70.0,
        therapeutic_threshold_pct=15.0,
        steroid_prophylaxis=True,
    ),
    "dmd_muscle_aavrh10": ClinicalTherapyPreset(
        preset_id="dmd_muscle_aavrh10",
        indication="Duchenne Muscular Dystrophy (micro-dystrophin cardiac/skeletal)",
        serotype="AAVrh10",
        modality="ssAAV",
        target_organ="muscle",
        route="iv",
        default_dose_vg_kg=1.3e14,
        body_weight_kg=24.0,
        therapeutic_threshold_pct=30.0,
        steroid_prophylaxis=True,
    ),
    "cns_it_phpeb": ClinicalTherapyPreset(
        preset_id="cns_it_phpeb",
        indication="Neurodegenerative CNS Gene Replacement (Intrathecal engineered capsid)",
        serotype="PHP.eB",
        modality="scAAV",
        target_organ="cns",
        route="intrathecal",
        default_dose_vg_kg=2.5e13,
        body_weight_kg=60.0,
        therapeutic_threshold_pct=30.0,
        steroid_prophylaxis=True,
    ),
}


@dataclass(frozen=True)
class IntracellularTransductionResult:
    """Output of the 8-state intracellular AAV transduction ODE model.

    Attributes:
        modality: 'ssAAV' or 'scAAV'.
        times_h: Simulation time vector (hours).
        extracellular: Extracellular viral genomes per cell (MOI scale).
        endosomal: Combined early + late endosomal vector copies per cell.
        nuclear_uncoated: Uncoated nuclear ssDNA copies per cell.
        ds_episomes: Transcriptionally active double-stranded episomes per cell.
        transgene_protein: Relative therapeutic protein expression (normalized units).
        peak_episomes_per_cell: Maximum active dsDNA episomes achieved per cell.
        time_to_half_max_expression_h: Onset latency T_50 to reach 50% peak expression (h).
        transduction_efficiency: Fraction of initial MOI converted into active episomes.
    """

    modality: str
    times_h: NDArray[np.float64]
    extracellular: NDArray[np.float64]
    endosomal: NDArray[np.float64]
    nuclear_uncoated: NDArray[np.float64]
    ds_episomes: NDArray[np.float64]
    transgene_protein: NDArray[np.float64]
    peak_episomes_per_cell: float
    time_to_half_max_expression_h: float
    transduction_efficiency: float


@dataclass(frozen=True)
class PBPKSimulationResult:
    """Output of the 14-state whole-body AAV gene-therapy PBPK-PD-Tox simulation.

    Attributes:
        preset: Clinical therapy preset configuration.
        serotype: AAV serotype specification.
        dose_vg_kg: Administered vector genome dose (vg / kg).
        total_capsid_dose_cp_kg: Total capsid particle load = dose_vg_kg / full_frac (cp / kg).
        full_capsid_fraction: Drug product full-capsid fraction [0.1, 1.0].
        baseline_nab_titer: Pre-existing patient anti-AAV neutralizing antibody reciprocal titer.
        days: Time vector (days).
        plasma_vg_ml: Free plasma AAV vector genomes (vg / mL).
        liver_vg_per_diploid_genome: Hepatocyte vector genome copies per diploid cell (vg/dg).
        cns_vg_per_diploid_genome: Brain parenchyma copies per diploid cell (vg/dg).
        muscle_vg_per_diploid_genome: Cardiac/skeletal muscle copies per diploid cell (vg/dg).
        drg_vg_per_diploid_genome: Dorsal Root Ganglion sensory neuron copies per diploid cell.
        target_expression_pct: Therapeutic transgene protein expression (% of normal).
        peak_alt_ul: Peak serum alanine aminotransferase liver injury biomarker (U/L; normal < 40).
        complement_tma_risk: Complement C5b-9 / TMA acute toxicity probability proxy [0, 1].
        drg_axonopathy_risk: Dorsal Root Ganglion sensory toxicity risk index [0, 1].
        therapeutic_index: Ratio of plateau target efficacy (%) to composite safety risk score.
        intracellular_profile: Coupled cellular transduction kinetics for the chosen modality.
        mass_balance_rel_error: Relative vector-particle conservation check during distribution.
    """

    preset: ClinicalTherapyPreset
    serotype: SerotypeSpec
    dose_vg_kg: float
    total_capsid_dose_cp_kg: float
    full_capsid_fraction: float
    baseline_nab_titer: float
    days: NDArray[np.float64]
    plasma_vg_ml: NDArray[np.float64]
    liver_vg_per_diploid_genome: NDArray[np.float64]
    cns_vg_per_diploid_genome: NDArray[np.float64]
    muscle_vg_per_diploid_genome: NDArray[np.float64]
    drg_vg_per_diploid_genome: NDArray[np.float64]
    target_expression_pct: NDArray[np.float64]
    peak_alt_ul: float
    complement_tma_risk: float
    drg_axonopathy_risk: float
    therapeutic_index: float
    intracellular_profile: IntracellularTransductionResult
    mass_balance_rel_error: float


def get_therapy_preset(preset_id: str) -> ClinicalTherapyPreset:
    """Retrieve a clinical gene-therapy PBPK preset by identifier."""
    key = preset_id.strip().lower()
    if key not in THERAPY_PRESETS:
        valid = ", ".join(sorted(THERAPY_PRESETS.keys()))
        raise ValueError(f"Unknown preset '{preset_id}'. Valid presets: {valid}")
    return THERAPY_PRESETS[key]


def simulate_intracellular_transduction(
    modality: str = "ssAAV",
    moi: float = 1.0e4,
    aavr_kd_nm: float = 16.5,
    t_end_h: float = 168.0,
    n_points: int = 85,
) -> IntracellularTransductionResult:
    """Solve the 8-state stiff ODE cascade of intracellular AAV transduction.

    States y = [E_ext, R_bound, End_early, End_late, Cyto_mt, Nuc_ss, Episome_ds, mRNA, Prot]:
      - For ssAAV: second-strand DNA synthesis k_2nd = 0.014 h^-1 (slow, rate-limiting).
      - For scAAV: intramolecular hairpin self-annealing k_2nd = 0.28 h^-1 (20x faster!).

    Args:
        modality: 'ssAAV' or 'scAAV'.
        moi: Multiplicity of infection (vector genomes per target cell).
        aavr_kd_nm: Capsid dissociation constant for AAVR entry receptor (nM).
        t_end_h: Simulation horizon (hours).
        n_points: Output sampling points.

    Returns:
        IntracellularTransductionResult capturing episomal conversion & expression onset.
    """
    if modality not in ("ssAAV", "scAAV"):
        raise ValueError("modality must be 'ssAAV' or 'scAAV'")
    if moi <= 0.0:
        raise ValueError("moi must be strictly positive")

    k_bind = 0.18 / (1.0 + aavr_kd_nm / 35.0)  # h^-1
    k_endo = 0.65       # receptor-mediated endocytosis
    k_mat = 0.42        # early -> late acidified endosome
    k_deg_lyso = 0.30   # lysosomal degradation loss
    k_esc = 0.16        # VP1u PLA2 phospholipase endosomal escape
    k_deg_ub = 0.24     # ubiquitin-proteasome cytoplasmic clearance
    k_nuc = 0.18        # retrograde dynein transport & nuclear pore entry
    k_uncoat = 0.12     # capsid uncoating in nucleoplasm
    k_2nd = 0.28 if modality == "scAAV" else 0.014  # second-strand synthesis / self-annealing
    k_ss_deg = 0.022    # exonuclease loss of uncoated ssDNA before conversion
    k_epi_decay = 0.00025  # slow episomal dilution
    k_tx = 2.4          # episome transcription to mRNA
    k_mrna_deg = 0.12   # mRNA turnover
    k_tl = 3.2          # mRNA translation
    k_prot_deg = 0.035  # therapeutic protein turnover

    def rhs(_t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        e_ext, r_b, ee, el, cy, nuc, epi, mrna, prot = y
        d_ext = -k_bind * e_ext
        d_rb = k_bind * e_ext - k_endo * r_b
        d_ee = k_endo * r_b - (k_mat + 0.08) * ee
        d_el = k_mat * ee - (k_esc + k_deg_lyso) * el
        d_cy = k_esc * el - (k_nuc + k_deg_ub) * cy
        d_nuc = k_nuc * cy - (k_uncoat + 0.05) * nuc
        # Uncoated ssDNA converts to transcriptionally active dsDNA episomes
        d_epi = k_uncoat * (k_2nd / (k_2nd + k_ss_deg)) * nuc - k_epi_decay * epi
        # Saturable transcription & translation
        d_mrna = k_tx * epi / (1.0 + 0.002 * epi) - k_mrna_deg * mrna
        d_prot = k_tl * mrna - k_prot_deg * prot
        return np.array([d_ext, d_rb, d_ee, d_el, d_cy, d_nuc, d_epi, d_mrna, d_prot], dtype=np.float64)

    y0 = np.array([moi, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    t_eval = np.linspace(0.0, t_end_h, max(10, n_points), dtype=np.float64)
    sol = solve_ivp(rhs, (0.0, t_end_h), y0, method="Radau", t_eval=t_eval, rtol=1e-7, atol=1e-9)
    if not sol.success:
        raise RuntimeError(f"Intracellular ODE integration failed: {sol.message}")

    y_mat = np.maximum(sol.y, 0.0)
    epi_curve = y_mat[6, :]
    prot_curve = y_mat[8, :]
    peak_prot = max(float(np.max(prot_curve)), 1e-12)
    half_idx = int(np.argmax(prot_curve >= 0.5 * peak_prot))
    t_half = float(t_eval[half_idx]) if float(prot_curve[half_idx]) >= 0.5 * peak_prot else float(t_end_h)
    peak_epi = float(np.max(epi_curve))

    return IntracellularTransductionResult(
        modality=modality,
        times_h=t_eval,
        extracellular=y_mat[0, :].astype(np.float64),
        endosomal=(y_mat[2, :] + y_mat[3, :]).astype(np.float64),
        nuclear_uncoated=y_mat[5, :].astype(np.float64),
        ds_episomes=epi_curve.astype(np.float64),
        transgene_protein=prot_curve.astype(np.float64),
        peak_episomes_per_cell=peak_epi,
        time_to_half_max_expression_h=t_half,
        transduction_efficiency=float(peak_epi / moi),
    )


def simulate_gene_therapy_pbpk(
    preset_id: str = "sma_cns_aav9",
    dose_vg_kg: float | None = None,
    full_capsid_fraction: float = 0.85,
    baseline_nab_titer: float = 5.0,
    tropism_boost: float = 1.0,
    steroid_prophylaxis: bool | None = None,
    t_end_days: float = 120.0,
    n_points: int = 91,
) -> PBPKSimulationResult:
    """Solve the 14-state whole-body AAV gene-therapy PBPK-PD-Toxicity ODE system.

    State vector y (scaled in units of 1e12 vector genomes for numerical conditioning):
      0: V_plasma    - Free circulating full vector genomes in blood plasma
      1: V_csf       - Intrathecal cerebrospinal fluid depot (active for IT route)
      2: V_kupffer   - Reticuloendothelial / liver Kupffer macrophage sequestered vector
      3: V_liv_ext   - Liver interstitial / hepatocyte entry pool
      4: E_liv       - Transcriptionally active hepatocyte dsDNA episomes
      5: V_cns_ext   - CNS / brain interstitial vector pool
      6: E_cns       - CNS neuronal / glial active dsDNA episomes
      7: V_mus_ext   - Cardiac & skeletal muscle interstitial pool
      8: E_mus       - Muscle fiber active dsDNA episomes
      9: V_drg_ext   - Dorsal Root Ganglion sensory neuron entry pool
     10: E_drg       - DRG sensory neuron episomes (drives DRG axonopathy risk!)
     11: V_spleen    - Spleen / off-target lymphoid clearance pool
     12: T_cd8       - Capsid-specific cytotoxic CD8+ T-cell effector expansion (normalized)
     13: P_target    - Therapeutic transgene protein level (% of normal physiological level)

    Args:
        preset_id: Clinical therapy preset name.
        dose_vg_kg: Vector genome dose (vg / kg). Uses preset default if None.
        full_capsid_fraction: Fraction of intact full capsids in drug product [0.10, 1.0].
            Lower full fraction injects excess empty capsids (higher total capsid load,
            elevating Kupffer saturation, CD8+ capsid antigenicity, and complement TMA!).
        baseline_nab_titer: Pre-existing anti-AAV neutralizing IgG reciprocal titer (>= 0).
        tropism_boost: Multiplicative target-tissue uptake multiplier from engineered capsid.
        steroid_prophylaxis: Override preset corticosteroid immunosuppression flag.
        t_end_days: Clinical follow-up duration (days).
        n_points: Number of output time points.

    Returns:
        PBPKSimulationResult with organ biodistribution, transgene % normal, and safety indices.
    """
    preset = get_therapy_preset(preset_id)
    spec = get_serotype(preset.serotype)

    dose = float(preset.default_dose_vg_kg if dose_vg_kg is None else dose_vg_kg)
    if dose <= 0.0:
        raise ValueError("dose_vg_kg must be strictly positive")
    if not (0.10 <= full_capsid_fraction <= 1.0):
        raise ValueError("full_capsid_fraction must lie in [0.10, 1.0]")
    if baseline_nab_titer < 0.0:
        raise ValueError("baseline_nab_titer must be non-negative")

    use_steroids = preset.steroid_prophylaxis if steroid_prophylaxis is None else steroid_prophylaxis

    bw = preset.body_weight_kg
    total_vg = dose * bw  # total full vector genomes administered
    total_cp_per_kg = dose / full_capsid_fraction
    scale = 1.0e12  # ODE unit = 1e12 vector genomes
    dose_scaled = total_vg / scale

    # Physiological scaling by body weight
    plasma_vol_ml = 43.0 * bw
    # Approximate diploid cell counts (scaled to 1e12) per organ
    cells_liver_1e12 = max(1e-4, 0.14 * (bw / 70.0))      # ~1.4e11 hepatocytes in 70 kg adult
    cells_cns_1e12 = max(1e-4, 0.085 * ((bw / 70.0) ** 0.35))  # ~8.5e10 neurons
    cells_muscle_1e12 = max(1e-4, 0.35 * (bw / 70.0))     # myonuclei
    cells_drg_1e12 = max(1e-5, 0.0012 * ((bw / 70.0) ** 0.3))

    # Serotype tropism-driven tissue clearance rates (day^-1)
    t_liv = spec.tissue_baseline.get("liver", 0.70)
    t_cns = spec.tissue_baseline.get("cns_bbb", 0.50)
    t_mus = spec.tissue_baseline.get("cardiac_muscle", 0.65)

    boost_liv = tropism_boost if preset.target_organ == "liver" else 1.0
    boost_cns = tropism_boost if preset.target_organ == "cns" else 1.0
    boost_mus = tropism_boost if preset.target_organ == "muscle" else 1.0

    # Pre-existing NAb neutralizes systemic plasma capsids rapidly via Hill kinetics
    # Empty capsids act partly as NAb decoys while increasing complement/T-cell burden
    decoy_ratio = 1.0 / full_capsid_fraction
    eff_nab = baseline_nab_titer / (1.0 + 0.18 * (decoy_ratio - 1.0))
    k_nab_clear = 18.0 * (eff_nab / (eff_nab + 12.0))  # day^-1

    # Saturable Kupffer clearance sink (Michaelis-Menten on total capsid concentration)
    k_kupffer_max = 1.85
    km_kupffer = 40.0 * (bw / 70.0)

    k_liv_up = 1.65 * t_liv * boost_liv
    # BBB transcytosis is strictly lower than hepatic uptake for IV delivery
    k_bbb_up = 0.065 * t_cns * boost_cns
    k_mus_up = 0.42 * t_mus * boost_mus
    k_drg_up = 0.018 * (0.4 + 0.6 * t_cns)
    k_spleen_up = 0.38
    k_csf_to_cns = 2.6 * (0.6 + 0.4 * t_cns * boost_cns)
    k_csf_to_drg = 0.22
    k_csf_to_plasma = 0.95  # arachnoid granulation CSF drainage to systemic blood

    # Episomal conversion rate (scAAV converts much faster than ssAAV!)
    k_conv = 0.55 if preset.modality == "scAAV" else 0.085
    k_ext_loss = 0.48
    k_epi_dil = 0.0012  # slow somatic cell turnover dilution (day^-1)

    # Capsid-specific CD8+ T-cell response triggered around days 14-42 by total capsid dose
    antigen_load = (total_cp_per_kg / 1.0e14)
    steroid_factor = 0.28 if use_steroids else 1.0
    k_tcell_prolif = 0.24 * steroid_factor * (antigen_load / (antigen_load + 0.45))
    k_tcell_decay = 0.095
    k_tcell_kill_liv = 0.018  # hepatocyte clearance rate per unit active CD8+ T-cell

    # Transgene expression kinetics (% of physiological normal)
    k_expr_prod = 14.0
    k_expr_clear = 0.18

    def rhs(t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        (
            v_pl, v_csf, v_kup, v_liv, e_liv,
            v_cns, e_cns, v_mus, e_mus, v_drg,
            e_drg, v_spl, t_cd8, p_tgt,
        ) = np.maximum(y, 0.0)

        kup_flux = k_kupffer_max * v_pl / (1.0 + (v_pl * decoy_ratio) / max(km_kupffer, 1e-6))
        nab_flux = k_nab_clear * v_pl
        liv_flux = k_liv_up * v_pl
        cns_iv_flux = k_bbb_up * v_pl / (1.0 + 0.004 * v_pl)
        mus_flux = k_mus_up * v_pl
        drg_iv_flux = k_drg_up * v_pl
        spl_flux = k_spleen_up * v_pl

        csf_cns_flux = k_csf_to_cns * v_csf
        csf_drg_flux = k_csf_to_drg * v_csf
        csf_pl_flux = k_csf_to_plasma * v_csf

        d_v_pl = (
            csf_pl_flux - nab_flux - kup_flux - liv_flux
            - cns_iv_flux - mus_flux - drg_iv_flux - spl_flux
        )
        d_v_csf = -(csf_cns_flux + csf_drg_flux + csf_pl_flux)
        d_v_kup = kup_flux - 0.15 * v_kup

        d_v_liv = liv_flux - (k_conv + k_ext_loss) * v_liv
        d_e_liv = k_conv * v_liv - (k_epi_dil + k_tcell_kill_liv * t_cd8) * e_liv

        d_v_cns = cns_iv_flux + csf_cns_flux - (k_conv + k_ext_loss) * v_cns
        d_e_cns = k_conv * v_cns - 0.0002 * e_cns  # post-mitotic neurons retain episomes

        d_v_mus = mus_flux - (k_conv + k_ext_loss) * v_mus
        d_e_mus = k_conv * v_mus - 0.0005 * e_mus

        d_v_drg = drg_iv_flux + csf_drg_flux - (k_conv + k_ext_loss) * v_drg
        d_e_drg = k_conv * v_drg - 0.0003 * e_drg

        d_v_spl = spl_flux - 0.20 * v_spl

        # Delayed capsid-peptide MHC-I presentation window peaking around days 14-45
        antigen_window = math.exp(-((t - 28.0) / 18.0) ** 2)
        d_t_cd8 = k_tcell_prolif * antigen_window * (1.0 + 0.02 * e_liv / cells_liver_1e12) - k_tcell_decay * t_cd8

        # Target organ transgene protein expression (% normal) saturating smoothly near 120%
        if preset.target_organ == "liver":
            target_vg_dg = e_liv / cells_liver_1e12
            ec50 = 1.8
        elif preset.target_organ == "cns":
            target_vg_dg = e_cns / cells_cns_1e12
            ec50 = 0.45
        else:
            target_vg_dg = e_mus / cells_muscle_1e12
            ec50 = 1.2

        target_drive = 115.0 * (target_vg_dg / (target_vg_dg + ec50))
        d_p_tgt = (k_expr_prod / 100.0) * target_drive - k_expr_clear * p_tgt

        return np.array(
            [
                d_v_pl, d_v_csf, d_v_kup, d_v_liv, d_e_liv,
                d_v_cns, d_e_cns, d_v_mus, d_e_mus, d_v_drg,
                d_e_drg, d_v_spl, d_t_cd8, d_p_tgt,
            ],
            dtype=np.float64,
        )

    y0 = np.zeros(14, dtype=np.float64)
    if preset.route == "intrathecal":
        y0[1] = dose_scaled
    else:
        y0[0] = dose_scaled

    t_eval = np.linspace(0.0, t_end_days, max(15, n_points), dtype=np.float64)
    sol = solve_ivp(rhs, (0.0, t_end_days), y0, method="Radau", t_eval=t_eval, rtol=1e-7, atol=1e-10)
    if not sol.success:
        raise RuntimeError(f"PBPK integration failed: {sol.message}")

    y_mat = np.maximum(sol.y, 0.0)
    plasma_vg_ml = (y_mat[0, :] * scale) / plasma_vol_ml
    liv_vg_dg = y_mat[4, :] / cells_liver_1e12
    cns_vg_dg = y_mat[6, :] / cells_cns_1e12
    mus_vg_dg = y_mat[8, :] / cells_muscle_1e12
    drg_vg_dg = y_mat[10, :] / cells_drg_1e12
    expr_pct = y_mat[13, :]

    # Clinical toxicity biomarkers:
    # 1. Peak serum ALT (U/L): baseline 22 U/L + CD8+ hepatocyte lysis + high hepatic capsid load
    peak_tcell = float(np.max(y_mat[12, :]))
    peak_liv_load = float(np.max(liv_vg_dg))
    peak_alt = float(22.0 + 185.0 * peak_tcell * (1.0 + 0.06 * peak_liv_load) * (1.0 + 0.25 * (decoy_ratio - 1.0)))

    # 2. Complement C5b-9 / TMA risk driven strictly by TOTAL capsid particles (empty + full!)
    # Risk escalates rapidly above 1.5e14 total capsids/kg (matching clinical AAV9/DMD observations)
    tma_x = (total_cp_per_kg / 2.2e14) ** 2.1 * (1.0 + 0.15 * math.log1p(baseline_nab_titer))
    tma_risk = float(tma_x / (1.0 + tma_x))

    # 3. Dorsal Root Ganglion sensory axonopathy driven by peak DRG transgene episomal load
    peak_drg = float(np.max(drg_vg_dg))
    drg_risk = float((peak_drg ** 1.6) / ((peak_drg ** 1.6) + (3.5 ** 1.6)))

    # Composite therapeutic index: steady-state efficacy / (safety risk floor)
    plateau_eff = float(expr_pct[-1])
    alt_penalty = max(0.0, (peak_alt - 40.0) / 160.0)
    composite_tox = max(0.05, 0.45 * tma_risk + 0.35 * drg_risk + 0.20 * min(1.5, alt_penalty))
    ti = float((plateau_eff / max(preset.therapeutic_threshold_pct, 1.0)) / composite_tox)

    # Conservation check: verify initial distributed compartments never exceed administered dose
    total_vg_tracked = np.sum(y_mat[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], :], axis=0)
    overshoot = float(max(0.0, np.max(total_vg_tracked) - dose_scaled) / max(dose_scaled, 1e-12))

    intra = simulate_intracellular_transduction(
        modality=preset.modality,
        moi=1.0e4,
        aavr_kd_nm=spec.aavr_kd_nm,
    )

    return PBPKSimulationResult(
        preset=preset,
        serotype=spec,
        dose_vg_kg=dose,
        total_capsid_dose_cp_kg=float(total_cp_per_kg),
        full_capsid_fraction=float(full_capsid_fraction),
        baseline_nab_titer=float(baseline_nab_titer),
        days=t_eval,
        plasma_vg_ml=plasma_vg_ml.astype(np.float64),
        liver_vg_per_diploid_genome=liv_vg_dg.astype(np.float64),
        cns_vg_per_diploid_genome=cns_vg_dg.astype(np.float64),
        muscle_vg_per_diploid_genome=mus_vg_dg.astype(np.float64),
        drg_vg_per_diploid_genome=drg_vg_dg.astype(np.float64),
        target_expression_pct=expr_pct.astype(np.float64),
        peak_alt_ul=peak_alt,
        complement_tma_risk=tma_risk,
        drg_axonopathy_risk=drg_risk,
        therapeutic_index=ti,
        intracellular_profile=intra,
        mass_balance_rel_error=overshoot,
    )
