"""AAV genome packaging biophysics, ITR hairpin thermodynamics, and Rep68 motor kinetics.

Models the physical limits governing Adeno-Associated Virus (AAV) DNA encapsidation:
  1. ITR T-shaped hairpin secondary-structure thermodynamics via SantaLucia (1998)
     unified nearest-neighbor enthalpy/entropy tables plus CpG / TLR9 innate
     immunogenicity scoring for ssAAV and self-complementary scAAV cassettes.
  2. Continuum polymer-physics confinement free energy inside a 25 nm icosahedral
     capsid cavity:
       F_conf(L) = F_bend(L) + F_elec(L; I, [Mg2+]) + F_ent(L)
     combining Worm-Like Chain (WLC) inverse-spool bending energy, counterion-screened
     Manning-Oosawa / Debye-Huckel electrostatic repulsion between closely packed DNA
     strands, and entropic confinement penalty, producing internal osmotic pressure
     P_int(L) (MPa / atm) and resisting insertion force F_res(L) (pN).
  3. Rep68/78 AAA+ helicase motor Bell-Evans force-velocity stall kinetics capturing
     the canonical 4.7-5.0 kb AAV packaging cliff, full-genome vs. truncated partial
     capsid fractions, and packaged genome-length histogram.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import numpy as np
from numpy.typing import NDArray

from icosara.capsid import SerotypeSpec, get_serotype

# Physical constants
K_B_PN_NM_310K: float = 4.28209  # k_B * T at 310.15 K in pN * nm
PN_NM_PER_KCAL_MOL: float = 6.9477  # 1 kcal/mol = 6.9477 pN * nm per molecule
R_GAS_KCAL: float = 1.98720425864083e-3  # kcal / (mol * K)

# SantaLucia (1998) unified DNA nearest-neighbor parameters: (dH kcal/mol, dS cal/(mol*K))
NN_DNA_PARAMS: Dict[str, Tuple[float, float]] = {
    "AA": (-7.9, -22.2), "TT": (-7.9, -22.2),
    "AT": (-7.2, -20.4), "TA": (-7.2, -21.3),
    "CA": (-8.5, -22.7), "TG": (-8.5, -22.7),
    "GT": (-8.4, -22.4), "AC": (-8.4, -22.4),
    "CT": (-7.8, -21.0), "AG": (-7.8, -21.0),
    "GA": (-8.2, -22.2), "TC": (-8.2, -22.2),
    "CG": (-10.6, -27.2), "GC": (-9.8, -24.4),
    "GG": (-8.0, -19.9), "CC": (-8.0, -19.9),
}

# Canonical AAV2 145-nt ITR flip orientation sequence (left T-hairpin arm)
AAV2_ITR_SEQ: str = (
    "TTGGCCACTCCCTCTCTGCGCGCTCGCTCGCTCACTGAGGCCGGGCGACCAAAGGTCGCCCGACGCCCGGG"
    "CTTTGCCCGGGCGGCCTCAGTGAGCGAGCGAGCGCGCAGAGAGGGAGTGGCCAACTCCATCACTAGGGGTTCCT"
)


@dataclass(frozen=True)
class VectorCassetteProfile:
    """Sequence and thermodynamic characterization of an AAV vector genome cassette.

    Attributes:
        modality: 'ssAAV' (single-stranded, ~4.7 kb limit) or 'scAAV' (self-complementary, ~2.4 kb).
        genome_length_kb: Total ITR-to-ITR vector genome length (kb; effective packaged duplex
            equivalent is 2x for scAAV inside the cavity).
        effective_packaged_kb: Effective nucleotide burden inside capsid cavity (kb ssDNA equiv).
        gc_fraction: Fractional G+C content of transgene cassette [0, 1].
        cpg_obs_exp: Observed-to-expected CpG dinucleotide ratio (TLR9 immunogenicity driver).
        tlr9_risk_score: Predicted innate TLR9 CpG immunogenicity index [0, 1].
        itr_hairpin_dg_kcal: SantaLucia nearest-neighbor folding free energy of ITR hairpin (kcal/mol).
        itr_tm_celsius: Estimated melting temperature of the ITR stem-loop (deg C).
        dna_mass_kda: Molecular weight of the packaged DNA payload (kDa).
    """

    modality: str
    genome_length_kb: float
    effective_packaged_kb: float
    gc_fraction: float
    cpg_obs_exp: float
    tlr9_risk_score: float
    itr_hairpin_dg_kcal: float
    itr_tm_celsius: float
    dna_mass_kda: float


@dataclass(frozen=True)
class ConfinementState:
    """Instantaneous continuum polymer mechanics of DNA confined in an AAV capsid.

    Attributes:
        packaged_kb: Packaged length (kb ssDNA equivalent).
        packing_fraction: Volume fraction of capsid cavity occupied by hydrated DNA [0, 1).
        strand_spacing_nm: Mean center-to-center hexagonal strand spacing d_s (nm).
        bending_energy_kt: Worm-Like Chain bending energy (units of k_B*T).
        electrostatic_energy_kt: Screened electrostatic repulsion energy (units of k_B*T).
        entropic_energy_kt: Confinement entropic penalty (units of k_B*T).
        total_free_energy_kt: Total confinement free energy F_conf (units of k_B*T).
        resisting_force_pn: Mechanical force resisting DNA insertion dF/dL (pN).
        internal_pressure_mpa: Internal osmotic capsid pressure P_int (MPa).
        internal_pressure_atm: Internal osmotic capsid pressure P_int (atm).
        motor_velocity_bp_s: Instantaneous Rep68/78 helicase translocation speed (bp/s).
    """

    packaged_kb: float
    packing_fraction: float
    strand_spacing_nm: float
    bending_energy_kt: float
    electrostatic_energy_kt: float
    entropic_energy_kt: float
    total_free_energy_kt: float
    resisting_force_pn: float
    internal_pressure_mpa: float
    internal_pressure_atm: float
    motor_velocity_bp_s: float


@dataclass(frozen=True)
class PackagingSimulationResult:
    """End-to-end packaging cliff and capsid-population distribution output.

    Attributes:
        serotype: Parent AAV serotype specification.
        cassette: Vector genome cassette sequence/ITR profile.
        mg_mm: Free divalent Mg2+ concentration inside host nucleus/packaging buffer (mM).
        ionic_strength_mm: Monovalent Na+/K+ ionic strength (mM).
        rep_stall_force_pn: Rep68/78 AAA+ helicase motor stall force F_stall (pN).
        length_grid_kb: Monotone packaging progress grid from 0.2 kb to effective genome length.
        force_curve_pn: Resisting force F_res(L) along length_grid_kb (pN).
        pressure_curve_atm: Internal osmotic pressure P_int(L) along length_grid_kb (atm).
        velocity_curve_bp_s: Motor velocity v(L) along length_grid_kb (bp/s).
        terminal_state: ConfinementState at full target genome length.
        full_capsid_fraction: Fraction of nucleated capsids achieving full-length packaging [0, 1].
        partial_capsid_fraction: Fraction of stalled/truncated partially filled capsids [0, 1].
        empty_capsid_fraction: Fraction of empty capsids failing initiation/packaging [0, 1].
        mean_packaged_kb: Mean packaged length across non-empty (partial + full) capsids (kb).
        truncation_bins_kb: Histogram bin centers for packaged genome length distribution (kb).
        truncation_probs: Probability density across truncation_bins_kb (sums to 1.0 over non-empty).
        packaging_time_s: Total Rep68 translocation time to reach full genome length (s).
    """

    serotype: SerotypeSpec
    cassette: VectorCassetteProfile
    mg_mm: float
    ionic_strength_mm: float
    rep_stall_force_pn: float
    length_grid_kb: NDArray[np.float64]
    force_curve_pn: NDArray[np.float64]
    pressure_curve_atm: NDArray[np.float64]
    velocity_curve_bp_s: NDArray[np.float64]
    terminal_state: ConfinementState
    full_capsid_fraction: float
    partial_capsid_fraction: float
    empty_capsid_fraction: float
    mean_packaged_kb: float
    truncation_bins_kb: NDArray[np.float64]
    truncation_probs: NDArray[np.float64]
    packaging_time_s: float


def compute_itr_hairpin_thermodynamics(
    itr_sequence: str = AAV2_ITR_SEQ,
    na_mm: float = 150.0,
    mg_mm: float = 2.0,
    temperature_k: float = 310.15,
) -> Tuple[float, float]:
    """Compute SantaLucia nearest-neighbor folding dG and T_m of an AAV ITR T-hairpin.

    Models the 42-bp double-stranded A-stem plus B/B' and C/C' cross-arm stems
    characteristic of the AAV2 145-nt inverted terminal repeat, with Owczarzy
    monovalent/divalent salt correction on conformational entropy.

    Args:
        itr_sequence: DNA sequence of the ITR (5'->3').
        na_mm: Monovalent cation concentration (mM).
        mg_mm: Divalent Mg2+ concentration (mM).
        temperature_k: Temperature (K).

    Returns:
        Tuple of (delta_g_kcal_mol, tm_celsius).
    """
    seq = itr_sequence.strip().upper()
    if len(seq) < 40:
        raise ValueError("itr_sequence must contain at least 40 nucleotides")

    # Effective paired stem length in the folded T-shaped ITR (~54 canonical base pairs)
    stem_len = min(54, len(seq) // 2)
    stem = seq[:stem_len]

    dh_total = 0.2  # helix initiation enthalpy (kcal/mol)
    ds_total = -5.7  # helix initiation entropy (cal/(mol*K))
    for i in range(len(stem) - 1):
        dinuc = stem[i:i + 2]
        dh, ds = NN_DNA_PARAMS.get(dinuc, (-8.0, -21.5))
        dh_total += dh
        ds_total += ds

    # Loop closure penalties for the two B/C terminal triloops + 3-way T-junction
    dh_total += 4.2
    ds_total -= 14.5

    # Owczarzy-inspired effective monovalent + Mg2+ salt stabilization on entropy
    eff_salt_m = max(1e-4, (na_mm / 1000.0) + 4.0 * math.sqrt(max(mg_mm, 0.0) / 1000.0))
    ds_salt = ds_total + 0.368 * float(stem_len) * math.log(eff_salt_m)

    dg_kcal = dh_total - temperature_k * (ds_salt / 1000.0)
    # Intramolecular unimolecular hairpin T_m = dH / dS (Kelvin)
    tm_k = (dh_total * 1000.0) / min(ds_salt, -1.0)
    return float(dg_kcal), float(tm_k - 273.15)


def analyze_vector_cassette(
    genome_length_kb: float = 4.5,
    modality: str = "ssAAV",
    gc_fraction: float = 0.52,
    cpg_depletion_factor: float = 0.35,
    na_mm: float = 150.0,
    mg_mm: float = 2.0,
) -> VectorCassetteProfile:
    """Analyze AAV vector cassette sequence properties, ITR stability, and TLR9 risk.

    Args:
        genome_length_kb: Construct length from 5'-ITR to 3'-ITR (kb). For scAAV,
            specify the coding transgene + ITR length (typically 1.8-2.4 kb); the
            self-complementary duplex inside the capsid occupies 2 * genome_length_kb.
        modality: 'ssAAV' or 'scAAV'.
        gc_fraction: Target G+C fraction of cassette in [0.25, 0.75].
        cpg_depletion_factor: CpG depletion engineering ratio in [0.05, 1.2]
            (1.0 = unoptimized CpG density; 0.1 = heavily CpG-depleted).
        na_mm: Monovalent salt concentration (mM).
        mg_mm: Free Mg2+ concentration (mM).

    Returns:
        VectorCassetteProfile with packaged DNA mass, ITR thermodynamics, and TLR9 risk.
    """
    if modality not in ("ssAAV", "scAAV"):
        raise ValueError("modality must be 'ssAAV' or 'scAAV'")
    if genome_length_kb <= 0.5 or genome_length_kb > 6.5:
        raise ValueError("genome_length_kb must be in (0.5, 6.5] kb")
    if not (0.20 <= gc_fraction <= 0.80):
        raise ValueError("gc_fraction must lie in [0.20, 0.80]")

    effective_kb = genome_length_kb if modality == "ssAAV" else 2.0 * genome_length_kb
    # Average ssDNA nucleotide molecular weight ~ 327.0 Da => 0.327 kDa per nt => 327.0 kDa/kb
    dna_mass_kda = float(effective_kb * 327.0)

    # Observed/expected CpG ratio & TLR9 innate immune sensor activation risk
    # scAAV activates TLR9 more strongly than ssAAV due to rapid double-stranded exposure
    cpg_oe = float(max(0.02, min(1.25, cpg_depletion_factor * (0.45 + 0.85 * gc_fraction))))
    modality_mult = 1.35 if modality == "scAAV" else 1.0
    raw_tlr9 = 1.0 - math.exp(-1.45 * cpg_oe * modality_mult * (effective_kb / 4.5))
    tlr9_risk = float(max(0.01, min(0.99, raw_tlr9)))

    itr_dg, itr_tm = compute_itr_hairpin_thermodynamics(AAV2_ITR_SEQ, na_mm=na_mm, mg_mm=mg_mm)

    return VectorCassetteProfile(
        modality=modality,
        genome_length_kb=float(genome_length_kb),
        effective_packaged_kb=float(effective_kb),
        gc_fraction=float(gc_fraction),
        cpg_obs_exp=cpg_oe,
        tlr9_risk_score=tlr9_risk,
        itr_hairpin_dg_kcal=itr_dg,
        itr_tm_celsius=itr_tm,
        dna_mass_kda=dna_mass_kda,
    )


def compute_dna_confinement_state(
    packaged_kb: float,
    inner_radius_nm: float = 10.55,
    modality: str = "ssAAV",
    mg_mm: float = 2.0,
    ionic_strength_mm: float = 150.0,
    rep_stall_force_pn: float = 44.0,
    v_max_bp_s: float = 120.0,
) -> ConfinementState:
    """Compute continuum polymer-physics confinement free energy, force, and pressure.

    Evaluates the three additive physical free energy contributions inside a spherical
    icosahedral cavity of radius R_in:
      1. Bending energy (Worm-Like Chain inverse-spool):
           F_bend(L) / (k_B T) = l_p * integral_0^L (1 / r(s)^2) ds
      2. Counterion-screened electrostatic DNA-DNA repulsion (hexagonal packing):
           F_elec(L) / (k_B T) = sqrt(3) * F_0 * L * (d_s + c_screen) * exp(-d_s / c_screen)
         modulated by divalent Mg2+ Manning condensation (higher Mg2+ strongly reduces
         effective linear charge density and lowers resisting pressure).
      3. Entropic confinement free energy (de Gennes / Odijk scaling):
           F_ent(L) / (k_B T) ~ (L / l_eff) * (1 / (1 - phi))^(5/3)
    The resisting force F_res = dF_conf / dL and osmotic pressure P_int = -dF_conf / dV
    are evaluated analytically/central-differentially so force-energy consistency holds!

    Args:
        packaged_kb: Packaged ssDNA-equivalent length inside capsid (kb).
        inner_radius_nm: Internal capsid cavity radius R_in (nm).
        modality: 'ssAAV' or 'scAAV' (scAAV forms rigid duplexes with higher persistence length).
        mg_mm: Free Mg2+ concentration (mM).
        ionic_strength_mm: Monovalent Na+/K+ ionic strength (mM).
        rep_stall_force_pn: Rep68/78 helicase stall force (pN).
        v_max_bp_s: Unloaded helicase motor speed (bp/s).

    Returns:
        ConfinementState with exact energy components, force (pN), pressure (MPa/atm),
        and Bell-Evans translocation speed (bp/s).
    """
    if packaged_kb <= 0.0:
        raise ValueError("packaged_kb must be strictly positive")
    if inner_radius_nm <= 3.0:
        raise ValueError("inner_radius_nm must exceed 3.0 nm")

    v_cavity_nm3 = (4.0 / 3.0) * math.pi * (inner_radius_nm ** 3)

    # Effective DNA contour & hydrated cross-section parameters calibrated to AAV 4.7 kb limit
    # ssDNA forms partial intramolecular hairpins (effective hydrated radius ~ 0.88 nm,
    # rise 0.43 nm/nt, effective l_p ~ 7.5 nm); scAAV duplex has rise 0.34 nm/bp, r ~ 1.15 nm, l_p ~ 38 nm
    if modality == "scAAV":
        n_bp = 0.5 * packaged_kb * 1000.0
        contour_per_kb_nm = 0.5 * 340.0  # 170 nm of duplex per kb of ssDNA-equivalent
        dna_radius_nm = 1.14
        lp_nm = 38.0
        charge_density_factor = 1.32
    else:
        n_bp = packaged_kb * 1000.0
        contour_per_kb_nm = 430.0
        dna_radius_nm = 0.785
        lp_nm = 7.8
        charge_density_factor = 1.0

    # Divalent Mg2+ counterion condensation reduces bare electrostatic amplitude F_0
    mg_condensation = 1.0 / (1.0 + 0.38 * math.sqrt(max(mg_mm, 0.05)))
    # Effective screening decay length c_screen (nm) shrinks with monovalent + divalent salt
    eff_ionic_m = max(0.01, (ionic_strength_mm / 1000.0) + 3.0 * (mg_mm / 1000.0))
    c_screen_nm = 0.27 / math.sqrt(eff_ionic_m / 0.15)
    c_screen_nm = max(0.18, min(0.65, c_screen_nm))

    def _energies_kt(kb_val: float, r_in: float) -> Tuple[float, float, float, float, float]:
        l_nm = kb_val * contour_per_kb_nm
        v_cav = (4.0 / 3.0) * math.pi * (r_in ** 3)
        v_dna = math.pi * (dna_radius_nm ** 2) * l_nm
        phi_raw = v_dna / v_cav
        phi = min(0.94, max(1e-6, phi_raw))

        # Mean hexagonal inter-axial strand spacing d_s (nm) from V_cav = (sqrt(3)/2) * d_s^2 * L
        d_s = math.sqrt((2.0 / math.sqrt(3.0)) * v_cav / max(l_nm, 1.0))

        # 1. WLC inverse-spool bending energy (k_B T)
        # Inner spool radius shrinks as cavity fills: r_eff = r_in * (1 - 0.65 * phi)^(1/3)
        r_spool = max(2.2, r_in * ((1.0 - 0.62 * phi) ** (1.0 / 3.0)))
        e_bend = 0.45 * lp_nm * l_nm / (r_spool ** 2)

        # 2. Screened electrostatic repulsion between packed strands (k_B T)
        # Calibrated to Tzlil/Purohit viral packaging pressure scale (10-50 atm near 4.7-5.0 kb)
        surface_gap = max(0.08, d_s - 1.55 * dna_radius_nm)
        f0_amp = 42.0 * charge_density_factor * mg_condensation
        e_elec = f0_amp * (l_nm / 100.0) * math.exp(-surface_gap / c_screen_nm)

        # 3. Entropic confinement free energy (blows up smoothly as packing approaches jamming)
        free_vol_ratio = max(0.055, 1.0 - phi)
        e_ent = 0.16 * (l_nm / max(lp_nm, 2.0)) * ((1.0 / free_vol_ratio) ** 1.65 - 1.0)

        return e_bend, e_elec, e_ent, phi, d_s

    e_bend, e_elec, e_ent, phi, d_s = _energies_kt(packaged_kb, inner_radius_nm)
    e_total = e_bend + e_elec + e_ent

    # Central finite difference for exact thermodynamic resisting force F_res = dF/dL (pN)
    dkb = max(1e-4, 1e-3 * packaged_kb)
    eb_p, ee_p, en_p, _, _ = _energies_kt(packaged_kb + dkb, inner_radius_nm)
    eb_m, ee_m, en_m, _, _ = _energies_kt(max(1e-5, packaged_kb - dkb), inner_radius_nm)
    df_dkb_kt = ((eb_p + ee_p + en_p) - (eb_m + ee_m + en_m)) / (
        (packaged_kb + dkb) - max(1e-5, packaged_kb - dkb)
    )
    f_res_pn = max(0.0, df_dkb_kt * K_B_PN_NM_310K / contour_per_kb_nm)

    # Central finite difference for internal osmotic pressure P_int = -dF/dV (pN/nm^2 = MPa)
    dr = 1e-3 * inner_radius_nm
    eb_rp, ee_rp, en_rp, _, _ = _energies_kt(packaged_kb, inner_radius_nm + dr)
    eb_rm, ee_rm, en_rm, _, _ = _energies_kt(packaged_kb, inner_radius_nm - dr)
    dv = (4.0 / 3.0) * math.pi * ((inner_radius_nm + dr) ** 3 - (inner_radius_nm - dr) ** 3)
    df_dv_kt_nm3 = ((eb_rp + ee_rp + en_rp) - (eb_rm + ee_rm + en_rm)) / dv
    # 1 pN / nm^2 = 1e-12 N / 1e-18 m^2 = 1e6 Pa = 1.0 MPa; 1 MPa = 9.86923267 atm
    p_mpa = max(0.0, -df_dv_kt_nm3 * K_B_PN_NM_310K)
    p_atm = p_mpa * 9.86923267

    # Bell-Evans force-velocity relationship for Rep68/78 AAA+ helicase motor
    delta_step_nm = 0.34  # 1 bp translocation step
    exponent = min(40.0, max(-40.0, (f_res_pn - rep_stall_force_pn) * delta_step_nm / K_B_PN_NM_310K))
    vel_bp_s = float(v_max_bp_s / (1.0 + math.exp(exponent)))

    _ = n_bp  # retained for clarity
    _ = v_cavity_nm3
    return ConfinementState(
        packaged_kb=float(packaged_kb),
        packing_fraction=float(phi),
        strand_spacing_nm=float(d_s),
        bending_energy_kt=float(e_bend),
        electrostatic_energy_kt=float(e_elec),
        entropic_energy_kt=float(e_ent),
        total_free_energy_kt=float(e_total),
        resisting_force_pn=float(f_res_pn),
        internal_pressure_mpa=float(p_mpa),
        internal_pressure_atm=float(p_atm),
        motor_velocity_bp_s=vel_bp_s,
    )


def simulate_packaging_kinetics(
    serotype: str = "AAV9",
    genome_length_kb: float = 4.5,
    modality: str = "ssAAV",
    mg_mm: float = 2.0,
    ionic_strength_mm: float = 150.0,
    rep_stall_force_pn: float = 44.0,
    base_initiation_eff: float = 0.78,
    n_grid: int = 48,
) -> PackagingSimulationResult:
    """Simulate Rep68/78 genome packaging trajectory, cliff, and partial-capsid spectrum.

    Integrates a force-dependent stalling/dissociation hazard rate lambda(F_res) along
    the packaging reaction coordinate L in [0, L_target]:
        dS(L) / dL = - (k_off(F_res(L)) / v(L)) * S(L)
    where S(L) is the survival probability of the Rep68-genome-capsid complex reaching
    packaged length L without dissociating or cleaving a truncated partial genome.

    Args:
        serotype: AAV serotype name.
        genome_length_kb: Target ITR-to-ITR construct length (kb).
        modality: 'ssAAV' or 'scAAV'.
        mg_mm: Nuclear/buffer Mg2+ concentration (mM).
        ionic_strength_mm: Monovalent salt concentration (mM).
        rep_stall_force_pn: Rep68/78 AAA+ helicase stall force (pN).
        base_initiation_eff: Fraction of assembled capsids initiating ITR docking [0.05, 0.98].
        n_grid: Number of spatial grid points along genome length (>= 12).

    Returns:
        PackagingSimulationResult with pressure/force curves, full/partial/empty fractions,
        and normalized packaged-length truncation distribution.
    """
    spec = get_serotype(serotype)
    cassette = analyze_vector_cassette(
        genome_length_kb=genome_length_kb,
        modality=modality,
        na_mm=ionic_strength_mm,
        mg_mm=mg_mm,
    )
    target_kb = cassette.effective_packaged_kb
    grid_kb = np.linspace(0.2, target_kb, max(12, n_grid), dtype=np.float64)

    forces = np.zeros_like(grid_kb)
    pressures = np.zeros_like(grid_kb)
    velocities = np.zeros_like(grid_kb)

    last_state: ConfinementState | None = None
    for idx, kb in enumerate(grid_kb):
        st = compute_dna_confinement_state(
            packaged_kb=float(kb),
            inner_radius_nm=spec.inner_radius_nm,
            modality=modality,
            mg_mm=mg_mm,
            ionic_strength_mm=ionic_strength_mm,
            rep_stall_force_pn=rep_stall_force_pn,
        )
        forces[idx] = st.resisting_force_pn
        pressures[idx] = st.internal_pressure_atm
        velocities[idx] = st.motor_velocity_bp_s
        last_state = st

    assert last_state is not None

    # Integrate survival probability S(L) against force-accelerated Rep68 off-rate
    # Near F_res >= F_stall, velocity drops exponentially & dissociation climbs -> 4.7-5.0 kb cliff!
    survival = np.ones_like(grid_kb)
    total_time_s = 0.0
    k_off_zero = 0.0018  # basal Rep68 dissociation rate (s^-1)
    delta_off_nm = 0.42  # Bell transition-state distance for premature termination (nm)
    # Over-length steric jamming penalty when approaching cavity capacity (>4.75 kb)
    for i in range(1, len(grid_kb)):
        dkb = float(grid_kb[i] - grid_kb[i - 1])
        f_mid = 0.5 * float(forces[i] + forces[i - 1])
        v_mid = max(0.35, 0.5 * float(velocities[i] + velocities[i - 1]))
        kb_mid = 0.5 * float(grid_kb[i] + grid_kb[i - 1])

        dt_step = (dkb * 1000.0) / v_mid
        total_time_s += dt_step

        jam_boost = math.exp(3.2 * max(0.0, kb_mid - 4.72))
        k_off = k_off_zero * math.exp(
            min(22.0, f_mid * delta_off_nm / K_B_PN_NM_310K)
        ) * jam_boost
        # Cap step hazard cleanly for numerical stability
        step_hazard = min(15.0, k_off * dt_step)
        survival[i] = survival[i - 1] * math.exp(-step_hazard)

    # Population breakdown:
    # - Uninitiated capsids remain Empty
    # - Initiated capsids surviving to target_kb become Full
    # - Initiated capsids stalling/terminating mid-translocation become Partial
    init_eff = float(max(0.05, min(0.98, base_initiation_eff)))
    full_cond = float(survival[-1])
    full_frac = float(init_eff * full_cond)
    partial_frac = float(init_eff * (1.0 - full_cond))
    empty_frac = float(max(0.0, 1.0 - full_frac - partial_frac))

    # Build 12-bin packaged genome histogram across non-empty (partial + full) particles
    n_bins = 12
    edges = np.linspace(0.2, target_kb, n_bins + 1, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_probs = np.zeros(n_bins, dtype=np.float64)

    # Interpolate survival at bin edges to integrate exact stalled mass per bin
    surv_edges = np.interp(edges, grid_kb, survival)
    for b in range(n_bins):
        bin_probs[b] = max(0.0, float(surv_edges[b] - surv_edges[b + 1]))
    # Add full-length intact genome population into the top bin
    bin_probs[-1] += full_cond
    total_mass = float(np.sum(bin_probs))
    if total_mass > 0.0:
        bin_probs = bin_probs / total_mass
    else:
        bin_probs[-1] = 1.0

    mean_kb = float(np.sum(centers * bin_probs))

    return PackagingSimulationResult(
        serotype=spec,
        cassette=cassette,
        mg_mm=float(mg_mm),
        ionic_strength_mm=float(ionic_strength_mm),
        rep_stall_force_pn=float(rep_stall_force_pn),
        length_grid_kb=grid_kb,
        force_curve_pn=forces,
        pressure_curve_atm=pressures,
        velocity_curve_bp_s=velocities,
        terminal_state=last_state,
        full_capsid_fraction=full_frac,
        partial_capsid_fraction=partial_frac,
        empty_capsid_fraction=empty_frac,
        mean_packaged_kb=mean_kb,
        truncation_bins_kb=centers,
        truncation_probs=bin_probs,
        packaging_time_s=float(total_time_s),
    )


def scan_packaging_cliff(
    serotype: str = "AAV9",
    lengths_kb: Tuple[float, ...] = (2.5, 3.5, 4.2, 4.5, 4.7, 4.9, 5.1, 5.4),
    modality: str = "ssAAV",
    mg_mm: float = 2.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Sweep construct lengths across the AAV packaging cliff.

    Returns:
        Tuple of (lengths_kb_arr, full_fraction_arr, internal_pressure_atm_arr).
    """
    l_arr = np.array(lengths_kb, dtype=np.float64)
    full_arr = np.zeros_like(l_arr)
    press_arr = np.zeros_like(l_arr)
    for i, kb in enumerate(lengths_kb):
        res = simulate_packaging_kinetics(
            serotype=serotype,
            genome_length_kb=kb,
            modality=modality,
            mg_mm=mg_mm,
        )
        full_arr[i] = res.full_capsid_fraction
        press_arr[i] = res.terminal_state.internal_pressure_atm
    return l_arr, full_arr, press_arr
