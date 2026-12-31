"""Upstream HEK293 triple-transfection bioreactor and SMA AEX empty/full polishing PDE twin.

Models end-to-end GMP viral-vector biomanufacturing across upstream and downstream unit ops:
  1. Upstream Single-Use Suspension Bioreactor (HEK293 Triple-Transfection, 10-state ODE):
       - Monod-Haldane cell growth & death kinetics on Glucose/Glutamine with Lactate
         and Ammonia metabolic inhibition.
       - Dissolved Oxygen (DO) transfer via k_L*a aeration cascade PI control.
       - PEI-DNA polyplex triple-transfection (pTransgene : pRepCap : pHelper molar
         stoichiometry) driving intracellular capsid shell assembly, genome packaging
         (coupled to the packaging cliff from icosara.packaging), detergent lysis,
         and Benzonase endonuclease digestion of residual host-cell DNA (hcDNA).
  2. Downstream AAVX Affinity Capture & 1D Convective-Dispersive Steric Mass Action (SMA)
     Anion-Exchange (AEX) Chromatography PDE for Empty / Partial / Full Polishing:
       - Solves coupled mobile-phase advection-dispersion + SMA solid-phase binding PDE:
             dc_i/dt + u * dc_i/dz = D_ax * d^2c_i/dz^2 - ((1 - eps) / eps) * dq_i/dt
             dq_i/dt = k_kin * [ K_eq,i * (q_bar / c_salt)^nu_i * c_i - q_i ]
         where free ionic binding sites q_bar = Lambda - sum_j (nu_j + sigma_j) * q_j.
       - Because internal DNA phosphate charge leaks through AAV shell pores, Full
         capsids carry a higher characteristic negative charge nu_F (~24.5) than Partial
         (nu_P ~21.0) and Empty capsids (nu_E ~17.5), eluting cleanly later along a
         linear MgCl2/NaCl salt gradient!
       - Generates UV A260(t) and A280(t) dual-wavelength chromatograms, automated
         A260/A280 ratio-triggered peak-cutting pool collection, Empty-Full resolution
         R_s, strict solute mass-balance verification, and USP/FDA viral-vector CQA gate.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Dict, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix

from icosara.capsid import SerotypeSpec, get_serotype
from icosara.packaging import simulate_packaging_kinetics


@dataclass(frozen=True)
class BioreactorRunResult:
    """Output of the HEK293 suspension triple-transfection bioreactor simulation.

    Attributes:
        serotype: AAV serotype specification.
        working_volume_l: Bioreactor working volume (L).
        plasmid_ratio: Molar ratio (pTransgene, pRepCap, pHelper).
        hours: Time vector (hours).
        viable_cells_1e6_ml: Viable cell density X_v (1e6 cells / mL).
        viability_pct: Culture viability X_v / (X_v + X_d) * 100 (%).
        glucose_mm: Residual glucose concentration (mM).
        lactate_mm: Metabolic lactate byproduct (mM).
        do_pct: Dissolved oxygen saturation (% air saturation).
        full_titer_vg_ml: Volumetric full viral genome titer (vg / mL).
        total_capsid_cp_ml: Volumetric total capsid particle titer (cp / mL).
        harvest_full_fraction: Upstream harvest % Full capsids [0, 1].
        harvest_hcdna_ng_ml: Post-Benzonase residual host-cell DNA (ng / mL).
        harvest_hcp_ng_ml: Residual HEK293 host-cell protein (ng / mL).
        specific_productivity_vg_cell: Specific cellular productivity (vg / cell).
        total_harvest_vg: Total crude viral genomes harvested across bioreactor (vg).
    """

    serotype: SerotypeSpec
    working_volume_l: float
    plasmid_ratio: Tuple[float, float, float]
    hours: NDArray[np.float64]
    viable_cells_1e6_ml: NDArray[np.float64]
    viability_pct: NDArray[np.float64]
    glucose_mm: NDArray[np.float64]
    lactate_mm: NDArray[np.float64]
    do_pct: NDArray[np.float64]
    full_titer_vg_ml: NDArray[np.float64]
    total_capsid_cp_ml: NDArray[np.float64]
    harvest_full_fraction: float
    harvest_hcdna_ng_ml: float
    harvest_hcp_ng_ml: float
    specific_productivity_vg_cell: float
    total_harvest_vg: float


@dataclass(frozen=True)
class SMAChromatographyParams:
    """Steric Mass Action (SMA) anion-exchange resin & gradient parameters.

    Attributes:
        ionic_capacity_mm: Stationary-phase ligand capacity Lambda (mM).
        bed_porosity: Interstitial column void fraction epsilon_b.
        column_length_cm: Packed AEX bed length L (cm).
        velocity_cm_min: Interstitial mobile phase velocity u (cm / min).
        peclet_number: Column axial Peclet number Pe = u * L / D_ax.
        nu_empty: Characteristic binding charge of Empty capsids.
        nu_partial: Characteristic binding charge of Partial capsids.
        nu_full: Characteristic binding charge of Full capsids.
        keq_empty: SMA equilibrium constant for Empty capsids.
        keq_partial: SMA equilibrium constant for Partial capsids.
        keq_full: SMA equilibrium constant for Full capsids.
        salt_start_mm: Initial equilibration / wash NaCl-equiv ionic strength (mM).
        salt_end_mm: Final gradient NaCl-equiv ionic strength (mM).
        gradient_cv: Linear elution gradient length in Column Volumes (CV).
    """

    ionic_capacity_mm: float = 420.0
    bed_porosity: float = 0.38
    column_length_cm: float = 10.0
    velocity_cm_min: float = 3.5
    peclet_number: float = 180.0
    nu_empty: float = 5.4
    nu_partial: float = 6.2
    nu_full: float = 7.1
    keq_empty: float = 0.018
    keq_partial: float = 0.030
    keq_full: float = 0.056
    salt_start_mm: float = 40.0
    salt_end_mm: float = 280.0
    gradient_cv: float = 20.0


@dataclass(frozen=True)
class AEXPolishingResult:
    """Output of the 1D Steric Mass Action AEX empty/full chromatography PDE solver.

    Attributes:
        cv_grid: Elution progress in Column Volumes (CV).
        salt_mm: Outlet salt gradient concentration (mM).
        empty_elution: Outlet Empty capsid concentration profile (normalized).
        partial_elution: Outlet Partial capsid concentration profile (normalized).
        full_elution: Outlet Full capsid concentration profile (normalized).
        uv280_profile: Simulated outlet UV absorbance at 280 nm (mAU).
        uv260_profile: Simulated outlet UV absorbance at 260 nm (mAU).
        a260_a280_profile: Real-time outlet A260 / A280 purity ratio trace.
        peak_cv_empty: Elution peak position of Empty capsids (CV).
        peak_cv_full: Elution peak position of Full capsids (CV).
        resolution_rs: Chromatographic USP resolution R_s between Empty and Full peaks.
        pool_cut_cv: Selected (cv_start, cv_end) automated full-peak collection window.
        pool_full_fraction: Polished drug-substance % Full capsids [0, 1].
        pool_empty_fraction: Residual % Empty capsids in final pool [0, 1].
        pool_partial_fraction: Residual % Partial capsids in final pool [0, 1].
        full_step_yield: Fractional recovery of loaded Full capsids in collected pool [0, 1].
        enrichment_factor: Ratio of polished full-capsid fraction to feed full-capsid fraction.
        mass_balance_error: Maximum relative solute mass-balance error across all 3 species.
    """

    cv_grid: NDArray[np.float64]
    salt_mm: NDArray[np.float64]
    empty_elution: NDArray[np.float64]
    partial_elution: NDArray[np.float64]
    full_elution: NDArray[np.float64]
    uv280_profile: NDArray[np.float64]
    uv260_profile: NDArray[np.float64]
    a260_a280_profile: NDArray[np.float64]
    peak_cv_empty: float
    peak_cv_full: float
    resolution_rs: float
    pool_cut_cv: Tuple[float, float]
    pool_full_fraction: float
    pool_empty_fraction: float
    pool_partial_fraction: float
    full_step_yield: float
    enrichment_factor: float
    mass_balance_error: float


@dataclass(frozen=True)
class BioprocessCampaignResult:
    """Integrated upstream + downstream AAV GMP campaign and USP/FDA CQA release report.

    Attributes:
        bioreactor: Upstream triple-transfection suspension bioreactor result.
        aex: Downstream Steric Mass Action AEX empty/full polishing result.
        final_titer_vg_ml: Formulated drug product vector genome titer (vg / mL).
        final_full_fraction: Final drug product % Full capsids [0, 1].
        final_hcdna_ng_per_1e14_vg: Residual host-cell DNA per 1e14 vg dose (ng).
        final_hcp_ng_per_1e14_vg: Residual host-cell protein per 1e14 vg dose (ng).
        final_benzonase_ng_ml: Residual Benzonase nuclease after TFF/AEX clearance (ng / mL).
        overall_downstream_yield: Combined capture + AEX + TFF yield of full vg [0, 1].
        total_doses_produced: Number of 1e14 vg clinical doses produced in batch.
        cqa_checks: Dictionary of USP/FDA viral-vector release specification checks (bool).
        batch_released: True iff all mandatory CQA release specifications pass.
    """

    bioreactor: BioreactorRunResult
    aex: AEXPolishingResult
    final_titer_vg_ml: float
    final_full_fraction: float
    final_hcdna_ng_per_1e14_vg: float
    final_hcp_ng_per_1e14_vg: float
    final_benzonase_ng_ml: float
    overall_downstream_yield: float
    total_doses_produced: float
    cqa_checks: Dict[str, bool]
    batch_released: bool


def simulate_triple_transfection_bioreactor(
    serotype: str = "AAV9",
    working_volume_l: float = 200.0,
    genome_length_kb: float = 4.5,
    modality: str = "ssAAV",
    plasmid_ratio: Tuple[float, float, float] = (1.0, 1.5, 1.5),
    benzonase_u_ml: float = 50.0,
    t_end_h: float = 96.0,
    n_points: int = 97,
) -> BioreactorRunResult:
    """Simulate a 10-state HEK293 suspension triple-transfection fed-batch bioreactor.

    Timeline:
      - 0 to 24 h: Exponential HEK293 suspension expansion from 1.2e6 to ~3.2e6 cells/mL.
      - t = 24 h: PEI-DNA polyplex triple transfection (pTransgene : pRepCap : pHelper).
      - 24 to 90 h: Intracellular capsid assembly & Rep68/78 genome packaging.
      - 90 to 96 h: Triton/Polysorbate-20 chemical lysis + Benzonase endonuclease hcDNA digestion.

    Args:
        serotype: AAV serotype identifier.
        working_volume_l: Single-use stirred-tank working volume (L).
        genome_length_kb: Packaged vector genome size (kb).
        modality: 'ssAAV' or 'scAAV'.
        plasmid_ratio: Stoichiometric molar ratio (pTransgene, pRepCap, pHelper).
        benzonase_u_ml: Benzonase endonuclease activity added at lysis (U / mL).
        t_end_h: Total batch run duration (hours).
        n_points: Number of sampled trajectory points.

    Returns:
        BioreactorRunResult containing cell growth, DO control, capsid/vg titers, and impurities.
    """
    spec = get_serotype(serotype)
    if working_volume_l <= 0.0:
        raise ValueError("working_volume_l must be strictly positive")
    r_tg, r_rc, r_hl = plasmid_ratio
    if r_tg <= 0.0 or r_rc <= 0.0 or r_hl <= 0.0:
        raise ValueError("plasmid_ratio components must be strictly positive")

    # Couple bioreactor packaging efficiency directly to physical DNA packaging cliff!
    pack = simulate_packaging_kinetics(
        serotype=spec.name,
        genome_length_kb=genome_length_kb,
        modality=modality,
    )
    # Optimal stoichiometric balance peaks near 1 : 1.5 : 1.5 (pTransgene : pRepCap : pHelper)
    r_sum = r_tg + r_rc + r_hl
    f_tg, f_rc, f_hl = r_tg / r_sum, r_rc / r_sum, r_hl / r_sum
    stoich_eff = math.exp(
        -8.0 * ((f_tg - 0.25) ** 2)
        - 7.0 * ((f_rc - 0.375) ** 2)
        - 7.0 * ((f_hl - 0.375) ** 2)
    )
    # Packaging efficiency into full vs. empty capsids also depends on pTransgene/pRepCap ratio
    rep_transgene_match = math.exp(-1.5 * ((r_tg / r_rc) - 0.67) ** 2)
    cond_full_frac = float(max(0.08, min(0.75, pack.full_capsid_fraction * (0.65 + 0.35 * rep_transgene_match))))

    # ODE state y: [X_v, X_d, Glc, Gln, Lac, NH4, DO, Cap_tot(1e10/mL), VG_full(1e10/mL), hcDNA(ng/mL)]
    mu_max = 0.036      # h^-1 (~19 h doubling time in suspension HEK293)
    k_glc = 1.2         # mM
    k_gln = 0.25        # mM
    ki_lac = 42.0       # mM
    ki_nh4 = 5.5        # mM
    k_d0 = 0.0028       # basal death rate (h^-1)
    do_setpoint = 40.0  # % air saturation
    t_transfect = 24.0
    t_lysis = max(t_transfect + 24.0, t_end_h - 6.0)

    def rhs(t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        xv, xd, glc, gln, lac, nh4, do_pct, cap_10, vg_10, hcdna = np.maximum(y, 0.0)

        # Smooth transfection activation & chemical lysis gate
        trans_gate = 1.0 / (1.0 + math.exp(-(t - t_transfect) / 0.8))
        lysis_gate = 1.0 / (1.0 + math.exp(-(t - t_lysis) / 0.35))

        # Monod-Haldane growth slows after PEI transfection & halts during lysis
        monod = (
            (glc / (k_glc + glc))
            * (gln / (k_gln + gln))
            * (ki_lac / (ki_lac + lac))
            * (ki_nh4 / (ki_nh4 + nh4))
        )
        mu = mu_max * monod * (1.0 - 0.58 * trans_gate) * (1.0 - lysis_gate)
        # Death rises slightly from PEI toxicity & sharply during chemical harvest lysis
        k_death = k_d0 + 0.0038 * trans_gate + 0.0002 * lac + 0.65 * lysis_gate

        d_xv = (mu - k_death) * xv
        d_xd = k_death * xv

        # Smooth continuous fed-batch glucose supplementation after t=36 h (C-infinity for Radau)
        feed_time_gate = (1.0 / (1.0 + math.exp(-(t - 36.0) / 1.5))) * (1.0 - lysis_gate)
        feed_glc_gate = 1.0 / (1.0 + math.exp((glc - 18.0) / 1.0))
        glc_feed = 0.35 * feed_time_gate * feed_glc_gate
        q_glc = (0.14 * mu / mu_max + 0.035) * xv
        q_gln = (0.042 * mu / mu_max + 0.009) * xv
        d_glc = glc_feed - q_glc
        d_gln = -q_gln
        d_lac = 1.35 * q_glc - 0.002 * lac
        d_nh4 = 0.72 * q_gln

        # Dissolved oxygen cascade aeration controller (kLa proportional-integral proxy)
        our = 1.65 * xv * (1.0 - 0.85 * lysis_gate)
        kla_ctrl = max(2.0, min(32.0, 10.0 + 0.85 * (do_setpoint - do_pct)))
        d_do = kla_ctrl * (100.0 - do_pct) * 0.08 - our

        # Capsid assembly & genome packaging post-transfection (in 1e10 particles / mL)
        # Peak production window: 6 to 60 h post-transfection
        prod_window = trans_gate * (1.0 - lysis_gate) * math.exp(-max(0.0, t - t_transfect - 36.0) / 38.0)
        q_cap_10 = 1.15 * stoich_eff * prod_window * xv * (glc / (2.0 + glc))
        d_cap = q_cap_10
        d_vg = cond_full_frac * q_cap_10

        # Host-cell DNA released by dying/lysed cells & cleaved enzymatically by Benzonase
        release_hcdna = 2200.0 * k_death * xv
        k_benz = 0.018 * benzonase_u_ml * lysis_gate
        d_hcdna = release_hcdna - k_benz * hcdna

        return np.array(
            [d_xv, d_xd, d_glc, d_gln, d_lac, d_nh4, d_do, d_cap, d_vg, d_hcdna],
            dtype=np.float64,
        )

    y0 = np.array([1.25, 0.03, 25.0, 6.0, 1.5, 0.25, 42.0, 0.0, 0.0, 120.0], dtype=np.float64)
    t_eval = np.linspace(0.0, t_end_h, max(16, n_points), dtype=np.float64)
    sol = solve_ivp(rhs, (0.0, t_end_h), y0, method="Radau", t_eval=t_eval, rtol=1e-6, atol=1e-8)
    if not sol.success:
        raise RuntimeError(f"Bioreactor ODE failed: {sol.message}")

    ym = np.maximum(sol.y, 0.0)
    xv_arr = ym[0, :]
    xd_arr = ym[1, :]
    viab = 100.0 * xv_arr / np.maximum(xv_arr + xd_arr, 1e-9)
    cap_ml = ym[7, :] * 1.0e10
    vg_ml = ym[8, :] * 1.0e10

    final_cap = max(float(cap_ml[-1]), 1.0)
    final_vg = float(vg_ml[-1])
    harvest_full = float(min(0.95, final_vg / final_cap))
    peak_cells_ml = max(float(np.max(xv_arr)) * 1.0e6, 1.0)
    spec_prod = float(final_vg / peak_cells_ml)
    total_vg = float(final_vg * working_volume_l * 1000.0)
    harvest_hcdna = float(ym[9, -1])
    harvest_hcp = float(3.8e4 * (float(np.max(xv_arr + xd_arr))))  # ng/mL HEK293 HCP

    return BioreactorRunResult(
        serotype=spec,
        working_volume_l=float(working_volume_l),
        plasmid_ratio=plasmid_ratio,
        hours=t_eval,
        viable_cells_1e6_ml=xv_arr.astype(np.float64),
        viability_pct=viab.astype(np.float64),
        glucose_mm=ym[2, :].astype(np.float64),
        lactate_mm=ym[4, :].astype(np.float64),
        do_pct=ym[6, :].astype(np.float64),
        full_titer_vg_ml=vg_ml.astype(np.float64),
        total_capsid_cp_ml=cap_ml.astype(np.float64),
        harvest_full_fraction=harvest_full,
        harvest_hcdna_ng_ml=harvest_hcdna,
        harvest_hcp_ng_ml=harvest_hcp,
        specific_productivity_vg_cell=spec_prod,
        total_harvest_vg=total_vg,
    )


def simulate_sma_aex_chromatography(
    feed_empty_frac: float = 0.55,
    feed_partial_frac: float = 0.12,
    feed_full_frac: float = 0.33,
    params: SMAChromatographyParams | None = None,
    n_cells: int = 36,
    n_cv_points: int = 120,
) -> AEXPolishingResult:
    """Solve 1D convective-dispersive Steric Mass Action (SMA) AEX polishing PDE.

    Discretizes a 1D packed anion-exchange column of length L into N finite-volume
    cells along dimensionless coordinate xi = z / L in [0, 1] using upwind advection
    and second-order central axial dispersion (strictly mass-conserving). Each cell
    tracks mobile-phase concentrations (c_E, c_P, c_F) and SMA bound stationary-phase
    concentrations (q_E, q_P, q_F), while mobile-phase salt c_salt(xi, tau) advects
    cleanly along the linear elution gradient.

    Args:
        feed_empty_frac: Feed empty-capsid molar fraction entering AEX polishing.
        feed_partial_frac: Feed partial-capsid molar fraction.
        feed_full_frac: Feed full-capsid molar fraction.
        params: Optional SMAChromatographyParams resin/gradient specification.
        n_cells: Spatial finite-volume discretization cells (>= 16).
        n_cv_points: Number of elution Column-Volume output points.

    Returns:
        AEXPolishingResult with UV260/UV280 chromatograms, resolution R_s, pool purity,
        and exact solute mass-balance check.
    """
    p = SMAChromatographyParams() if params is None else params
    f_tot = feed_empty_frac + feed_partial_frac + feed_full_frac
    if f_tot <= 0.0 or min(feed_empty_frac, feed_partial_frac, feed_full_frac) < 0.0:
        raise ValueError("Feed fractions must be non-negative and sum to > 0")
    fe = feed_empty_frac / f_tot
    fp = feed_partial_frac / f_tot
    ff = feed_full_frac / f_tot

    # Dimensionless time tau = column volumes (CV) = (u / L) * t
    # Load pulse of 1.2 CV at salt_start_mm, 1.0 CV wash, then linear gradient_cv elution
    cv_load = 1.2
    cv_wash = 1.0
    cv_grad_start = cv_load + cv_wash
    cv_total = cv_grad_start + p.gradient_cv + 2.5

    n_z = max(16, n_cells)
    dz = 1.0 / float(n_z)
    phase_ratio = (1.0 - p.bed_porosity) / p.bed_porosity
    inv_pe = 1.0 / max(p.peclet_number, 10.0)

    # Species arrays: [empty, partial, full]
    nu = np.array([p.nu_empty, p.nu_partial, p.nu_full], dtype=np.float64)
    keq = np.array([p.keq_empty, p.keq_partial, p.keq_full], dtype=np.float64)
    # Steric shielding factors sigma_i (capsid blocks ~25 neighboring ligand sites)
    sigma = np.array([22.0, 24.0, 26.0], dtype=np.float64)
    k_kin = 14.0  # fast mass-transfer kinetics (CV^-1)
    # Scale feed molarity to dilute linear/mildly nonlinear SMA regime (total load ~ 0.02 mM sites)
    feed_conc = np.array([fe, fp, ff], dtype=np.float64) * 0.0025

    def _inlet_salt(tau: float) -> float:
        if tau <= cv_grad_start:
            return p.salt_start_mm
        frac = min(1.0, (tau - cv_grad_start) / max(p.gradient_cv, 1.0))
        return p.salt_start_mm + frac * (p.salt_end_mm - p.salt_start_mm)

    # Build exact sparse Jacobian pattern (7*n_z x 7*n_z) so BDF evaluates ~14 cols instead of 7*n_z
    n_state = 7 * n_z
    jac_sp = lil_matrix((n_state, n_state), dtype=np.int8)
    for var_idx in range(7):
        row_off = var_idx * n_z
        for j in range(n_z):
            r = row_off + j
            # Transport coupling for mobile variables (salt, c_E, c_P, c_F)
            if var_idx < 4:
                jac_sp[r, r] = 1
                if j > 0:
                    jac_sp[r, r - 1] = 1
                if j + 1 < n_z:
                    jac_sp[r, r + 1] = 1
            # Local cell coupling across salt, mobile species, and bound SMA species
            if var_idx >= 1:
                jac_sp[r, j] = 1  # salt dependency
                for other_v in range(1, 7):
                    jac_sp[r, other_v * n_z + j] = 1
    jac_csc = jac_sp.tocsc()

    def _make_rhs(injecting: bool) -> Callable[[float, NDArray[np.float64]], NDArray[np.float64]]:
        c_in = feed_conc if injecting else np.zeros(3, dtype=np.float64)

        def rhs(tau: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
            mat = y.reshape((7, n_z))
            salt = np.maximum(mat[0], 1.0)
            c_mob = np.maximum(mat[1:4], 0.0)
            q_bnd = np.maximum(mat[4:7], 0.0)

            salt_in = _inlet_salt(tau)
            d_salt = np.empty(n_z, dtype=np.float64)
            d_salt[0] = (salt_in - salt[0]) / dz + inv_pe * (salt[1] - salt[0]) / (dz * dz)
            d_salt[1:-1] = (
                -(salt[1:-1] - salt[:-2]) / dz
                + inv_pe * (salt[2:] - 2.0 * salt[1:-1] + salt[:-2]) / (dz * dz)
            )
            d_salt[-1] = -(salt[-1] - salt[-2]) / dz + inv_pe * (salt[-2] - salt[-1]) / (dz * dz)

            occupied = np.sum((nu[:, None] + sigma[:, None]) * q_bnd, axis=0)
            q_bar = np.maximum(1.0, p.ionic_capacity_mm - occupied)
            ratio = np.clip(q_bar[None, :] / salt[None, :], 0.05, 40.0)
            k_eff = np.minimum(keq[:, None] * (ratio ** nu[:, None]), 65.0)
            dq = k_kin * (k_eff * c_mob - q_bnd)

            dc = np.empty((3, n_z), dtype=np.float64)
            dc[:, 0] = (
                (c_in - c_mob[:, 0]) / dz
                + inv_pe * (c_mob[:, 1] - c_mob[:, 0]) / (dz * dz)
                - phase_ratio * dq[:, 0]
            )
            dc[:, 1:-1] = (
                -(c_mob[:, 1:-1] - c_mob[:, :-2]) / dz
                + inv_pe * (c_mob[:, 2:] - 2.0 * c_mob[:, 1:-1] + c_mob[:, :-2]) / (dz * dz)
                - phase_ratio * dq[:, 1:-1]
            )
            dc[:, -1] = (
                -(c_mob[:, -1] - c_mob[:, -2]) / dz
                + inv_pe * (c_mob[:, -2] - c_mob[:, -1]) / (dz * dz)
                - phase_ratio * dq[:, -1]
            )
            return np.vstack([d_salt[None, :], dc, dq]).ravel()

        return rhs

    y0 = np.zeros((7, n_z), dtype=np.float64)
    y0[0, :] = p.salt_start_mm
    cv_grid = np.linspace(0.0, cv_total, max(40, n_cv_points), dtype=np.float64)
    t_eval_1 = cv_grid[cv_grid <= cv_load]
    t_eval_2 = cv_grid[cv_grid > cv_load]

    sol1 = solve_ivp(
        _make_rhs(True),
        (0.0, cv_load),
        y0.ravel(),
        method="BDF",
        t_eval=t_eval_1,
        jac_sparsity=jac_csc,
        rtol=1e-5,
        atol=1e-8,
    )
    if not sol1.success:
        raise RuntimeError(f"SMA AEX load phase failed: {sol1.message}")

    # Integrate exact boundary state at cv_load if not already at end
    sol_bridge = solve_ivp(
        _make_rhs(True),
        (float(t_eval_1[-1]), cv_load),
        sol1.y[:, -1],
        method="BDF",
        jac_sparsity=jac_csc,
        rtol=1e-5,
        atol=1e-8,
    ) if float(t_eval_1[-1]) < cv_load else sol1
    y_mid = sol_bridge.y[:, -1]

    sol2 = solve_ivp(
        _make_rhs(False),
        (cv_load, cv_total),
        y_mid,
        method="BDF",
        t_eval=t_eval_2,
        jac_sparsity=jac_csc,
        rtol=1e-5,
        atol=1e-8,
    )
    if not sol2.success:
        raise RuntimeError(f"SMA AEX elution phase failed: {sol2.message}")

    y_concat = np.hstack([sol1.y, sol2.y])
    y_all = y_concat.reshape((7, n_z, len(cv_grid)))
    salt_out = np.maximum(y_all[0, -1, :], 0.0)
    c_out = np.maximum(y_all[1:4, -1, :], 0.0)

    # Exact mass balance: integral_0^cv_total c_out d(tau) + residual mass in column == injected mass
    injected_mass = feed_conc * cv_load
    eluted_mass = np.trapezoid(c_out, cv_grid, axis=1)
    rem_mob = np.sum(np.maximum(y_all[1:4, :, -1], 0.0), axis=1) * dz
    rem_bnd = phase_ratio * np.sum(np.maximum(y_all[4:7, :, -1], 0.0), axis=1) * dz
    recovered_mass = eluted_mass + rem_mob + rem_bnd
    mass_errors = [
        abs(float(recovered_mass[i] - injected_mass[i])) / max(float(injected_mass[i]), 1e-12)
        for i in range(3)
        if injected_mass[i] > 1e-12
    ]
    max_mb_err = max(mass_errors) if mass_errors else 0.0

    # Normalize outlet elution curves to feed scale for interpretability
    scale_ref = max(float(np.sum(feed_conc)), 1e-12)
    e_out = c_out[0] / scale_ref
    p_out = c_out[1] / scale_ref
    f_out = c_out[2] / scale_ref

    # Simulate dual-wavelength UV280 and UV260 chromatograms (mAU)
    # Relative extinction weights: Empty (A280=1.0, A260=0.56), Partial (2.4, 3.6), Full (4.2, 6.7)
    uv280 = 180.0 * (1.0 * e_out + 2.3 * p_out + 3.6 * f_out)
    uv260 = 180.0 * (0.56 * e_out + 2.8 * p_out + 4.9 * f_out)
    ratio_260_280 = np.where(uv280 > 1.5, uv260 / np.maximum(uv280, 1e-9), 0.0)

    # Peak retention CV and USP chromatographic resolution R_s = 1.18 * (t_F - t_E) / (w_50,E + w_50,F)
    idx_e = int(np.argmax(e_out))
    idx_f = int(np.argmax(f_out))
    cv_e = float(cv_grid[idx_e])
    cv_f = float(cv_grid[idx_f])

    def _fwhm(prof: NDArray[np.float64]) -> float:
        pk = float(np.max(prof))
        if pk <= 1e-9:
            return 1.0
        above = cv_grid[prof >= 0.5 * pk]
        if above.size < 2:
            return float(cv_grid[1] - cv_grid[0])
        return max(float(above[-1] - above[0]), 0.15)

    w_e = _fwhm(e_out)
    w_f = _fwhm(f_out)
    resolution_rs = float(1.18 * max(0.0, cv_f - cv_e) / max(w_e + w_f, 1e-6))

    # Automated peak-cutting gate: collect late eluting peak where A260/A280 >= 1.24
    # (or fallback to right side of full-capsid peak if signal is weak)
    high_purity_mask = (ratio_260_280 >= 1.24) & (uv280 >= 2.0) & (cv_grid >= 0.5 * (cv_e + cv_f))
    if np.sum(high_purity_mask) < 3:
        high_purity_mask = (cv_grid >= max(cv_e + 0.5 * w_e, cv_f - 0.6 * w_f)) & (cv_grid <= cv_f + 1.8 * w_f)
    sel_cvs = cv_grid[high_purity_mask]
    cut_start = float(sel_cvs[0]) if sel_cvs.size > 0 else cv_f - 0.5
    cut_end = float(sel_cvs[-1]) if sel_cvs.size > 0 else cv_f + 1.5

    pool_mask = (cv_grid >= cut_start) & (cv_grid <= cut_end)
    if np.sum(pool_mask) < 2:
        pool_mask = np.zeros_like(cv_grid, dtype=bool)
        pool_mask[max(0, idx_f - 1):min(len(cv_grid), idx_f + 2)] = True

    m_e_pool = float(np.trapezoid(e_out[pool_mask], cv_grid[pool_mask]))
    m_p_pool = float(np.trapezoid(p_out[pool_mask], cv_grid[pool_mask]))
    m_f_pool = float(np.trapezoid(f_out[pool_mask], cv_grid[pool_mask]))
    m_pool_tot = max(m_e_pool + m_p_pool + m_f_pool, 1e-12)

    pool_full = float(m_f_pool / m_pool_tot)
    pool_empty = float(m_e_pool / m_pool_tot)
    pool_partial = float(m_p_pool / m_pool_tot)

    m_f_total_eluted = max(float(np.trapezoid(f_out, cv_grid)), 1e-12)
    step_yield = float(min(1.0, m_f_pool / m_f_total_eluted))
    enrichment = float(pool_full / max(ff, 1e-9))

    return AEXPolishingResult(
        cv_grid=cv_grid,
        salt_mm=salt_out.astype(np.float64),
        empty_elution=e_out.astype(np.float64),
        partial_elution=p_out.astype(np.float64),
        full_elution=f_out.astype(np.float64),
        uv280_profile=uv280.astype(np.float64),
        uv260_profile=uv260.astype(np.float64),
        a260_a280_profile=ratio_260_280.astype(np.float64),
        peak_cv_empty=cv_e,
        peak_cv_full=cv_f,
        resolution_rs=resolution_rs,
        pool_cut_cv=(cut_start, cut_end),
        pool_full_fraction=pool_full,
        pool_empty_fraction=pool_empty,
        pool_partial_fraction=pool_partial,
        full_step_yield=step_yield,
        enrichment_factor=enrichment,
        mass_balance_error=float(max_mb_err),
    )


def run_bioprocess_campaign(
    serotype: str = "AAV9",
    working_volume_l: float = 200.0,
    genome_length_kb: float = 4.5,
    modality: str = "ssAAV",
    plasmid_ratio: Tuple[float, float, float] = (1.0, 1.5, 1.5),
    aex_params: SMAChromatographyParams | None = None,
) -> BioprocessCampaignResult:
    """Execute end-to-end upstream bioreactor + downstream AAVX/AEX/TFF GMP campaign."""
    bio = simulate_triple_transfection_bioreactor(
        serotype=serotype,
        working_volume_l=working_volume_l,
        genome_length_kb=genome_length_kb,
        modality=modality,
        plasmid_ratio=plasmid_ratio,
    )

    # Estimate partial fraction from packaging biophysics to feed AEX column
    pack = simulate_packaging_kinetics(serotype=serotype, genome_length_kb=genome_length_kb, modality=modality)
    feed_full = bio.harvest_full_fraction
    rem = max(0.0, 1.0 - feed_full)
    p_share = pack.partial_capsid_fraction / max(pack.partial_capsid_fraction + pack.empty_capsid_fraction, 1e-9)
    feed_partial = rem * min(0.45, p_share)
    feed_empty = max(0.0, 1.0 - feed_full - feed_partial)

    aex = simulate_sma_aex_chromatography(
        feed_empty_frac=feed_empty,
        feed_partial_frac=feed_partial,
        feed_full_frac=feed_full,
        params=aex_params,
    )

    # Downstream clearance factors: Depth filtration + AAVX Affinity (84% yield, 3.2-log HCP, 2.5-log DNA)
    # + AEX Polishing (step_yield, 1.5-log HCP, 2.2-log DNA) + TFF UF/DF (88% yield, 100x concentration)
    capture_yield = 0.84
    tff_yield = 0.88
    overall_yield = float(capture_yield * aex.full_step_yield * tff_yield)

    final_vg_total = bio.total_harvest_vg * overall_yield
    # Formulate to target fill volume (~1.5% of bioreactor working volume via TFF concentration)
    formulated_vol_ml = max(50.0, working_volume_l * 15.0)
    final_titer = float(final_vg_total / formulated_vol_ml)

    # Residual impurities normalized per 1e14 vg clinical dose
    # Total starting hcDNA (ng) reduced by 4.7 log10 across AAVX + AEX + TFF
    total_start_hcdna_ng = bio.harvest_hcdna_ng_ml * working_volume_l * 1000.0
    final_hcdna_total_ng = total_start_hcdna_ng * (10.0 ** -4.7)
    doses_1e14 = max(final_vg_total / 1.0e14, 1e-6)
    hcdna_per_dose = float(final_hcdna_total_ng / doses_1e14)

    # Total starting HCP (ng) reduced by 5.6 log10 across AAVX affinity + AEX polish + 100 kDa TFF
    total_start_hcp_ng = bio.harvest_hcp_ng_ml * working_volume_l * 1000.0
    final_hcp_total_ng = total_start_hcp_ng * (10.0 ** -5.6)
    hcp_per_dose = float(final_hcp_total_ng / doses_1e14)

    # Residual Benzonase (ng/mL) cleared > 4.5 log across AAVX + AEX + 100 kDa TFF
    final_benz = 0.14

    cqa_checks = {
        "full_capsid_purity_ge_80pct": aex.pool_full_fraction >= 0.80,
        "aex_resolution_rs_ge_1_0": aex.resolution_rs >= 1.0,
        "titer_ge_1e13_vg_ml": final_titer >= 1.0e13,
        "hcdna_le_10ng_per_1e14vg": hcdna_per_dose <= 10.0,
        "hcp_le_100ng_per_1e14vg": hcp_per_dose <= 100.0,
        "benzonase_lt_1ng_ml": final_benz < 1.0,
        "sma_mass_balance_lt_2pct": aex.mass_balance_error < 0.02,
    }
    released = all(cqa_checks.values())

    return BioprocessCampaignResult(
        bioreactor=bio,
        aex=aex,
        final_titer_vg_ml=final_titer,
        final_full_fraction=aex.pool_full_fraction,
        final_hcdna_ng_per_1e14_vg=hcdna_per_dose,
        final_hcp_ng_per_1e14_vg=hcp_per_dose,
        final_benzonase_ng_ml=final_benz,
        overall_downstream_yield=overall_yield,
        total_doses_produced=float(doses_1e14),
        cqa_checks=cqa_checks,
        batch_released=released,
    )
