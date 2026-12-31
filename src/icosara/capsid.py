"""T=1 icosahedral AAV capsid biophysics, assembly thermodynamics, and NSGA-II engineering.

This module implements biophysical models for Adeno-Associated Virus (AAV) T=1
60-subunit capsids (canonical VP1:VP2:VP3 = 1:1:10 stoichiometry):
  1. Clinical serotype catalog (AAV1, AAV2, AAV5, AAV6, AAV8, AAV9, AAVrh10, PHP.eB)
     with hydrodynamic geometry, surface pI, nanoDSF melting temperature T_m,
     glycan/protein receptor affinities, and pre-existing human NAb seroprevalence.
  2. Exact 60-subunit T=1 icosahedral geometry generator (12 five-fold pores,
     20 three-fold receptor-binding protrusions, 30 two-fold depressions) verifying
     spherical shell radius and icosahedral rotational symmetry norms.
  3. Debye-Huckel electrostatic surface patch potential and VR-IV / VR-VIII loop
     peptide insertion scoring (charge, Kyte-Doolittle hydropathy, steric clash,
     target-receptor motif binding free energy, and neutralizing epitope masking).
  4. Zlotnick equilibrium capsid assembly thermodynamics (law of mass action for
     60-mer assembly, pseudo-critical subunit concentration K_d_pseudo, and kinetic
     trapping index) coupled with a two-state Gibbs-Helmholtz nanoDSF melting model.
  5. Three-objective NSGA-II Pareto capsid optimizer simultaneously maximizing
     tissue tropism, NAb immune evasion, and assembly/thermal stability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

# Physical constants
R_GAS_KCAL: float = 1.98720425864083e-3  # kcal / (mol * K)
K_BOLTZMANN_KCAL: float = 1.98720425864083e-3  # kcal / (mol * K)
BJERRUM_WATER_NM: float = 0.713  # Bjerrum length in water at 298.15 K (nm)
T_REF_K: float = 298.15
STD_AMINO_ACIDS: str = "ACDEFGHIKLMNPQRSTVWY"

# Kyte-Doolittle hydropathy scale
KYTE_DOOLITTLE: Dict[str, float] = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

# Residue net charge at physiological pH 7.4
AA_CHARGE_PH74: Dict[str, float] = {
    "A": 0.0, "C": -0.05, "D": -1.0, "E": -1.0, "F": 0.0,
    "G": 0.0, "H": 0.10, "I": 0.0, "K": 1.0, "L": 0.0,
    "M": 0.0, "N": 0.0, "P": 0.0, "Q": 0.0, "R": 1.0,
    "S": 0.0, "T": 0.0, "V": 0.0, "W": 0.0, "Y": 0.0,
}

# Residue side-chain molecular volume (Angstrom^3) for steric loop clash scoring
AA_VOLUME_A3: Dict[str, float] = {
    "A": 88.6, "C": 108.5, "D": 111.1, "E": 138.4, "F": 189.9,
    "G": 60.1, "H": 153.2, "I": 166.7, "K": 168.6, "L": 166.7,
    "M": 162.9, "N": 114.1, "P": 112.7, "Q": 143.8, "R": 173.4,
    "S": 89.0, "T": 116.1, "V": 140.0, "W": 227.8, "Y": 193.6,
}

# Target tissue receptor binding preference profiles for VR-VIII 7-mer insertions
TARGET_RECEPTOR_PROFILES: Dict[str, Dict[str, object]] = {
    "cns_bbb": {
        "receptor": "LY6A / TfR1-like BBB transcytosis",
        "preferred_motifs": ("TLAVPFK", "AQTLAVP", "PLNGAVH", "RGDLGLS"),
        "ideal_charge": 0.8,
        "ideal_hydropathy": 0.35,
        "ideal_aromatic_frac": 0.18,
    },
    "liver": {
        "receptor": "LamR / AAVR / Asialoglycoprotein",
        "preferred_motifs": ("QQNTAPQ", "LQRGNRQ", "NGRQAAK", "TGLGPKN"),
        "ideal_charge": 1.2,
        "ideal_hydropathy": -0.8,
        "ideal_aromatic_frac": 0.08,
    },
    "cardiac_muscle": {
        "receptor": "Integrin alphaVbeta6 / MyoAAV RGD",
        "preferred_motifs": ("RGDLGLS", "RGDAVGV", "GPGRGDL", "ENRRGDF"),
        "ideal_charge": 0.4,
        "ideal_hydropathy": -0.2,
        "ideal_aromatic_frac": 0.10,
    },
    "retina": {
        "receptor": "HSPG-low / Inner Limiting Membrane",
        "preferred_motifs": ("LALGETT", "KDRAPST", "NETITRP", "QADTTKN"),
        "ideal_charge": -0.2,
        "ideal_hydropathy": -0.4,
        "ideal_aromatic_frac": 0.08,
    },
}


@dataclass(frozen=True)
class SerotypeSpec:
    """Biophysical specification of an AAV serotype capsid.

    Attributes:
        name: Canonical serotype identifier (e.g., 'AAV2', 'AAV9', 'PHP.eB').
        inner_radius_nm: Internal capsid cavity radius R_in (nm).
        outer_radius_nm: Hydrodynamic outer capsid radius R_out (nm).
        vp1_kda: Molecular weight of VP1 subunit (kDa).
        vp2_kda: Molecular weight of VP2 subunit (kDa).
        vp3_kda: Molecular weight of VP3 subunit (kDa).
        stoichiometry: Canonical (VP1, VP2, VP3) subunit counts summing to 60.
        pi_empty: Isoelectric point of empty capsid shell.
        pi_full: Effective apparent isoelectric point of genome-loaded capsid.
        tm_celsius: nanoDSF thermal melting midpoint temperature T_m (deg C).
        dg_contact_kcal: Subunit-subunit contact free energy per interface (kcal/mol).
        primary_glycan: Primary cell-surface attachment receptor/glycan.
        aavr_kd_nm: Dissociation constant for universal entry receptor AAVR (nM).
        seroprevalence: Baseline human population neutralizing antibody prevalence [0, 1].
        vr4_loop: Native variable region IV (VR-IV) exposed loop peptide.
        vr8_loop: Native variable region VIII (VR-VIII) 3-fold spike loop peptide.
        tissue_baseline: Baseline tissue tropism scores in [0, 1].
        nab_epitope_weights: Relative neutralizing antibody accessibility at
            (3-fold protrusion, 2/5-fold wall, 5-fold channel).
    """

    name: str
    inner_radius_nm: float
    outer_radius_nm: float
    vp1_kda: float
    vp2_kda: float
    vp3_kda: float
    stoichiometry: Tuple[int, int, int]
    pi_empty: float
    pi_full: float
    tm_celsius: float
    dg_contact_kcal: float
    primary_glycan: str
    aavr_kd_nm: float
    seroprevalence: float
    vr4_loop: str
    vr8_loop: str
    tissue_baseline: Dict[str, float]
    nab_epitope_weights: Tuple[float, float, float]

    @property
    def capsid_mass_kda(self) -> float:
        """Total assembled 60-mer empty capsid protein mass (kDa)."""
        n1, n2, n3 = self.stoichiometry
        return float(n1 * self.vp1_kda + n2 * self.vp2_kda + n3 * self.vp3_kda)

    @property
    def cavity_volume_nm3(self) -> float:
        """Spherical internal cavity volume V_in = (4/3) * pi * R_in^3 (nm^3)."""
        return float((4.0 / 3.0) * math.pi * (self.inner_radius_nm ** 3))


SEROTYPE_LIBRARY: Dict[str, SerotypeSpec] = {
    "AAV1": SerotypeSpec(
        name="AAV1",
        inner_radius_nm=10.50,
        outer_radius_nm=12.80,
        vp1_kda=81.4,
        vp2_kda=66.2,
        vp3_kda=59.5,
        stoichiometry=(5, 5, 50),
        pi_empty=6.32,
        pi_full=5.92,
        tm_celsius=83.2,
        dg_contact_kcal=-3.78,
        primary_glycan="N-linked Sialic Acid (alpha2,3/2,6)",
        aavr_kd_nm=14.0,
        seroprevalence=0.67,
        vr4_loop="SASTGAS",
        vr8_loop="SSSTDPAT",
        tissue_baseline={"cns_bbb": 0.42, "liver": 0.55, "cardiac_muscle": 0.78, "retina": 0.58},
        nab_epitope_weights=(0.55, 0.30, 0.15),
    ),
    "AAV2": SerotypeSpec(
        name="AAV2",
        inner_radius_nm=10.45,
        outer_radius_nm=12.75,
        vp1_kda=81.9,
        vp2_kda=66.5,
        vp3_kda=59.9,
        stoichiometry=(5, 5, 50),
        pi_empty=6.38,
        pi_full=5.96,
        tm_celsius=68.5,
        dg_contact_kcal=-3.55,
        primary_glycan="Heparan Sulfate Proteoglycan (HSPG)",
        aavr_kd_nm=8.5,
        seroprevalence=0.72,
        vr4_loop="SQSGASN",
        vr8_loop="LQRGNRQA",
        tissue_baseline={"cns_bbb": 0.25, "liver": 0.62, "cardiac_muscle": 0.45, "retina": 0.74},
        nab_epitope_weights=(0.62, 0.25, 0.13),
    ),
    "AAV5": SerotypeSpec(
        name="AAV5",
        inner_radius_nm=10.35,
        outer_radius_nm=12.65,
        vp1_kda=80.3,
        vp2_kda=65.4,
        vp3_kda=58.8,
        stoichiometry=(5, 5, 50),
        pi_empty=6.45,
        pi_full=6.04,
        tm_celsius=89.6,
        dg_contact_kcal=-3.95,
        primary_glycan="N-linked Sialic Acid (PDGFR)",
        aavr_kd_nm=42.0,
        seroprevalence=0.36,
        vr4_loop="NNTGGVQ",
        vr8_loop="TNNQSSTT",
        tissue_baseline={"cns_bbb": 0.35, "liver": 0.64, "cardiac_muscle": 0.32, "retina": 0.68},
        nab_epitope_weights=(0.48, 0.34, 0.18),
    ),
    "AAV6": SerotypeSpec(
        name="AAV6",
        inner_radius_nm=10.50,
        outer_radius_nm=12.80,
        vp1_kda=81.3,
        vp2_kda=66.1,
        vp3_kda=59.5,
        stoichiometry=(5, 5, 50),
        pi_empty=6.35,
        pi_full=5.94,
        tm_celsius=78.4,
        dg_contact_kcal=-3.72,
        primary_glycan="Sialic Acid + HSPG (K531)",
        aavr_kd_nm=12.0,
        seroprevalence=0.58,
        vr4_loop="SASTGAS",
        vr8_loop="SSSTDPAT",
        tissue_baseline={"cns_bbb": 0.38, "liver": 0.60, "cardiac_muscle": 0.76, "retina": 0.62},
        nab_epitope_weights=(0.56, 0.29, 0.15),
    ),
    "AAV8": SerotypeSpec(
        name="AAV8",
        inner_radius_nm=10.55,
        outer_radius_nm=12.85,
        vp1_kda=81.6,
        vp2_kda=66.3,
        vp3_kda=59.8,
        stoichiometry=(5, 5, 50),
        pi_empty=6.28,
        pi_full=5.87,
        tm_celsius=73.4,
        dg_contact_kcal=-3.68,
        primary_glycan="37/67 kDa Laminin Receptor (LamR)",
        aavr_kd_nm=18.0,
        seroprevalence=0.38,
        vr4_loop="GTANTQT",
        vr8_loop="QQNTAPQI",
        tissue_baseline={"cns_bbb": 0.45, "liver": 0.90, "cardiac_muscle": 0.68, "retina": 0.70},
        nab_epitope_weights=(0.52, 0.33, 0.15),
    ),
    "AAV9": SerotypeSpec(
        name="AAV9",
        inner_radius_nm=10.55,
        outer_radius_nm=12.85,
        vp1_kda=81.3,
        vp2_kda=66.1,
        vp3_kda=59.6,
        stoichiometry=(5, 5, 50),
        pi_empty=6.30,
        pi_full=5.88,
        tm_celsius=76.9,
        dg_contact_kcal=-3.74,
        primary_glycan="Terminal N-linked Galactose (LamR)",
        aavr_kd_nm=16.5,
        seroprevalence=0.47,
        vr4_loop="GQNQQTL",
        vr8_loop="AQQAQTGW",
        tissue_baseline={"cns_bbb": 0.78, "liver": 0.76, "cardiac_muscle": 0.82, "retina": 0.66},
        nab_epitope_weights=(0.54, 0.31, 0.15),
    ),
    "AAVrh10": SerotypeSpec(
        name="AAVrh10",
        inner_radius_nm=10.55,
        outer_radius_nm=12.85,
        vp1_kda=81.5,
        vp2_kda=66.2,
        vp3_kda=59.7,
        stoichiometry=(5, 5, 50),
        pi_empty=6.27,
        pi_full=5.86,
        tm_celsius=75.1,
        dg_contact_kcal=-3.70,
        primary_glycan="Sulfated N-acetyl-lactosamine",
        aavr_kd_nm=19.5,
        seroprevalence=0.32,
        vr4_loop="GTAGTQT",
        vr8_loop="QQNAAPIV",
        tissue_baseline={"cns_bbb": 0.74, "liver": 0.80, "cardiac_muscle": 0.84, "retina": 0.64},
        nab_epitope_weights=(0.50, 0.34, 0.16),
    ),
    "PHP.eB": SerotypeSpec(
        name="PHP.eB",
        inner_radius_nm=10.55,
        outer_radius_nm=12.92,
        vp1_kda=82.1,
        vp2_kda=66.9,
        vp3_kda=60.4,
        stoichiometry=(5, 5, 50),
        pi_empty=6.33,
        pi_full=5.90,
        tm_celsius=74.8,
        dg_contact_kcal=-3.66,
        primary_glycan="LY6A GPI-Anchored BBB Receptor + Gal",
        aavr_kd_nm=15.0,
        seroprevalence=0.41,
        vr4_loop="GQNQQTL",
        vr8_loop="TLAVPFK",
        tissue_baseline={"cns_bbb": 0.94, "liver": 0.58, "cardiac_muscle": 0.70, "retina": 0.62},
        nab_epitope_weights=(0.49, 0.35, 0.16),
    ),
}


@dataclass(frozen=True)
class IcosahedralGeometry:
    """Exact T=1 60-subunit icosahedral capsid structural coordinates.

    Attributes:
        subunit_centers_nm: Shape (60, 3) Cartesian coordinates on outer shell.
        five_fold_vertices_nm: Shape (12, 3) five-fold pore axes on outer shell.
        three_fold_spikes_nm: Shape (20, 3) three-fold receptor protrusions.
        two_fold_axes_nm: Shape (30, 3) two-fold depression centers.
        mean_radius_nm: Mean radial distance of all 60 subunits from origin.
        radius_std_nm: Numerical standard deviation of shell radii (should be ~0).
        min_inter_subunit_nm: Minimum Euclidean distance between distinct subunits.
    """

    subunit_centers_nm: NDArray[np.float64]
    five_fold_vertices_nm: NDArray[np.float64]
    three_fold_spikes_nm: NDArray[np.float64]
    two_fold_axes_nm: NDArray[np.float64]
    mean_radius_nm: float
    radius_std_nm: float
    min_inter_subunit_nm: float


@dataclass(frozen=True)
class AssemblyThermodynamics:
    """Zlotnick 60-mer capsid assembly and nanoDSF unfolding metrics.

    Attributes:
        kd_pseudo_um: Pseudo-critical VP subunit concentration K_d_pseudo (uM).
        assembly_yield: Equilibrium fraction of subunits assembled into 60-mers [0, 1].
        monomer_free_um: Equilibrium free subunit concentration (uM).
        capsid_conc_nm: Assembled 60-mer capsid concentration (nM).
        kinetic_trap_index: Dimensionless over-nucleation kinetic trapping risk [0, 1].
        tm_celsius: Effective thermal melting midpoint T_m (deg C).
        dg_unfold_37c_kcal: Free energy of unfolding at 37 deg C (kcal/mol).
        dsf_temperatures_c: Temperature grid for nanoDSF melting curve (deg C).
        dsf_unfolded_fraction: Two-state unfolded fraction curve f_U(T).
    """

    kd_pseudo_um: float
    assembly_yield: float
    monomer_free_um: float
    capsid_conc_nm: float
    kinetic_trap_index: float
    tm_celsius: float
    dg_unfold_37c_kcal: float
    dsf_temperatures_c: NDArray[np.float64]
    dsf_unfolded_fraction: NDArray[np.float64]


@dataclass(frozen=True)
class CapsidVariantScore:
    """Multi-objective biophysical evaluation of an engineered AAV capsid variant.

    Attributes:
        variant_id: Unique identifier for the capsid variant.
        parent_serotype: Backbone serotype name.
        vr8_insertion: Engineered 7-mer VR-VIII receptor-binding insertion peptide.
        vr4_mutation: Engineered VR-IV neutralizing-epitope shielding motif.
        target_tissue: Tissue tropism objective key.
        tropism_score: Target-tissue transduction efficiency score in [0, 1].
        immune_evasion_score: Neutralizing antibody evasion score in [0, 1].
        stability_score: Combined assembly + thermal stability score in [0, 1].
        tm_celsius: Predicted nanoDSF T_m (deg C).
        dg_bind_kcal: Predicted VR-VIII receptor binding free energy (kcal/mol).
        surface_potential_mv: Debye-Huckel electrostatic patch potential at 3-fold spike (mV).
        assembly_yield: Predicted Zlotnick 60-mer assembly fraction [0, 1].
        pareto_rank: NSGA-II non-domination rank (0 = Pareto optimal front).
        crowding_distance: NSGA-II crowding distance on its Pareto front.
    """

    variant_id: str
    parent_serotype: str
    vr8_insertion: str
    vr4_mutation: str
    target_tissue: str
    tropism_score: float
    immune_evasion_score: float
    stability_score: float
    tm_celsius: float
    dg_bind_kcal: float
    surface_potential_mv: float
    assembly_yield: float
    pareto_rank: int = 0
    crowding_distance: float = 0.0


@dataclass(frozen=True)
class CapsidDesignResult:
    """Output bundle from the NSGA-II multi-objective capsid design campaign.

    Attributes:
        parent_serotype: Backbone serotype specification.
        target_tissue: Target organ for tropism optimization.
        generations: Number of evolutionary generations completed.
        population_size: Number of variants per generation.
        pareto_front: Non-dominated Pareto-optimal capsid variants sorted by tropism.
        all_candidates: Final generation candidate pool.
        geometry: Exact T=1 60-subunit icosahedral geometry for the parent capsid.
        baseline_assembly: Zlotnick equilibrium assembly & nanoDSF profile of wild-type.
        best_balanced: Single variant maximizing geometric mean of the 3 objectives.
        hypervolume_proxy: Monte Carlo / rectangular 3D Pareto hypervolume indicator.
    """

    parent_serotype: SerotypeSpec
    target_tissue: str
    generations: int
    population_size: int
    pareto_front: List[CapsidVariantScore]
    all_candidates: List[CapsidVariantScore]
    geometry: IcosahedralGeometry
    baseline_assembly: AssemblyThermodynamics
    best_balanced: CapsidVariantScore
    hypervolume_proxy: float = field(default=0.0)


def get_serotype(name: str) -> SerotypeSpec:
    """Retrieve a clinical AAV serotype specification by name (case-insensitive)."""
    for key, spec in SEROTYPE_LIBRARY.items():
        if key.lower() == name.strip().lower():
            return spec
    valid = ", ".join(sorted(SEROTYPE_LIBRARY.keys()))
    raise ValueError(f"Unknown AAV serotype '{name}'. Valid serotypes: {valid}")


def build_icosahedral_capsid(outer_radius_nm: float = 12.85) -> IcosahedralGeometry:
    """Construct exact T=1 60-subunit icosahedral AAV capsid coordinates.

    Builds the 12 vertices (5-fold axes), 20 triangular face centroids (3-fold
    protrusions), 30 edge midpoints (2-fold depressions), and 60 chiral asymmetric
    subunit centroids (3 per icosahedral face offset asymmetrically from each
    3-fold centroid toward the three bounding vertices, yielding exact T=1 symmetry).

    Args:
        outer_radius_nm: Outer spherical shell radius in nanometers (> 0).

    Returns:
        IcosahedralGeometry with verified spherical shell norms and spacing.
    """
    if outer_radius_nm <= 0.0:
        raise ValueError("outer_radius_nm must be strictly positive")

    phi = (1.0 + math.sqrt(5.0)) / 2.0
    raw_verts = np.array(
        [
            (-1.0, phi, 0.0), (1.0, phi, 0.0), (-1.0, -phi, 0.0), (1.0, -phi, 0.0),
            (0.0, -1.0, phi), (0.0, 1.0, phi), (0.0, -1.0, -phi), (0.0, 1.0, -phi),
            (phi, 0.0, -1.0), (phi, 0.0, 1.0), (-phi, 0.0, -1.0), (-phi, 0.0, 1.0),
        ],
        dtype=np.float64,
    )
    norms = np.linalg.norm(raw_verts, axis=1, keepdims=True)
    unit_verts = raw_verts / norms
    five_fold = unit_verts * outer_radius_nm

    # Identify all 30 edges (shortest pairwise distance between distinct vertices)
    dist_mat = np.linalg.norm(unit_verts[:, None, :] - unit_verts[None, :, :], axis=2)
    np.fill_diagonal(dist_mat, 99.0)
    edge_len = float(np.min(dist_mat))

    edges: List[Tuple[int, int]] = []
    for i in range(12):
        for j in range(i + 1, 12):
            if abs(float(dist_mat[i, j]) - edge_len) < 1e-4:
                edges.append((i, j))

    two_fold_list: List[NDArray[np.float64]] = []
    for i, j in edges:
        mid = unit_verts[i] + unit_verts[j]
        two_fold_list.append((mid / float(np.linalg.norm(mid))) * outer_radius_nm)
    two_fold = np.vstack(two_fold_list)

    # Identify all 20 triangular faces (3 mutually adjacent vertices)
    adj: List[set[int]] = [set() for _ in range(12)]
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)

    faces: List[Tuple[int, int, int]] = []
    for i in range(12):
        for j in sorted(adj[i]):
            if j <= i:
                continue
            for k in sorted(adj[i].intersection(adj[j])):
                if k > j:
                    faces.append((i, j, k))

    three_fold_list: List[NDArray[np.float64]] = []
    subunits_list: List[NDArray[np.float64]] = []
    for i, j, k in faces:
        vi, vj, vk = unit_verts[i], unit_verts[j], unit_verts[k]
        # Ensure outward right-handed orientation
        if float(np.dot(np.cross(vj - vi, vk - vi), vi + vj + vk)) < 0.0:
            vj, vk = vk, vj
        centroid = vi + vj + vk
        centroid = centroid / float(np.linalg.norm(centroid))
        three_fold_list.append(centroid * outer_radius_nm)

        # Place 3 chiral T=1 subunits on each face via barycentric weights (0.58, 0.27, 0.15)
        for a, b, c in ((vi, vj, vk), (vj, vk, vi), (vk, vi, vj)):
            pos = 0.58 * a + 0.27 * b + 0.15 * c
            pos = (pos / float(np.linalg.norm(pos))) * outer_radius_nm
            subunits_list.append(pos)

    three_fold = np.vstack(three_fold_list)
    subunits = np.vstack(subunits_list)

    radii = np.linalg.norm(subunits, axis=1)
    sub_dists = np.linalg.norm(subunits[:, None, :] - subunits[None, :, :], axis=2)
    np.fill_diagonal(sub_dists, 1e9)

    return IcosahedralGeometry(
        subunit_centers_nm=subunits,
        five_fold_vertices_nm=five_fold,
        three_fold_spikes_nm=three_fold,
        two_fold_axes_nm=two_fold,
        mean_radius_nm=float(np.mean(radii)),
        radius_std_nm=float(np.std(radii)),
        min_inter_subunit_nm=float(np.min(sub_dists)),
    )


def compute_debye_huckel_patch_potential(
    peptide: str,
    ionic_strength_m: float = 0.15,
    temperature_k: float = 310.15,
    patch_radius_nm: float = 1.25,
) -> float:
    """Compute Debye-Huckel electrostatic surface potential at a 3-fold loop patch.

    Uses linearized Poisson-Boltzmann theory on a spherical solvent-accessible patch:
        psi = (q_net * e) / (4 * pi * eps_0 * eps_r * a * (1 + kappa * a))
    expressed directly in millivolts (mV) via the thermal voltage k_B*T/e and Bjerrum length.

    Args:
        peptide: Exposed VR-VIII loop amino acid sequence.
        ionic_strength_m: Bulk monovalent ionic strength I (mol/L).
        temperature_k: Absolute temperature (K).
        patch_radius_nm: Effective hydrodynamic radius of the loop patch (nm).

    Returns:
        Surface electrostatic potential psi (mV).
    """
    if ionic_strength_m <= 0.0:
        raise ValueError("ionic_strength_m must be strictly positive")
    if patch_radius_nm <= 0.0:
        raise ValueError("patch_radius_nm must be strictly positive")

    net_charge = sum(AA_CHARGE_PH74.get(aa, 0.0) for aa in peptide.upper())
    # Debye inverse screening length kappa (nm^-1) in water at ~298-310 K: kappa ~ 3.29 * sqrt(I)
    kappa_nm_inv = 3.29 * math.sqrt(ionic_strength_m) * math.sqrt(298.15 / temperature_k)
    thermal_voltage_mv = 25.6926 * (temperature_k / 298.15)
    bjerrum = BJERRUM_WATER_NM * (298.15 / temperature_k)

    # 3-fold symmetry brings 3 symmetry-related VR-VIII loops into proximity
    effective_patch_charge = 1.65 * net_charge
    psi_mv = thermal_voltage_mv * effective_patch_charge * (
        bjerrum / (patch_radius_nm * (1.0 + kappa_nm_inv * patch_radius_nm))
    )
    return float(psi_mv)


def compute_zlotnick_assembly(
    spec: SerotypeSpec,
    total_vp_um: float = 12.0,
    dg_contact_shift_kcal: float = 0.0,
    tm_shift_c: float = 0.0,
    temperature_k: float = 310.15,
) -> AssemblyThermodynamics:
    """Solve Zlotnick 60-mer equilibrium capsid assembly and nanoDSF unfolding curve.

    In Zlotnick's law of mass action for T=1 icosahedral assembly (N=60 subunits,
    c_contacts = 2.0 interfaces per subunit on average, symmetry factor S_60):
        [Capsid] = K_capsid * [VP]^60,
        total_vp = [VP] + 60 * [Capsid]
    with K_capsid = (1 / 60) * exp(-N * c_contacts * DeltaG_contact / (2 * R * T)).
    The pseudo-critical concentration where [VP] = 60 * [Capsid] is:
        K_d_pseudo = (60 * K_capsid)^(-1 / 59).

    Args:
        spec: Parent AAV serotype specification.
        total_vp_um: Total intracellular/in-vitro VP subunit concentration (uM).
        dg_contact_shift_kcal: Perturbation to per-contact free energy (kcal/mol;
            negative stabilizes assembly, positive destabilizes).
        tm_shift_c: Perturbation to nanoDSF thermal melting temperature T_m (deg C).
        temperature_k: Assembly temperature (K).

    Returns:
        AssemblyThermodynamics dataclass with exact mass-conserving equilibrium state.
    """
    if total_vp_um <= 0.0:
        raise ValueError("total_vp_um must be strictly positive")

    n_sub = 60
    dg_contact = spec.dg_contact_kcal + dg_contact_shift_kcal
    # Total inter-subunit contacts across 2-, 3-, and 5-fold icosahedral interfaces (~145 effective contacts)
    n_contacts = 145.0
    rt = R_GAS_KCAL * temperature_k

    # Log of association constant in molar units (M^-59)
    # Include entropic translational/rotational penalty (~ +62 kcal/mol across 59 lost DOF)
    # yielding physically realistic Zlotnick pseudo-critical K_d_pseudo ~ 1.5-5.0 uM
    dg_total_kcal = n_contacts * dg_contact + 62.0
    log_k_molar = -dg_total_kcal / rt - math.log(float(n_sub))
    # Pseudo-critical concentration in uM: (60 * K)^(-1/59) * 1e6
    log_kd_molar = -(math.log(float(n_sub)) + log_k_molar) / float(n_sub - 1)
    kd_pseudo_um = float(math.exp(max(min(log_kd_molar, 40.0), -40.0)) * 1e6)

    # Solve u + (u / kd)^59 * u = total_vp_um  <=>  x + (total / kd)^59 * x^60 = 1
    # Use monotone log-space bisection on monomer fraction x = [VP] / total_vp_um in (0, 1]
    ratio = total_vp_um / max(kd_pseudo_um, 1e-12)
    log_coeff = (n_sub - 1) * math.log(max(ratio, 1e-30))

    lo, hi = 1e-15, 1.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        log_term = log_coeff + n_sub * math.log(mid)
        if log_term > 50.0:
            val = 1e20
        else:
            val = mid + math.exp(log_term)
        if val > 1.0:
            hi = mid
        else:
            lo = mid

    monomer_frac = 0.5 * (lo + hi)
    assembly_yield = float(max(0.0, min(1.0, 1.0 - monomer_frac)))
    monomer_free_um = float(total_vp_um * monomer_frac)
    capsid_conc_nm = float((total_vp_um * assembly_yield / float(n_sub)) * 1e3)

    # Kinetic trapping increases sharply when contact energy is too strong (< -4.4 kcal/mol)
    trap_excess = max(0.0, (-dg_contact) - 4.05)
    kinetic_trap_index = float(1.0 - math.exp(-1.8 * (trap_excess ** 2)))

    # Two-state Gibbs-Helmholtz nanoDSF thermal melting profile
    tm_eff_c = float(spec.tm_celsius + tm_shift_c)
    tm_k = tm_eff_c + 273.15
    dh_m_kcal = 145.0  # cooperative unfolding enthalpy of capsid subunit patch (kcal/mol)
    dcp_kcal = 2.4     # heat capacity change (kcal / (mol * K))

    temps_c = np.linspace(35.0, 100.0, 131, dtype=np.float64)
    temps_k = temps_c + 273.15
    dg_curve = (
        dh_m_kcal * (1.0 - temps_k / tm_k)
        - dcp_kcal * ((tm_k - temps_k) + temps_k * np.log(temps_k / tm_k))
    )
    k_u = np.exp(np.clip(-dg_curve / (R_GAS_KCAL * temps_k), -60.0, 60.0))
    f_unfolded = k_u / (1.0 + k_u)

    t37_k = 310.15
    dg_37 = float(
        dh_m_kcal * (1.0 - t37_k / tm_k)
        - dcp_kcal * ((tm_k - t37_k) + t37_k * math.log(t37_k / tm_k))
    )

    return AssemblyThermodynamics(
        kd_pseudo_um=kd_pseudo_um,
        assembly_yield=assembly_yield,
        monomer_free_um=monomer_free_um,
        capsid_conc_nm=capsid_conc_nm,
        kinetic_trap_index=kinetic_trap_index,
        tm_celsius=tm_eff_c,
        dg_unfold_37c_kcal=dg_37,
        dsf_temperatures_c=temps_c,
        dsf_unfolded_fraction=f_unfolded.astype(np.float64),
    )


def _motif_similarity(seq_a: str, seq_b: str) -> float:
    """Compute physicochemical + positional identity similarity in [0, 1]."""
    n = min(len(seq_a), len(seq_b))
    if n == 0:
        return 0.0
    score = 0.0
    for ca, cb in zip(seq_a[:n], seq_b[:n]):
        if ca == cb:
            score += 1.0
        else:
            hd_diff = abs(KYTE_DOOLITTLE.get(ca, 0.0) - KYTE_DOOLITTLE.get(cb, 0.0))
            q_diff = abs(AA_CHARGE_PH74.get(ca, 0.0) - AA_CHARGE_PH74.get(cb, 0.0))
            score += 0.45 * math.exp(-0.35 * hd_diff - 0.8 * q_diff)
    return float(score / float(n))


def evaluate_capsid_variant(
    spec: SerotypeSpec,
    vr8_insertion: str,
    vr4_mutation: str,
    target_tissue: str = "cns_bbb",
    variant_id: str = "var-0",
    total_vp_um: float = 12.0,
) -> CapsidVariantScore:
    """Evaluate a candidate engineered AAV capsid across tropism, NAb evasion, and stability.

    Args:
        spec: Parent AAV serotype specification.
        vr8_insertion: 7-amino-acid VR-VIII 3-fold spike insertion peptide.
        vr4_mutation: 7-amino-acid VR-IV surface loop sequence.
        target_tissue: Target organ ('cns_bbb', 'liver', 'cardiac_muscle', 'retina').
        variant_id: Label for this candidate.
        total_vp_um: VP monomer concentration for Zlotnick assembly scoring (uM).

    Returns:
        CapsidVariantScore containing all 3 Pareto objectives and biophysical diagnostics.
    """
    if target_tissue not in TARGET_RECEPTOR_PROFILES:
        valid = ", ".join(sorted(TARGET_RECEPTOR_PROFILES.keys()))
        raise ValueError(f"Unknown target_tissue '{target_tissue}'. Valid: {valid}")

    vr8 = vr8_insertion.strip().upper()
    vr4 = vr4_mutation.strip().upper()
    if len(vr8) < 5 or len(vr4) < 5:
        raise ValueError("VR-VIII and VR-IV motifs must be at least 5 residues long")

    profile = TARGET_RECEPTOR_PROFILES[target_tissue]
    motifs = profile["preferred_motifs"]
    assert isinstance(motifs, tuple)
    ideal_q = float(profile["ideal_charge"])  # type: ignore[arg-type]
    ideal_h = float(profile["ideal_hydropathy"])  # type: ignore[arg-type]
    ideal_arom = float(profile["ideal_aromatic_frac"])  # type: ignore[arg-type]

    # 1. Receptor binding affinity & tropism score
    best_motif_sim = max(_motif_similarity(vr8, str(m)) for m in motifs)
    net_q_vr8 = sum(AA_CHARGE_PH74.get(aa, 0.0) for aa in vr8)
    mean_kd_vr8 = sum(KYTE_DOOLITTLE.get(aa, 0.0) for aa in vr8) / float(len(vr8))
    arom_frac = sum(1 for aa in vr8 if aa in "FWY") / float(len(vr8))
    pro_cys_count = sum(1 for aa in vr8 if aa in "PC")

    # RGD motif bonus specifically for integrin-mediated cardiac/skeletal muscle tropism
    rgd_bonus = 0.12 if (target_tissue == "cardiac_muscle" and "RGD" in vr8) else 0.0
    # Hydrophobic-basic amphipathic signature for BBB transcytosis
    bbb_bonus = 0.08 if (target_tissue == "cns_bbb" and ("PF" in vr8 or "AV" in vr8)) else 0.0

    phys_match = math.exp(
        -0.18 * ((net_q_vr8 - ideal_q) ** 2)
        - 0.22 * ((mean_kd_vr8 - ideal_h) ** 2)
        - 3.0 * ((arom_frac - ideal_arom) ** 2)
    )
    aavr_factor = 1.0 / (1.0 + (spec.aavr_kd_nm / 60.0))
    base_trop = spec.tissue_baseline.get(target_tissue, 0.5)
    raw_trop = (
        0.28 * base_trop
        + 0.42 * best_motif_sim
        + 0.22 * phys_match
        + 0.08 * aavr_factor
        + rgd_bonus
        + bbb_bonus
        - 0.07 * pro_cys_count
    )
    tropism_score = float(max(0.01, min(0.99, raw_trop)))
    dg_bind_kcal = float(-5.5 - 6.8 * tropism_score)

    # 2. Neutralizing Antibody (NAb) Epitope Evasion Score
    # Diverging VR-IV and VR-VIII away from wild-type immunodominant epitopes masks pre-existing IgG
    vr8_wt_sim = _motif_similarity(vr8, spec.vr8_loop)
    vr4_wt_sim = _motif_similarity(vr4, spec.vr4_loop)
    w3, w25, w5 = spec.nab_epitope_weights
    residual_epitope = w3 * vr8_wt_sim + w25 * vr4_wt_sim + w5 * 0.85
    # Penalize excessive exposed cationic patches (which attract polyreactive IgM/complement)
    net_q_vr4 = sum(AA_CHARGE_PH74.get(aa, 0.0) for aa in vr4)
    polyreactive_penalty = 0.04 * max(0.0, abs(net_q_vr8) + abs(net_q_vr4) - 4.0)
    effective_neutralization = spec.seroprevalence * residual_epitope + polyreactive_penalty
    immune_evasion_score = float(max(0.05, min(0.99, 1.0 - effective_neutralization)))

    # 3. Structural Steric Clash, Thermal Melting T_m & Zlotnick Assembly Stability
    mean_vol_vr8 = sum(AA_VOLUME_A3.get(aa, 130.0) for aa in vr8) / float(len(vr8))
    mean_vol_vr4 = sum(AA_VOLUME_A3.get(aa, 130.0) for aa in vr4) / float(len(vr4))
    steric_penalty = (
        max(0.0, (mean_vol_vr8 - 148.0) / 35.0) ** 2
        + max(0.0, (mean_vol_vr4 - 145.0) / 35.0) ** 2
        + 0.35 * sum(1 for aa in vr8 + vr4 if aa == "C")
        + 0.18 * sum(1 for aa in vr8 + vr4 if aa == "P")
    )
    # Overly hydrophobic exposed surface loops trigger capsid aggregation
    hydro_agg_penalty = max(0.0, mean_kd_vr8 - 1.0) * 0.8 + max(
        0.0, (sum(KYTE_DOOLITTLE.get(aa, 0.0) for aa in vr4) / float(len(vr4))) - 0.8
    ) * 0.7
    # Slight divergence penalty on fold packing
    divergence_cost = 0.25 * (1.0 - vr4_wt_sim)

    dg_contact_shift = 0.16 * steric_penalty + 0.12 * hydro_agg_penalty + 0.08 * divergence_cost
    tm_shift_c = -3.8 * steric_penalty - 2.6 * hydro_agg_penalty - 2.0 * divergence_cost

    assembly = compute_zlotnick_assembly(
        spec,
        total_vp_um=total_vp_um,
        dg_contact_shift_kcal=dg_contact_shift,
        tm_shift_c=tm_shift_c,
    )
    tm_norm = max(0.0, min(1.0, (assembly.tm_celsius - 52.0) / 40.0))
    stability_score = float(
        max(
            0.01,
            min(
                0.99,
                0.55 * assembly.assembly_yield
                + 0.45 * tm_norm
                - 0.15 * assembly.kinetic_trap_index,
            ),
        )
    )

    psi_mv = compute_debye_huckel_patch_potential(vr8)

    return CapsidVariantScore(
        variant_id=variant_id,
        parent_serotype=spec.name,
        vr8_insertion=vr8,
        vr4_mutation=vr4,
        target_tissue=target_tissue,
        tropism_score=tropism_score,
        immune_evasion_score=immune_evasion_score,
        stability_score=stability_score,
        tm_celsius=assembly.tm_celsius,
        dg_bind_kcal=dg_bind_kcal,
        surface_potential_mv=psi_mv,
        assembly_yield=assembly.assembly_yield,
    )


def _dominates(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> bool:
    """Return True if objective vector a Pareto-dominates b (all maximization)."""
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def fast_non_dominated_sort(
    objectives: Sequence[Tuple[float, float, float]],
) -> List[List[int]]:
    """Deb et al. (2002) O(M * N^2) fast non-dominated sorting for NSGA-II."""
    n = len(objectives)
    dom_sets: List[List[int]] = [[] for _ in range(n)]
    dom_counts: List[int] = [0] * n
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(objectives[p], objectives[q]):
                dom_sets[p].append(q)
            elif _dominates(objectives[q], objectives[p]):
                dom_counts[p] += 1
        if dom_counts[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: List[int] = []
        for p in fronts[i]:
            for q in dom_sets[p]:
                dom_counts[q] -= 1
                if dom_counts[q] == 0:
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)
    return fronts


def compute_crowding_distances(
    front: Sequence[int],
    objectives: Sequence[Tuple[float, float, float]],
) -> Dict[int, float]:
    """Compute NSGA-II crowding distances for members of a single Pareto front."""
    distances: Dict[int, float] = {idx: 0.0 for idx in front}
    if len(front) <= 2:
        for idx in front:
            distances[idx] = float("inf")
        return distances

    num_obj = 3
    for m in range(num_obj):
        sorted_f = sorted(front, key=lambda idx: objectives[idx][m])
        distances[sorted_f[0]] = float("inf")
        distances[sorted_f[-1]] = float("inf")
        f_min = objectives[sorted_f[0]][m]
        f_max = objectives[sorted_f[-1]][m]
        span = max(f_max - f_min, 1e-12)
        for k in range(1, len(sorted_f) - 1):
            if math.isinf(distances[sorted_f[k]]):
                continue
            prev_val = objectives[sorted_f[k - 1]][m]
            next_val = objectives[sorted_f[k + 1]][m]
            distances[sorted_f[k]] += (next_val - prev_val) / span
    return distances


def _mutate_peptide(seq: str, rng: np.random.Generator, rate: float = 0.25) -> str:
    """Apply point mutations biased toward surface-compatible polar/aliphatic residues."""
    surface_alphabet = "ADEFGHIKLNPQRSTVY"
    chars = list(seq)
    mutated = False
    for idx in range(len(chars)):
        if float(rng.random()) < rate:
            chars[idx] = surface_alphabet[int(rng.integers(0, len(surface_alphabet)))]
            mutated = True
    if not mutated:
        pos = int(rng.integers(0, len(chars)))
        chars[pos] = surface_alphabet[int(rng.integers(0, len(surface_alphabet)))]
    return "".join(chars)


def _crossover_peptide(seq_a: str, seq_b: str, rng: np.random.Generator) -> str:
    """Single-point crossover between two 7-mer loop sequences."""
    n = min(len(seq_a), len(seq_b))
    cut = int(rng.integers(1, n))
    return seq_a[:cut] + seq_b[cut:n]


def _estimate_hypervolume_3d(
    front: Sequence[CapsidVariantScore],
    rng: np.random.Generator,
    n_samples: int = 2000,
) -> float:
    """Estimate 3D dominated hypervolume relative to reference origin (0, 0, 0)."""
    if not front:
        return 0.0
    pts = np.array(
        [[v.tropism_score, v.immune_evasion_score, v.stability_score] for v in front],
        dtype=np.float64,
    )
    samples = rng.random((n_samples, 3))
    dominated = np.any(np.all(pts[None, :, :] >= samples[:, None, :], axis=2), axis=1)
    return float(np.mean(dominated))


def optimize_capsid_nsga2(
    serotype: str = "AAV9",
    target_tissue: str = "cns_bbb",
    generations: int = 18,
    population_size: int = 28,
    seed: int = 42,
) -> CapsidDesignResult:
    """Run 3-objective NSGA-II evolutionary engineering of AAV VR-VIII/VR-IV loops.

    Simultaneously maximizes:
      1. Target tissue tropism score
      2. Pre-existing NAb immune evasion score
      3. Zlotnick 60-mer assembly + nanoDSF thermal stability score

    Args:
        serotype: Parent AAV serotype backbone.
        target_tissue: Target organ ('cns_bbb', 'liver', 'cardiac_muscle', 'retina').
        generations: Number of NSGA-II evolutionary generations (>= 1).
        population_size: Number of capsid variants maintained per generation (>= 6).
        seed: Random number generator seed for deterministic reproducibility.

    Returns:
        CapsidDesignResult with Pareto-optimal variants, 60-mer geometry, and assembly profile.
    """
    if generations < 1:
        raise ValueError("generations must be >= 1")
    if population_size < 6:
        raise ValueError("population_size must be >= 6")

    spec = get_serotype(serotype)
    if target_tissue not in TARGET_RECEPTOR_PROFILES:
        raise ValueError(f"Unknown target_tissue '{target_tissue}'")

    rng = np.random.default_rng(seed)
    motifs = TARGET_RECEPTOR_PROFILES[target_tissue]["preferred_motifs"]
    assert isinstance(motifs, tuple)

    # Seed initial population with wild-type, receptor motifs, and randomized surface loops
    pairs: List[Tuple[str, str]] = [(spec.vr8_loop[:7].ljust(7, "A"), spec.vr4_loop[:7].ljust(7, "A"))]
    for m in motifs:
        pairs.append((str(m)[:7], _mutate_peptide(spec.vr4_loop[:7].ljust(7, "A"), rng, rate=0.35)))
    while len(pairs) < population_size:
        base_vr8 = str(motifs[int(rng.integers(0, len(motifs)))]) if rng.random() < 0.5 else spec.vr8_loop[:7]
        base_vr4 = spec.vr4_loop[:7].ljust(7, "A")
        pairs.append(
            (
                _mutate_peptide(base_vr8.ljust(7, "A"), rng, rate=0.45),
                _mutate_peptide(base_vr4, rng, rate=0.45),
            )
        )

    evaluated = [
        evaluate_capsid_variant(spec, v8, v4, target_tissue=target_tissue, variant_id=f"G0-{idx:02d}")
        for idx, (v8, v4) in enumerate(pairs)
    ]

    for gen in range(1, generations + 1):
        objs = [(v.tropism_score, v.immune_evasion_score, v.stability_score) for v in evaluated]
        fronts = fast_non_dominated_sort(objs)
        ranks: Dict[int, int] = {}
        crowd: Dict[int, float] = {}
        for r_idx, front in enumerate(fronts):
            for idx in front:
                ranks[idx] = r_idx
            crowd.update(compute_crowding_distances(front, objs))

        # Generate offspring via binary tournament + crossover + mutation
        offspring: List[CapsidVariantScore] = []
        seen = {(v.vr8_insertion, v.vr4_mutation) for v in evaluated}
        for c_idx in range(population_size):
            parents: List[CapsidVariantScore] = []
            for _ in range(2):
                i1 = int(rng.integers(0, len(evaluated)))
                i2 = int(rng.integers(0, len(evaluated)))
                if ranks[i1] < ranks[i2] or (ranks[i1] == ranks[i2] and crowd[i1] > crowd[i2]):
                    parents.append(evaluated[i1])
                else:
                    parents.append(evaluated[i2])

            child_vr8 = _crossover_peptide(parents[0].vr8_insertion, parents[1].vr8_insertion, rng)
            child_vr4 = _crossover_peptide(parents[0].vr4_mutation, parents[1].vr4_mutation, rng)
            if float(rng.random()) < 0.75:
                child_vr8 = _mutate_peptide(child_vr8, rng, rate=0.28)
            if float(rng.random()) < 0.75:
                child_vr4 = _mutate_peptide(child_vr4, rng, rate=0.28)
            if (child_vr8, child_vr4) in seen:
                child_vr8 = _mutate_peptide(child_vr8, rng, rate=0.35)
            seen.add((child_vr8, child_vr4))
            offspring.append(
                evaluate_capsid_variant(
                    spec,
                    child_vr8,
                    child_vr4,
                    target_tissue=target_tissue,
                    variant_id=f"G{gen}-{c_idx:02d}",
                )
            )

        combined = evaluated + offspring
        comb_objs = [(v.tropism_score, v.immune_evasion_score, v.stability_score) for v in combined]
        comb_fronts = fast_non_dominated_sort(comb_objs)

        next_pop: List[CapsidVariantScore] = []
        for r_idx, front in enumerate(comb_fronts):
            cd_map = compute_crowding_distances(front, comb_objs)
            front_sorted = sorted(front, key=lambda idx: cd_map[idx], reverse=True)
            for idx in front_sorted:
                if len(next_pop) >= population_size:
                    break
                v = combined[idx]
                next_pop.append(
                    CapsidVariantScore(
                        variant_id=v.variant_id,
                        parent_serotype=v.parent_serotype,
                        vr8_insertion=v.vr8_insertion,
                        vr4_mutation=v.vr4_mutation,
                        target_tissue=v.target_tissue,
                        tropism_score=v.tropism_score,
                        immune_evasion_score=v.immune_evasion_score,
                        stability_score=v.stability_score,
                        tm_celsius=v.tm_celsius,
                        dg_bind_kcal=v.dg_bind_kcal,
                        surface_potential_mv=v.surface_potential_mv,
                        assembly_yield=v.assembly_yield,
                        pareto_rank=r_idx,
                        crowding_distance=cd_map[idx],
                    )
                )
            if len(next_pop) >= population_size:
                break
        evaluated = next_pop

    pareto_front = sorted(
        [v for v in evaluated if v.pareto_rank == 0],
        key=lambda v: v.tropism_score,
        reverse=True,
    )
    best_balanced = max(
        pareto_front if pareto_front else evaluated,
        key=lambda v: (v.tropism_score * v.immune_evasion_score * v.stability_score) ** (1.0 / 3.0),
    )

    geometry = build_icosahedral_capsid(spec.outer_radius_nm)
    baseline_assembly = compute_zlotnick_assembly(spec)
    hv = _estimate_hypervolume_3d(pareto_front, rng=np.random.default_rng(seed + 101))

    return CapsidDesignResult(
        parent_serotype=spec,
        target_tissue=target_tissue,
        generations=generations,
        population_size=population_size,
        pareto_front=pareto_front,
        all_candidates=evaluated,
        geometry=geometry,
        baseline_assembly=baseline_assembly,
        best_balanced=best_balanced,
        hypervolume_proxy=hv,
    )
