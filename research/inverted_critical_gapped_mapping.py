# Copyright (c) 2025-2026 Jacob See. SPDX-License-Identifier: MIT
"""Exploratory test of the inverted critical/gapped mapping for the COD inverse-square requirement.

This is a finite-lattice diagnostic, not a derivation of a physical metric and
not a validated model. It asks whether a non-circular Hamiltonian can produce
the correlation-decay scaling required by the areal COD dictionary,

    kappa(r) / kappa_inf = l_P(Phi)^(-2) = 1 / (1 - Phi(r)^2),

formalised in ``RadialDilation.lean`` as ``kappaInverseLpSq``. With
``Phi(r) = sqrt(r_s / r)`` and ``l_P(Phi)/l_P0 = sqrt(1 - Phi^2)``, this
requirement means the spin correlation length ``xi = 1/kappa`` must vanish as
``1 - Phi^2`` at the horizon.

The Hamiltonian is fixed without fitting the measured correlator:

* constant bond coupling ``J_i = J0``,
* transverse field ``h(r_i) = h0 / (1 - Phi(r_i)^2)``, which diverges at
  the horizon and is chosen from the strong-field quasiparticle-gap picture
  ``Delta ~ 2h``.

Two spin-decay diagnostics are reported from the BdG ground state:

* ``kappa_nn(r) = -ln |<Z_i Z_(i+1)>|``, a nearest-neighbour decay proxy
  (not the asymptotic inverse correlation length);
* the local uniform-chain spin rate ``ln(h(r)/J0)``, whose ratio to
  ``ln(h0/J0)`` is the exact asymptotic spin decay rate for a uniform
  transverse-field Ising chain.

The areal two-factor proxy is ``sqrt(g_rr) = l_P(Phi) * kappa_nn(r) / kappa_ref``
with ``kappa_ref`` the same nearest-neighbour proxy for the uniform baseline
chain ``J = J0, h = h0``. The comparison column is the areal Schwarzschild
value ``(1 - r_s/r)^(-1/2) = 1 / l_P(Phi)``.

The field profile is non-circular but the spin decay rate is not guaranteed to
follow it: in the uniform chain the asymptotic spin inverse correlation length
is logarithmic in ``h/J``, not linear in the quasiparticle gap. The table and
report state what the finite BdG state actually produces.

Run: python research/inverted_critical_gapped_mapping.py
"""

from __future__ import annotations

import math
import pathlib
import sys
from dataclasses import dataclass

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from research.inhomogeneous_cod_tfim import (  # noqa: E402
    DEFAULT_DR,
    DEFAULT_H0,
    DEFAULT_J0,
    DEFAULT_RS,
    DEFAULT_SITES,
    bdg_majorana_matrix,
    cod_lp_ratio,
    ground_state_covariance,
    nearest_neighbor_decay_proxy,
    phi_of_r,
    positive_bdg_energies,
    schwarzschild_sqrt_g_rr,
)

_TABLE_INDICES = (0, 1, 2, 4, 9, 19, 39, 59, 78)


def field_of_r(
    radius: float,
    h0: float = DEFAULT_H0,
    r_s: float = DEFAULT_RS,
) -> float:
    """Return h(r) = h0 / (1 - Phi(r)^2) = h0 * r / (r - r_s) for r > r_s."""
    if not math.isfinite(h0) or h0 <= 0.0:
        raise ValueError("h0 must be finite and positive")
    phi = phi_of_r(radius, r_s)
    one_minus_phi_squared = 1.0 - phi * phi
    if one_minus_phi_squared <= 0.0:
        raise ValueError("field profile is defined only for r > r_s")
    return h0 / one_minus_phi_squared


def build_inverted_chain(
    sites: int = DEFAULT_SITES,
    j0: float = DEFAULT_J0,
    h0: float = DEFAULT_H0,
    r_s: float = DEFAULT_RS,
    dr: float = DEFAULT_DR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (radii, phi, bond_couplings, fields) for the inverted chain.

    Bond couplings are constant at ``j0``; site fields follow
    ``h(r_i) = h0 / (1 - Phi(r_i)^2)`` on the same one-based radial grid as the
    earlier inhomogeneous benchmark.
    """
    if not isinstance(sites, int) or isinstance(sites, bool) or sites < 2:
        raise ValueError("sites must be an integer of at least two")
    if not math.isfinite(dr) or dr <= 0.0:
        raise ValueError("dr must be finite and positive")
    if (
        not math.isfinite(j0)
        or not math.isfinite(h0)
        or j0 <= 0.0
        or h0 <= 0.0
        or j0 >= h0
    ):
        raise ValueError("j0 and h0 must be finite with 0 < j0 < h0")
    radii = np.array([r_s + (index + 1) * dr for index in range(sites)], dtype=float)
    phi = np.array([phi_of_r(float(radius), r_s) for radius in radii], dtype=float)
    bond_couplings = np.full(sites - 1, j0, dtype=float)
    fields = np.array(
        [field_of_r(float(radius), h0, r_s) for radius in radii],
        dtype=float,
    )
    return radii, phi, bond_couplings, fields


def _uniform_reference_kappa(sites: int, j0: float, h0: float) -> float:
    """Nearest-neighbour proxy for the uniform chain with J=J0 and h=h0."""
    couplings = np.full(sites - 1, j0, dtype=float)
    fields = np.full(sites, h0, dtype=float)
    covariance = ground_state_covariance(bdg_majorana_matrix(couplings, fields))
    central_bond = sites // 2 - 1
    return nearest_neighbor_decay_proxy(covariance, central_bond)


@dataclass(frozen=True)
class InvertedMappingResult:
    """Exploratory finite-chain result; not a physical metric derivation."""

    sites: int
    radii: np.ndarray
    phi: np.ndarray
    bond_couplings: np.ndarray
    fields: np.ndarray
    ground_energy: float
    minimum_quasiparticle_energy: float
    covariance: np.ndarray
    kappa_reference: float
    kappa_nn: np.ndarray
    kappa_nn_ratio: np.ndarray
    kappa_target_ratio: np.ndarray
    local_uniform_spin_kappa_ratio: np.ndarray
    sqrt_g_rr: np.ndarray
    schwarzschild_sqrt_g_rr: np.ndarray


def analyze_inverted_mapping(
    sites: int = DEFAULT_SITES,
    j0: float = DEFAULT_J0,
    h0: float = DEFAULT_H0,
    r_s: float = DEFAULT_RS,
    dr: float = DEFAULT_DR,
) -> InvertedMappingResult:
    """Solve the inverted-field chain and compare spin decay with the requirement."""
    radii, phi, couplings, fields = build_inverted_chain(
        sites=sites, j0=j0, h0=h0, r_s=r_s, dr=dr
    )
    matrix = bdg_majorana_matrix(couplings, fields)
    energies = positive_bdg_energies(matrix)
    covariance = ground_state_covariance(matrix)
    ground_energy = -0.5 * float(np.sum(energies))

    kappa_reference = _uniform_reference_kappa(sites, j0, h0)
    kappa_nn = np.array(
        [nearest_neighbor_decay_proxy(covariance, index) for index in range(sites - 1)],
        dtype=float,
    )
    bond_radii = radii[:-1]
    bond_phi = phi[:-1]
    kappa_nn_ratio = kappa_nn / kappa_reference
    kappa_target_ratio = np.array(
        [1.0 / (1.0 - float(value) ** 2) for value in bond_phi],
        dtype=float,
    )
    lp_ratio = np.array([cod_lp_ratio(float(value)) for value in bond_phi], dtype=float)
    sqrt_g_rr = lp_ratio * kappa_nn_ratio
    target = np.array(
        [schwarzschild_sqrt_g_rr(float(radius), r_s) for radius in bond_radii],
        dtype=float,
    )
    local_uniform_spin_kappa_ratio = np.array(
        [math.log(float(field) / j0) / math.log(h0 / j0) for field in fields[:-1]],
        dtype=float,
    )
    return InvertedMappingResult(
        sites=sites,
        radii=radii,
        phi=phi,
        bond_couplings=couplings,
        fields=fields,
        ground_energy=ground_energy,
        minimum_quasiparticle_energy=float(np.min(energies)),
        covariance=covariance,
        kappa_reference=kappa_reference,
        kappa_nn=kappa_nn,
        kappa_nn_ratio=kappa_nn_ratio,
        kappa_target_ratio=kappa_target_ratio,
        local_uniform_spin_kappa_ratio=local_uniform_spin_kappa_ratio,
        sqrt_g_rr=sqrt_g_rr,
        schwarzschild_sqrt_g_rr=target,
    )


def format_report(
    result: InvertedMappingResult,
    table_indices: tuple[int, ...] = _TABLE_INDICES,
) -> str:
    """Return a reproducible text report for the exploratory inverted test."""
    lines = [
        "Inverted critical/gapped mapping test (exploratory, not a derivation)",
        f"sites={result.sites}; J0={DEFAULT_J0}; h0={DEFAULT_H0}; "
        f"r_s={DEFAULT_RS}; dr={DEFAULT_DR}",
        "r_i = r_s + (i+1) dr; J_i = J0 on every bond; h_i = h0 / (1 - Phi_i^2); open chain.",
        "Phi(r) = sqrt(r_s/r); l_P(Phi)/l_P0 = sqrt(1-Phi^2).",
        "Non-circular choice: the diverging field follows the strong-field gap picture Delta ~ 2h;",
        "it is not fitted to the measured spin correlator.",
        "kappa_nn(r) = -ln|<Z_i Z_(i+1)>| is a nearest-neighbour proxy, not the asymptotic spin rate.",
        "local_uniform rate uses the exact uniform-chain spin scaling ln(h/J); kappa_ref is the",
        "nearest-neighbour proxy of the uniform baseline chain J=J0, h=h0.",
        "Required scaling: kappa(r)/kappa_inf = l_P(Phi)^(-2) = 1/(1-Phi^2).",
        f"ground energy={result.ground_energy:.12f}; "
        f"min quasiparticle energy={result.minimum_quasiparticle_energy:.12f}; "
        f"kappa_ref={result.kappa_reference:.12f}",
        "The field makes the local quasiparticle gap large near the horizon, but the spin",
        "correlation decay stays logarithmic; it does not reproduce the inverse-square target.",
        "",
        "   r       Phi       h(r)       kappa_nn   kappa_nn/kref  target_k  "
        "sqrt(g_rr)   target       ratio",
    ]
    for index in table_indices:
        if not 0 <= index < result.sqrt_g_rr.size:
            continue
        ratio = result.sqrt_g_rr[index] / result.schwarzschild_sqrt_g_rr[index]
        lines.append(
            f"{result.radii[index]:5.2f}  {result.phi[index]:8.6f}  "
            f"{result.fields[index]:9.4f}  {result.kappa_nn[index]:9.5f}  "
            f"{result.kappa_nn_ratio[index]:12.5f}  "
            f"{result.kappa_target_ratio[index]:8.4f}  "
            f"{result.sqrt_g_rr[index]:10.6f}  "
            f"{result.schwarzschild_sqrt_g_rr[index]:10.6f}  {ratio:8.6f}"
        )
    return "\n".join(lines)


def main() -> int:
    result = analyze_inverted_mapping()
    print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
