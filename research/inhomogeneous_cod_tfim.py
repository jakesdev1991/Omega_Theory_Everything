# Copyright (c) 2025-2026 Jacob See. SPDX-License-Identifier: MIT
"""Exploratory 80-site BdG benchmark for an inhomogeneous COD transverse-field Ising model.

This is a finite-lattice diagnostic, not a derivation of a physical metric and
not a validated model. It implements the fixed radial profile

    Phi(r) = sqrt(r_s / r),
    J(r) = h0 * exp(-ln(h0 / J0) / sqrt(1 - Phi(r)^2)),

on an open chain of ``sites`` spins with constant transverse field ``h0`` and
bond couplings ``J(r_i)``. The chain is solved in its Majorana-Bogoliubov-de
Gennes (BdG) form.

Observables used in the table
-----------------------------
* ``kappa_nn(r) = -ln |<Z_i Z_{i+1}>|`` is a nearest-neighbour decay-rate
  proxy computed from the BdG ground-state covariance. It is a finite-chain
  proxy, not the asymptotic inverse correlation length.
* The COD profile is the chosen ``l_P(Phi) / l_P0 = sqrt(1 - Phi^2)``.
* The reported two-factor proxy is

      sqrt(g_rr) = l_P(Phi) * kappa_nn(r) / kappa_ref,

  where ``kappa_ref`` is the same nearest-neighbour proxy for a uniform chain
  with ``J = J0`` and ``h = h0``. This is dimensionless with ``l_P0 = 1``.
* The comparison column is the areal Schwarzschild value
  ``(1 - r_s / r)^(-1/2)``.

The coupling profile is constructed so that
``ln(h0 / J(r)) / ln(h0 / J0) = (1 - r_s / r)^(-1/2)`` identically. The
two-factor product multiplies that ratio by ``l_P(Phi) = sqrt(1 - r_s / r)``,
which removes the divergence. The table therefore tests whether the finite
BdG state reproduces the Schwarzschild column under the stated definition; it
does not assume an answer or fit to the comparison column.

Run: python research/inhomogeneous_cod_tfim.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DEFAULT_SITES = 80
DEFAULT_J0 = 0.05
DEFAULT_H0 = 1.0
DEFAULT_RS = 1.0
DEFAULT_DR = 0.05

# One-based storage for site radii keeps the first grid point strictly outside
# the horizon: r_i = r_s + (i + 1) * dr for i = 0, ..., sites - 1.
_TABLE_INDICES = (0, 1, 2, 4, 9, 19, 39, 59, 78)


def phi_of_r(radius: float, r_s: float = DEFAULT_RS) -> float:
    """Return Phi(r) = sqrt(r_s / r) on the exterior r >= r_s."""
    if not math.isfinite(radius) or not math.isfinite(r_s) or r_s <= 0.0:
        raise ValueError("radius and r_s must be finite, with r_s > 0")
    if radius < r_s:
        raise ValueError("radius must be at least r_s")
    return math.sqrt(r_s / radius)


def coupling_of_r(
    radius: float,
    j0: float = DEFAULT_J0,
    h0: float = DEFAULT_H0,
    r_s: float = DEFAULT_RS,
) -> float:
    """Return J(r) = h0 * exp(-ln(h0 / J0) / sqrt(1 - Phi(r)^2)) for r > r_s."""
    if (
        not math.isfinite(j0)
        or not math.isfinite(h0)
        or j0 <= 0.0
        or h0 <= 0.0
        or j0 >= h0
    ):
        raise ValueError("j0 and h0 must be finite with 0 < j0 < h0")
    phi = phi_of_r(radius, r_s)
    one_minus_phi_squared = 1.0 - phi * phi
    if one_minus_phi_squared <= 0.0:
        raise ValueError("coupling profile is defined only for r > r_s")
    ratio = math.log(h0 / j0)
    return h0 * math.exp(-ratio / math.sqrt(one_minus_phi_squared))


def cod_lp_ratio(phi: float) -> float:
    """Chosen COD profile l_P(Phi) / l_P0 = sqrt(1 - Phi^2)."""
    if not math.isfinite(phi) or not 0.0 <= phi <= 1.0:
        raise ValueError("phi must lie in [0, 1]")
    return math.sqrt(1.0 - phi * phi)


def schwarzschild_sqrt_g_rr(radius: float, r_s: float = DEFAULT_RS) -> float:
    """Areal Schwarzschild sqrt(g_rr) = (1 - r_s / r)^(-1/2)."""
    if not math.isfinite(radius) or not math.isfinite(r_s) or r_s <= 0.0:
        raise ValueError("radius and r_s must be finite, with r_s > 0")
    if radius <= r_s:
        raise ValueError("radius must be greater than r_s")
    return 1.0 / math.sqrt(1.0 - r_s / radius)


def build_inhomogeneous_chain(
    sites: int = DEFAULT_SITES,
    j0: float = DEFAULT_J0,
    h0: float = DEFAULT_H0,
    r_s: float = DEFAULT_RS,
    dr: float = DEFAULT_DR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (radii, phi, bond_couplings, fields) for the open chain.

    Site i sits at r_i = r_s + (i + 1) * dr. The coupling on bond (i, i + 1)
    is J(r_i), so every bond uses the profile value at its left site radius.
    """
    if not isinstance(sites, int) or isinstance(sites, bool) or sites < 2:
        raise ValueError("sites must be an integer of at least two")
    if not math.isfinite(dr) or dr <= 0.0:
        raise ValueError("dr must be finite and positive")
    radii = np.array([r_s + (index + 1) * dr for index in range(sites)], dtype=float)
    phi = np.array([phi_of_r(float(radius), r_s) for radius in radii], dtype=float)
    bond_couplings = np.array(
        [coupling_of_r(float(radius), j0, h0, r_s) for radius in radii[:-1]],
        dtype=float,
    )
    fields = np.full(sites, h0, dtype=float)
    return radii, phi, bond_couplings, fields


def bdg_majorana_matrix(
    bond_couplings: np.ndarray | list[float],
    fields: np.ndarray | list[float],
) -> np.ndarray:
    """Build the 2N x 2N real Majorana-BdG matrix K for H = (i/4) w^T K w.

    Ordering is w = (a_0, b_0, a_1, b_1, ...), with a_j and b_j the two
    Majorana operators of site j. The Hamiltonian represented is

        H = -sum_i J_i Z_i Z_{i+1} - sum_i h_i X_i

    with open boundary conditions.
    """
    couplings = np.asarray(bond_couplings, dtype=float)
    field_values = np.asarray(fields, dtype=float)
    if field_values.ndim != 1 or field_values.size < 2:
        raise ValueError("fields must be a one-dimensional array of length >= 2")
    if couplings.ndim != 1 or couplings.size != field_values.size - 1:
        raise ValueError("bond_couplings must have length len(fields) - 1")
    if (
        not np.all(np.isfinite(couplings))
        or not np.all(np.isfinite(field_values))
        or np.any(couplings <= 0.0)
        or np.any(field_values <= 0.0)
    ):
        raise ValueError("couplings and fields must be finite and positive")

    sites = field_values.size
    matrix = np.zeros((2 * sites, 2 * sites), dtype=float)
    for site in range(sites):
        matrix[2 * site, 2 * site + 1] = 2.0 * field_values[site]
        matrix[2 * site + 1, 2 * site] = -2.0 * field_values[site]
    for site in range(sites - 1):
        matrix[2 * site + 1, 2 * site + 2] = 2.0 * couplings[site]
        matrix[2 * site + 2, 2 * site + 1] = -2.0 * couplings[site]
    return matrix


def positive_bdg_energies(matrix: np.ndarray) -> np.ndarray:
    """Return the N positive quasiparticle energies (positive half-spectrum of iK)."""
    hermitian_spectrum = np.linalg.eigvalsh(1j * matrix)
    positive = np.sort(hermitian_spectrum[hermitian_spectrum > 0.0].real)
    if positive.size != matrix.shape[0] // 2:
        raise ArithmeticError("BdG spectrum does not have the expected positive half")
    return positive


def ground_state_covariance(matrix: np.ndarray) -> np.ndarray:
    """Return the real antisymmetric Majorana covariance C_mn = i <w_m w_n>."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] % 2:
        raise ValueError("matrix must be square with an even dimension")
    if not np.allclose(matrix, -matrix.T, atol=1e-12):
        raise ValueError("matrix must be real antisymmetric")
    squared = matrix.T @ matrix
    eigenvalues, eigenvectors = np.linalg.eigh(squared)
    if np.any(eigenvalues <= 0.0):
        raise ArithmeticError("BdG matrix is singular; ground state is not isolated")
    inverse_sqrt = (eigenvectors * (1.0 / np.sqrt(eigenvalues))) @ eigenvectors.T
    covariance = -matrix @ inverse_sqrt
    return 0.5 * (covariance - covariance.T)


def pfaffian(matrix: np.ndarray) -> float:
    """Pfaffian of a real antisymmetric even-dimensional matrix."""
    values = np.array(matrix, dtype=float, copy=True)
    size = values.shape[0]
    if values.ndim != 2 or values.shape[1] != size or size % 2:
        raise ValueError("matrix must be square with even dimension")
    result = 1.0
    for pivot_index in range(0, size, 2):
        candidates = np.abs(values[pivot_index, pivot_index + 1 :])
        pivot = pivot_index + 1 + int(np.argmax(candidates))
        pivot_value = values[pivot_index, pivot]
        if abs(pivot_value) < 1e-300:
            return 0.0
        if pivot != pivot_index + 1:
            values[[pivot_index + 1, pivot], :] = values[[pivot, pivot_index + 1], :]
            values[:, [pivot_index + 1, pivot]] = values[:, [pivot, pivot_index + 1]]
            result = -result
        pivot_value = values[pivot_index, pivot_index + 1]
        result *= pivot_value
        for row in range(pivot_index + 2, size):
            for column in range(row + 1, size):
                update = (
                    values[pivot_index, row] * values[pivot_index + 1, column]
                    - values[pivot_index, column] * values[pivot_index + 1, row]
                ) / pivot_value
                values[row, column] -= update
                values[column, row] = -values[row, column]
    return float(result)


def zz_correlation(covariance: np.ndarray, left: int, right: int) -> float:
    """Return <Z_left Z_right> from the Majorana covariance matrix."""
    sites = covariance.shape[0] // 2
    if not 0 <= left < right < sites:
        raise ValueError("need 0 <= left < right < sites")
    distance = right - left
    block = covariance[2 * left + 1 : 2 * right + 1, 2 * left + 1 : 2 * right + 1]
    return ((-1.0) ** distance) * pfaffian(block)


def nearest_neighbor_decay_proxy(covariance: np.ndarray, site: int) -> float:
    """Return kappa_nn(site) = -ln |<Z_site Z_(site+1)>|."""
    correlation = abs(zz_correlation(covariance, site, site + 1))
    if correlation <= 0.0:
        raise ArithmeticError("nearest-neighbour correlator vanished")
    return -math.log(correlation)


@dataclass(frozen=True)
class InhomogeneousCODResult:
    """Finite-chain exploratory result; not a physical metric derivation."""

    sites: int
    radii: np.ndarray
    phi: np.ndarray
    bond_couplings: np.ndarray
    bond_radii: np.ndarray
    ground_energy: float
    minimum_quasiparticle_energy: float
    covariance: np.ndarray
    kappa_reference: float
    kappa_nn: np.ndarray
    sqrt_g_rr: np.ndarray
    schwarzschild_sqrt_g_rr: np.ndarray
    local_uniform_kappa_ratio: np.ndarray


def _uniform_reference_kappa(sites: int, j0: float, h0: float) -> float:
    """Nearest-neighbour proxy for a uniform chain with J=J0, h=h0."""
    couplings = np.full(sites - 1, j0, dtype=float)
    fields = np.full(sites, h0, dtype=float)
    covariance = ground_state_covariance(bdg_majorana_matrix(couplings, fields))
    central_bond = sites // 2 - 1
    return nearest_neighbor_decay_proxy(covariance, central_bond)


def analyze_inhomogeneous_cod_tfim(
    sites: int = DEFAULT_SITES,
    j0: float = DEFAULT_J0,
    h0: float = DEFAULT_H0,
    r_s: float = DEFAULT_RS,
    dr: float = DEFAULT_DR,
) -> InhomogeneousCODResult:
    """Solve the finite chain and build the radial comparison table."""
    radii, phi, couplings, fields = build_inhomogeneous_chain(
        sites=sites, j0=j0, h0=h0, r_s=r_s, dr=dr
    )
    matrix = bdg_majorana_matrix(couplings, fields)
    energies = positive_bdg_energies(matrix)
    covariance = ground_state_covariance(matrix)
    ground_energy = -0.5 * float(np.sum(energies))

    kappa_reference = _uniform_reference_kappa(sites, j0, h0)
    bond_radii = radii[:-1]
    bond_phi = phi[:-1]
    kappa_nn = np.array(
        [nearest_neighbor_decay_proxy(covariance, index) for index in range(sites - 1)],
        dtype=float,
    )
    lp_ratio = np.array([cod_lp_ratio(float(value)) for value in bond_phi], dtype=float)
    sqrt_g_rr = lp_ratio * kappa_nn / kappa_reference
    target = np.array(
        [schwarzschild_sqrt_g_rr(float(radius), r_s) for radius in bond_radii],
        dtype=float,
    )
    local_uniform_ratio = np.array(
        [math.log(h0 / float(coupling)) / math.log(h0 / j0) for coupling in couplings],
        dtype=float,
    )
    return InhomogeneousCODResult(
        sites=sites,
        radii=radii,
        phi=phi,
        bond_couplings=couplings,
        bond_radii=bond_radii,
        ground_energy=ground_energy,
        minimum_quasiparticle_energy=float(np.min(energies)),
        covariance=covariance,
        kappa_reference=kappa_reference,
        kappa_nn=kappa_nn,
        sqrt_g_rr=sqrt_g_rr,
        schwarzschild_sqrt_g_rr=target,
        local_uniform_kappa_ratio=local_uniform_ratio,
    )


def format_report(
    result: InhomogeneousCODResult,
    table_indices: tuple[int, ...] = _TABLE_INDICES,
) -> str:
    """Return a reproducible text report for the exploratory benchmark."""
    lines = [
        "Inhomogeneous COD transverse-field Ising chain (exploratory, not a derivation)",
        f"sites={result.sites}; J0={DEFAULT_J0}; h0={DEFAULT_H0}; "
        f"r_s={DEFAULT_RS}; dr={DEFAULT_DR}",
        "r_i = r_s + (i+1) dr; h_i = h0; J_i = J(r_i) on bond (i, i+1); open chain.",
        "Phi(r) = sqrt(r_s/r); J(r) = h0 exp(-ln(h0/J0)/sqrt(1-Phi^2)).",
        "BdG: Majorana form H=(i/4) w^T K w; ground-state covariance C_mn=i<w_m w_n>.",
        "sqrt(g_rr) = l_P(Phi) * kappa_nn(r) / kappa_ref, l_P(Phi)=sqrt(1-Phi^2), l_P0=1.",
        "kappa_nn(r) = -ln|<Z_i Z_(i+1)>|; kappa_ref is the same proxy at J=J0.",
        f"ground energy={result.ground_energy:.12f}; "
        f"min quasiparticle energy={result.minimum_quasiparticle_energy:.12f}; "
        f"kappa_ref={result.kappa_reference:.12f}",
        "ln(h0/J(r))/ln(h0/J0) equals the Schwarzschild column identically by construction;",
        "the two-factor product includes l_P(Phi) and removes that divergence.",
        "",
        "   r       Phi       J(r)          kappa_nn    sqrt(g_rr)   target       ratio",
    ]
    for index in table_indices:
        if not 0 <= index < result.sqrt_g_rr.size:
            continue
        ratio = result.sqrt_g_rr[index] / result.schwarzschild_sqrt_g_rr[index]
        lines.append(
            f"{result.bond_radii[index]:5.2f}  {result.phi[index]:8.6f}  "
            f"{result.bond_couplings[index]:11.5e}  {result.kappa_nn[index]:10.6f}  "
            f"{result.sqrt_g_rr[index]:11.6f}  "
            f"{result.schwarzschild_sqrt_g_rr[index]:10.6f}  {ratio:8.6f}"
        )
    return "\n".join(lines)


def main() -> int:
    result = analyze_inhomogeneous_cod_tfim()
    print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
