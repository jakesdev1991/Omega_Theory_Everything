# Copyright (c) 2025-2026 Jacob See. Licensed under MIT; see ../LICENSE.
"""Targeted tests for the exploratory inhomogeneous COD TFIM benchmark."""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.inhomogeneous_cod_tfim import (  # noqa: E402
    DEFAULT_DR,
    DEFAULT_H0,
    DEFAULT_J0,
    DEFAULT_RS,
    DEFAULT_SITES,
    InhomogeneousCODResult,
    analyze_inhomogeneous_cod_tfim,
    bdg_majorana_matrix,
    build_inhomogeneous_chain,
    cod_lp_ratio,
    coupling_of_r,
    ground_state_covariance,
    nearest_neighbor_decay_proxy,
    pfaffian,
    phi_of_r,
    positive_bdg_energies,
    schwarzschild_sqrt_g_rr,
    zz_correlation,
)


@pytest.fixture(scope="module")
def result() -> InhomogeneousCODResult:
    return analyze_inhomogeneous_cod_tfim()


def _dense_ising_hamiltonian(couplings: np.ndarray, fields: np.ndarray) -> np.ndarray:
    """Dense H = -sum J_i Z_i Z_(i+1) - sum h_i X_i for small-N cross-checks."""
    sites = fields.size
    z = np.diag([1.0, -1.0])
    x = np.array([[0.0, 1.0], [1.0, 0.0]])

    def single_site(op: np.ndarray, site: int) -> np.ndarray:
        out = np.array([[1.0]])
        for index in range(sites):
            out = np.kron(out, op if index == site else np.eye(2))
        return out

    hamiltonian = np.zeros((2**sites, 2**sites), dtype=float)
    for index in range(sites - 1):
        hamiltonian -= (
            couplings[index] * single_site(z, index) @ single_site(z, index + 1)
        )
    for index in range(sites):
        hamiltonian -= fields[index] * single_site(x, index)
    return hamiltonian


def test_default_grid_and_profile_are_strictly_exterior() -> None:
    radii, phi, couplings, fields = build_inhomogeneous_chain()
    assert DEFAULT_SITES == 80
    assert radii.size == 80
    assert couplings.size == 79
    assert fields.size == 80
    assert radii[0] == pytest.approx(DEFAULT_RS + DEFAULT_DR)
    assert radii[-1] == pytest.approx(DEFAULT_RS + DEFAULT_SITES * DEFAULT_DR)
    assert np.all(radii > DEFAULT_RS)
    assert np.allclose(phi**2, DEFAULT_RS / radii)
    assert np.all(np.diff(phi) < 0.0)
    assert np.allclose(fields, DEFAULT_H0)
    assert np.all(couplings > 0.0)
    assert np.all(couplings < DEFAULT_H0)
    assert couplings[0] < couplings[-1]

    for radius, coupling in zip(radii[:-1], couplings):
        expected = DEFAULT_H0 * math.exp(
            -math.log(DEFAULT_H0 / DEFAULT_J0) / math.sqrt(1.0 - DEFAULT_RS / radius)
        )
        assert coupling == pytest.approx(expected, rel=1e-14)
    assert coupling_of_r(1e12) == pytest.approx(DEFAULT_J0, rel=1e-11)
    assert cod_lp_ratio(phi[0]) == pytest.approx(math.sqrt(1.0 - phi[0] ** 2))
    assert schwarzschild_sqrt_g_rr(2.0) == pytest.approx(math.sqrt(2.0))


def test_bdg_ground_energy_and_zz_correlations_match_dense_ed() -> None:
    couplings = np.array([0.2, 0.7, 0.4, 0.9])
    fields = np.array([1.3, 0.8, 1.5, 1.1, 0.6])
    matrix = bdg_majorana_matrix(couplings, fields)
    assert matrix.shape == (10, 10)
    np.testing.assert_allclose(matrix, -matrix.T, atol=1e-15)

    energies = positive_bdg_energies(matrix)
    assert energies.size == 5
    assert np.all(energies > 0.0)
    ground_energy = -0.5 * float(np.sum(energies))
    covariance = ground_state_covariance(matrix)
    np.testing.assert_allclose(covariance, -covariance.T, atol=1e-12)
    np.testing.assert_allclose(covariance @ covariance.T, np.eye(10), atol=1e-10)

    hamiltonian = _dense_ising_hamiltonian(couplings, fields)
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    assert ground_energy == pytest.approx(eigenvalues[0], abs=1e-10)
    state = eigenvectors[:, 0]
    sites = fields.size
    z = np.diag([1.0, -1.0])

    def dense_zz(left: int, right: int) -> float:
        ops = []
        for site in range(sites):
            op = z if site in (left, right) else np.eye(2)
            ops.append(op)
        product = ops[0]
        for op in ops[1:]:
            product = np.kron(product, op)
        return float(state @ product @ state)

    for left in range(sites):
        for right in range(left + 1, sites):
            assert zz_correlation(covariance, left, right) == pytest.approx(
                dense_zz(left, right), abs=1e-9
            )


def test_standard_pfaffian_sign_and_invalid_inputs() -> None:
    matrix = np.array(
        [
            [0.0, 1.0, 2.0, 3.0],
            [-1.0, 0.0, 4.0, 5.0],
            [-2.0, -4.0, 0.0, 6.0],
            [-3.0, -5.0, -6.0, 0.0],
        ]
    )
    assert pfaffian(matrix) == pytest.approx(1.0 * 6.0 - 2.0 * 5.0 + 3.0 * 4.0)
    with pytest.raises(ValueError):
        pfaffian(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        phi_of_r(0.5, 1.0)
    with pytest.raises(ValueError):
        coupling_of_r(1.0)
    with pytest.raises(ValueError):
        coupling_of_r(2.0, j0=0.05, h0=0.01)
    with pytest.raises(ValueError):
        cod_lp_ratio(1.1)
    with pytest.raises(ValueError):
        schwarzschild_sqrt_g_rr(1.0)
    with pytest.raises(ValueError):
        bdg_majorana_matrix([0.1], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        bdg_majorana_matrix([0.1, 0.2], [1.0, -1.0, 1.0])


def test_eighty_site_analysis_reports_near_flat_two_factor_proxy(
    result: InhomogeneousCODResult,
) -> None:
    assert result.sites == 80
    assert result.ground_energy == pytest.approx(-80.012046107820, abs=1e-8)
    assert result.minimum_quasiparticle_energy == pytest.approx(
        1.933219095356, abs=1e-8
    )
    assert result.kappa_reference == pytest.approx(3.688566709673, abs=1e-9)
    assert np.all(np.isfinite(result.kappa_nn))
    assert np.all(result.kappa_nn > 0.0)
    assert np.all(np.isfinite(result.sqrt_g_rr))
    assert np.all(result.sqrt_g_rr > 0.0)

    lp_values = np.array([cod_lp_ratio(float(value)) for value in result.phi[:-1]])
    np.testing.assert_allclose(
        result.sqrt_g_rr, lp_values * result.kappa_nn / result.kappa_reference
    )
    assert nearest_neighbor_decay_proxy(result.covariance, 0) == pytest.approx(
        result.kappa_nn[0]
    )
    assert result.sqrt_g_rr[0] == pytest.approx(0.853174, abs=1e-5)
    assert result.sqrt_g_rr[-1] == pytest.approx(0.980034, abs=1e-5)

    # The given coupling profile makes the normalized local-uniform decay ratio
    # equal the Schwarzschild column identically. Including l_P(Phi) removes
    # that divergence and leaves a near-flat two-factor proxy.
    np.testing.assert_allclose(
        result.local_uniform_kappa_ratio,
        result.schwarzschild_sqrt_g_rr,
        rtol=0.0,
        atol=1e-12,
    )
    assert np.all(result.sqrt_g_rr < result.schwarzschild_sqrt_g_rr)
    assert result.sqrt_g_rr.max() / result.sqrt_g_rr.min() < 1.25
    assert (
        result.schwarzschild_sqrt_g_rr.max() / result.schwarzschild_sqrt_g_rr.min()
        > 3.0
    )
