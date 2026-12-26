# Copyright (c) 2025-2026 Jacob See. Licensed under MIT; see ../LICENSE.
"""Targeted tests for the exploratory inverted critical/gapped mapping test."""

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
    cod_lp_ratio,
    nearest_neighbor_decay_proxy,
    schwarzschild_sqrt_g_rr,
)
from research.inverted_critical_gapped_mapping import (  # noqa: E402
    InvertedMappingResult,
    analyze_inverted_mapping,
    build_inverted_chain,
    field_of_r,
)


@pytest.fixture(scope="module")
def result() -> InvertedMappingResult:
    return analyze_inverted_mapping()


def test_field_profile_and_grid_are_strictly_exterior() -> None:
    radii, phi, couplings, fields = build_inverted_chain()
    assert DEFAULT_SITES == 80
    assert radii.size == 80
    assert couplings.size == 79
    assert fields.size == 80
    assert radii[0] == pytest.approx(DEFAULT_RS + DEFAULT_DR)
    assert radii[-1] == pytest.approx(DEFAULT_RS + DEFAULT_SITES * DEFAULT_DR)
    assert np.all(radii > DEFAULT_RS)
    assert np.allclose(phi**2, DEFAULT_RS / radii)
    assert np.all(np.diff(phi) < 0.0)
    assert np.allclose(couplings, DEFAULT_J0)
    assert fields[0] == pytest.approx(DEFAULT_H0 / (1.0 - DEFAULT_RS / radii[0]))
    assert fields[-1] == pytest.approx(1.25)
    assert fields[0] == pytest.approx(21.0)
    assert np.all(np.diff(fields) < 0.0)
    for radius, field in zip(radii, fields):
        assert field == pytest.approx(DEFAULT_H0 * radius / (radius - DEFAULT_RS))

    assert field_of_r(2.0) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        field_of_r(1.0)
    with pytest.raises(ValueError):
        field_of_r(0.5)
    with pytest.raises(ValueError):
        field_of_r(2.0, h0=0.0)
    with pytest.raises(ValueError):
        build_inverted_chain(sites=1)
    with pytest.raises(ValueError):
        build_inverted_chain(dr=0.0)
    with pytest.raises(ValueError):
        build_inverted_chain(j0=1.0, h0=1.0)


def test_small_chain_identities() -> None:
    small = analyze_inverted_mapping(sites=6)
    assert small.sites == 6
    assert small.radii.size == 6
    assert small.kappa_nn.size == 5
    assert small.kappa_nn_ratio.size == 5
    assert small.kappa_target_ratio.size == 5
    assert small.sqrt_g_rr.size == 5
    assert small.schwarzschild_sqrt_g_rr.size == 5
    assert np.isfinite(small.ground_energy)
    assert small.ground_energy < 0.0
    assert small.minimum_quasiparticle_energy > 0.0

    bond_phi = small.phi[:-1]
    lp_values = np.array([cod_lp_ratio(float(value)) for value in bond_phi])
    np.testing.assert_allclose(small.sqrt_g_rr, lp_values * small.kappa_nn_ratio)
    np.testing.assert_allclose(
        small.kappa_target_ratio, 1.0 / (1.0 - bond_phi**2), rtol=0.0, atol=1e-14
    )
    np.testing.assert_allclose(
        small.schwarzschild_sqrt_g_rr,
        [
            schwarzschild_sqrt_g_rr(float(radius), DEFAULT_RS)
            for radius in small.radii[:-1]
        ],
        rtol=0.0,
        atol=1e-14,
    )
    expected_local = np.array(
        [
            math.log(float(field) / DEFAULT_J0) / math.log(DEFAULT_H0 / DEFAULT_J0)
            for field in small.fields[:-1]
        ]
    )
    np.testing.assert_allclose(
        small.local_uniform_spin_kappa_ratio, expected_local, rtol=0.0, atol=1e-14
    )


def test_eighty_site_spin_decay_does_not_follow_inverse_square_target(
    result: InvertedMappingResult,
) -> None:
    assert result.sites == 80
    assert result.ground_energy == pytest.approx(-179.339439750584, abs=1e-8)
    assert result.minimum_quasiparticle_energy == pytest.approx(
        2.423435382145064, abs=1e-8
    )
    assert result.kappa_reference == pytest.approx(3.688566709673, abs=1e-9)
    assert np.all(np.isfinite(result.kappa_nn))
    assert np.all(result.kappa_nn > 0.0)
    assert nearest_neighbor_decay_proxy(result.covariance, 0) == pytest.approx(
        result.kappa_nn[0]
    )
    assert result.kappa_nn_ratio[0] == pytest.approx(1.7518, abs=1e-4)
    assert result.kappa_nn_ratio[-1] == pytest.approx(1.0609, abs=1e-4)
    assert result.sqrt_g_rr[0] == pytest.approx(0.382264, abs=1e-5)
    assert result.sqrt_g_rr[-1] == pytest.approx(0.947720, abs=1e-5)

    # The chosen field makes the target kappa ratio equal to h(r)/h0, but the
    # finite-chain spin decay remains far below that target.
    assert result.kappa_target_ratio[0] == pytest.approx(21.0)
    assert result.kappa_target_ratio[-1] == pytest.approx(1.2532, abs=1e-4)
    assert np.all(result.kappa_nn_ratio < result.kappa_target_ratio)
    assert result.local_uniform_spin_kappa_ratio[0] == pytest.approx(2.0163, abs=1e-4)
    assert np.all(result.local_uniform_spin_kappa_ratio < result.kappa_target_ratio)

    # Including the COD rendering factor leaves the two-factor proxy below the
    # areal Schwarzschild column across the chain.
    assert np.all(result.sqrt_g_rr < result.schwarzschild_sqrt_g_rr)
    assert result.sqrt_g_rr[0] / result.schwarzschild_sqrt_g_rr[0] == pytest.approx(
        0.0834, abs=1e-4
    )
    assert result.sqrt_g_rr[-1] / result.schwarzschild_sqrt_g_rr[-1] == pytest.approx(
        0.8466, abs=1e-4
    )
    assert result.kappa_nn.max() / result.kappa_nn.min() < 2.0
    assert result.kappa_target_ratio.max() / result.kappa_target_ratio.min() > 10.0
