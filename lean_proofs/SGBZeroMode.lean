-- Algebraic source-profile checks associated with a provisional
-- scalar-Gauss-Bonnet zero-mode study; this file is not an ODE solver.
--
-- Background context from docs/research/COVARIANT_COMPLETION_AND_TEST_GATE.md §2
-- and docs/research/GAUSS_BONNET_SCALARIZATION.md:
--   d/dx [ x(x-1) φ' ] + (3λ/x⁴) φ = 0, x ≥ 1, with a proposed horizon
--   condition and decay condition. The scalar function, ODE, boundary-value
--   problem, and numerical eigenvalue/threshold are NOT formalized here.
--
-- What is proved here (all machine-checked, no axioms):
--  1. The defined Schwarzschild curvature expression 48M²/r⁶ rewrites under
--     r = 2Mx as 3/(4 M⁴ x⁶), for nonzero M and x.
--  2. For the separately defined source profile `odeSource λ x = 3λ/x⁴`,
--     evaluation at x=1 gives 3λ; this is not a proof of a scalar-field
--     horizon-regularity condition or of a derivative boundary value.
--  3. The source profile is positive for λ>0 and x≥1 and strictly decreases
--     for positive x.
--  4. The stipulated expression `effMassSq := -η * gaussBonnetSchw` is
--     negative under the stated positive-parameter hypotheses.
--
-- These algebraic facts do not establish existence of a zero mode, a
-- scalarization instability, the physical horizon condition, asymptotic decay,
-- or the numerical threshold reported in the separate research note.

import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Real.Basic

namespace SGBZeroMode

open Real

/-- Areal radius in units of 2M: x = r/(2M). -/
noncomputable def xCoord (r M : ℝ) : ℝ := r / (2 * M)

/-- The stipulated Schwarzschild Gauss-Bonnet expression. No metric tensor
    or curvature computation is formalized in this file. -/
noncomputable def gaussBonnetSchw (M r : ℝ) : ℝ := 48 * M ^ 2 / r ^ 6

/-- Algebraic rewrite of the stipulated expression under `r = 2 M x`. -/
theorem gaussBonnet_in_x (M x : ℝ) (hM : M ≠ 0) (hx : x ≠ 0) :
    gaussBonnetSchw M (2 * M * x) = 3 / (4 * M ^ 4 * x ^ 6) := by
  dsimp [gaussBonnetSchw]
  field_simp
  ring

/-- The source term `3λ/x⁴` appearing in the proposed static s-wave ODE. -/
noncomputable def odeSource (lam x : ℝ) : ℝ := 3 * lam / x ^ 4

/-- The defined source profile evaluates to 3λ at x=1. This is only an
    evaluation of `odeSource`, not an ODE regularity theorem. -/
theorem odeSource_at_horizon (lam : ℝ) : odeSource lam 1 = 3 * lam := by
  dsimp [odeSource]; norm_num

/-- Source positivity for positive coupling on the exterior x ≥ 1. -/
theorem source_pos (lam x : ℝ) (hlam : 0 < lam) (hx : 1 ≤ x) : 0 < odeSource lam x := by
  dsimp [odeSource]
  have hx4 : 0 < x ^ 4 := pow_pos (by linarith) 4
  positivity

/-- Source strictly decreases with radius (the curvature source is strongest
    at the horizon). -/
theorem source_strictMono_anti (lam x y : ℝ) (hlam : 0 < lam) (hx : 0 < x) (hxy : x < y) :
    odeSource lam y < odeSource lam x := by
  dsimp [odeSource]
  have hx4 : 0 < x ^ 4 := pow_pos hx 4
  have hy4 : 0 < y ^ 4 := pow_pos (by linarith) 4
  have h : x ^ 4 < y ^ 4 := pow_lt_pow_left₀ hxy (by linarith : 0 ≤ x) (by norm_num : (4:ℕ) ≠ 0)
  have hnum : 0 < 3 * lam := by positivity
  exact (div_lt_div_iff₀ hy4 hx4).mpr (by nlinarith)

/-- A stipulated effective-mass expression `-η𝒢` for the chosen model.
    Defining this scalar expression does not construct the field equation or
    establish a tachyonic instability. -/
noncomputable def effMassSq (eta M r : ℝ) : ℝ := -eta * gaussBonnetSchw M r

/-- The stipulated expression is negative for positive η, M, and r; this is
    an algebraic sign check, not a scalarization-instability result. -/
theorem effMassSq_neg (eta M r : ℝ) (heta : 0 < eta) (hM : 0 < M) (hr : 0 < r) :
    effMassSq eta M r < 0 := by
  dsimp [effMassSq, gaussBonnetSchw]
  have h : 0 < 48 * M ^ 2 / r ^ 6 := by positivity
  have hneg : -eta * (48 * M ^ 2 / r ^ 6) < 0 := by
    have : 0 < eta * (48 * M ^ 2 / r ^ 6) := by positivity
    linarith
  exact hneg

end SGBZeroMode
