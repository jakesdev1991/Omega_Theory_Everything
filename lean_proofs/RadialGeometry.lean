import RadialDilation
import RadialMetric
import Mathlib

/-!
# Radial geometry derived from the conformal factor

`RadialDilation.lean` *defines* the areal components `(1-Φ²)²` and
`((1+Φ)/(1-Φ))²` and proves algebra about them. This module derives both from
one geometric input, the conformally flat spatial metric

    h = Ω(ρ)² (dρ² + ρ² dS²),

by differentiating the areal radius `R(ρ) = Ω(ρ) ρ`. It also evaluates the ADM
mass as a limit at infinity, which was previously only a remark.

1. `gRR_eq_logSlope`, `gRR_gt_one_iff`: `g_RR = (1+s)⁻²` with
   `s = d ln Ω / d ln ρ`; on the exterior side of any throat (`-1 < s`),
   `g_RR > 1 ↔ s < 0`. The throat `R' = 0` is at `s = -1`
   (`areal_deriv_eq_zero_iff`).
2. `admFlux_tendsto`: for `Ω = f(A/ρ)` with `f 0 = 1` and `f` continuously
   differentiable at `0`, the ADM mass is `f'(0) A`.
3. The `ℓ_P`-only metric has `g_RR = (1-Φ²)²` and zero ADM mass; the
   isotropic dictionary has `g_RR = ((1+Φ)/(1-Φ))²`, ADM mass `2A`, and the
   same Misner–Sharp mass `2A` at every radius.
4. `arealPhi_eq_self_iff`: the isotropic label `Φ = M/(2ρ)` and the areal label
   `√(r_s/R)` are different functions on the same Schwarzschild exterior. They
   agree only at `0` and `1`, so `kappaRequired` and `kappaInverseLpSq` are
   requirements in two different dictionaries, not two forms of one.

## Model assumptions (stated, not derived)
* Conformal flatness and the profiles `Φ = A/ρ` are inputs. Nothing here
  derives either from Q-region data or from a field equation.
* `admFlux` is the ADM surface integral already specialised to a spherically
  symmetric conformally flat metric; that specialisation is not proved here.
-/

namespace RadialGeometry

open Filter Topology RadialDilation

/-! ## 1. Conformally flat radial geometry -/

/-- Areal radius of `Ω² (dρ² + ρ² dS²)`. -/
noncomputable def areal (Ω : ℝ → ℝ) (ρ : ℝ) : ℝ := Ω ρ * ρ

/-- Areal-gauge radial component: `Ω² dρ² = g_RR dR²`, so `g_RR = (Ω/R')²`. -/
noncomputable def gRR (Ω : ℝ → ℝ) (ρ : ℝ) : ℝ := (Ω ρ / deriv (areal Ω) ρ) ^ 2

/-- Logarithmic slope `d ln Ω / d ln ρ`. -/
noncomputable def logSlope (Ω : ℝ → ℝ) (ρ : ℝ) : ℝ := ρ * deriv Ω ρ / Ω ρ

/-- ADM surface integral at radius `ρ`. For `h = Ω² δ`,
`(1/16π) ∮ (∂ⱼ hᵢⱼ - ∂ᵢ hⱼⱼ) dSⁱ = -ρ² Ω Ω'`; the mass is its limit. -/
noncomputable def admFlux (Ω : ℝ → ℝ) (ρ : ℝ) : ℝ := -(ρ ^ 2 * Ω ρ * deriv Ω ρ)

theorem deriv_areal {Ω : ℝ → ℝ} {ρ : ℝ} (h : DifferentiableAt ℝ Ω ρ) :
    deriv (areal Ω) ρ = deriv Ω ρ * ρ + Ω ρ := by
  have := (h.hasDerivAt.mul (hasDerivAt_id ρ)).deriv
  have e : areal Ω = fun r => Ω r * r := rfl
  rw [e]
  simpa [Pi.mul_def] using this

theorem deriv_areal_eq_logSlope {Ω : ℝ → ℝ} {ρ : ℝ}
    (h : DifferentiableAt ℝ Ω ρ) (hΩ : Ω ρ ≠ 0) :
    deriv (areal Ω) ρ = Ω ρ * (1 + logSlope Ω ρ) := by
  rw [deriv_areal h, logSlope]
  field_simp
  ring

/-- **Throat.** The areal radius is stationary exactly at logarithmic slope
`-1`. -/
theorem areal_deriv_eq_zero_iff {Ω : ℝ → ℝ} {ρ : ℝ}
    (h : DifferentiableAt ℝ Ω ρ) (hΩ : Ω ρ ≠ 0) :
    deriv (areal Ω) ρ = 0 ↔ logSlope Ω ρ = -1 := by
  rw [deriv_areal_eq_logSlope h hΩ, mul_eq_zero, or_iff_right hΩ]
  constructor <;> intro h' <;> linarith

theorem gRR_eq_logSlope {Ω : ℝ → ℝ} {ρ : ℝ}
    (h : DifferentiableAt ℝ Ω ρ) (hΩ : Ω ρ ≠ 0) :
    gRR Ω ρ = 1 / (1 + logSlope Ω ρ) ^ 2 := by
  rw [gRR, deriv_areal_eq_logSlope h hΩ, div_mul_cancel_left₀ hΩ, inv_pow, one_div]

/-- **Dilation criterion.** Outside a throat, the areal metric dilates exactly
when the conformal factor decreases outward. -/
theorem gRR_gt_one_iff {Ω : ℝ → ℝ} {ρ : ℝ}
    (h : DifferentiableAt ℝ Ω ρ) (hΩ : Ω ρ ≠ 0) (hs : -1 < logSlope Ω ρ) :
    1 < gRR Ω ρ ↔ logSlope Ω ρ < 0 := by
  have hp : 0 < 1 + logSlope Ω ρ := by linarith
  rw [gRR_eq_logSlope h hΩ, one_lt_div (pow_pos hp 2)]
  constructor <;> intro h' <;> nlinarith

/-! ## 2. ADM mass of a profile `Ω = f(A/ρ)` -/

theorem hasDerivAt_profile {f : ℝ → ℝ} {f' A ρ : ℝ} (hρ : ρ ≠ 0)
    (hf : HasDerivAt f f' (A / ρ)) :
    HasDerivAt (fun r => f (A / r)) (f' * (-A / ρ ^ 2)) ρ := by
  have hi : HasDerivAt (fun r : ℝ => A / r) (-A / ρ ^ 2) ρ := by
    simpa [div_eq_mul_inv] using (hasDerivAt_inv hρ).const_mul A
  exact hf.comp ρ hi

theorem admFlux_profile {f : ℝ → ℝ} {f' A ρ : ℝ} (hρ : ρ ≠ 0)
    (hf : HasDerivAt f f' (A / ρ)) :
    admFlux (fun r => f (A / r)) ρ = f (A / ρ) * f' * A := by
  rw [admFlux, (hasDerivAt_profile hρ hf).deriv]
  field_simp

/-- **ADM mass of a harmonic profile.** `M_ADM = f'(0) A` (§4, general form). -/
theorem admFlux_tendsto {f f' : ℝ → ℝ} (A : ℝ)
    (hf : ∀ᶠ x in 𝓝 0, HasDerivAt f (f' x) x) (hf' : ContinuousAt f' 0)
    (h0 : f 0 = 1) :
    Tendsto (admFlux (fun r => f (A / r))) atTop (𝓝 (f' 0 * A)) := by
  have hx : Tendsto (fun ρ : ℝ => A / ρ) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop tendsto_id
  have hlim : Tendsto (fun ρ => f (A / ρ) * f' (A / ρ) * A) atTop
      (𝓝 (f 0 * f' 0 * A)) :=
    ((hf.self_of_nhds.continuousAt.tendsto.comp hx).mul
      (hf'.tendsto.comp hx)).mul_const A
  rw [h0, one_mul] at hlim
  refine hlim.congr' ?_
  filter_upwards [hx.eventually hf, eventually_ne_atTop 0] with ρ h hρ
  exact (admFlux_profile hρ h).symm

/-! ## 3a. `ℓ_P` as the only `Φ`-dependence -/

theorem hasDerivAt_lpRatio {x : ℝ} (hx : x ^ 2 < 1) :
    HasDerivAt lpRatio (-x / lpRatio x) x := by
  have h1 : HasDerivAt (fun y : ℝ => 1 - y ^ 2) (-(2 * x)) x := by
    simpa using (hasDerivAt_pow 2 x).const_sub 1
  have h2 := h1.sqrt (by linarith : (1 : ℝ) - x ^ 2 ≠ 0)
  have he : -(2 * x) / (2 * Real.sqrt (1 - x ^ 2)) = -x / lpRatio x := by
    rw [lpRatio, ← mul_neg, mul_div_mul_left _ _ two_ne_zero]
  rw [he] at h2
  exact h2

/-- The `ℓ_P`-only areal component, obtained by differentiating the areal
radius rather than by definition. -/
theorem gRR_lpOnly_derived {A ρ : ℝ} (hρ : ρ ≠ 0) (hx : (A / ρ) ^ 2 < 1) :
    gRR (fun r => lpRatio (A / r)) ρ = gRR_lpOnly (A / ρ) := by
  have hd := hasDerivAt_profile hρ (hasDerivAt_lpRatio hx)
  have hpos := lpRatio_pos _ hx
  have hsq := lpRatio_sq _ hx
  have hs : 1 + logSlope (fun r => lpRatio (A / r)) ρ = 1 / lpRatio (A / ρ) ^ 2 := by
    have e : logSlope (fun r => lpRatio (A / r)) ρ
        = (A / ρ) ^ 2 / lpRatio (A / ρ) ^ 2 := by
      rw [logSlope, hd.deriv]
      field_simp
    rw [e, eq_div_iff (pow_ne_zero 2 hpos.ne'), add_mul,
      div_mul_cancel₀ _ (pow_ne_zero 2 hpos.ne'), hsq]
    ring
  rw [gRR_eq_logSlope hd.differentiableAt hpos.ne', hs, gRR_lpOnly, hsq]
  simp

/-- **No Newtonian far field.** The `ℓ_P`-only metric with a harmonic profile
has zero ADM mass. -/
theorem admMass_lpOnly (A : ℝ) :
    Tendsto (admFlux (fun r => lpRatio (A / r))) atTop (𝓝 0) := by
  have hnear : ∀ᶠ x : ℝ in 𝓝 0, x ^ 2 < 1 :=
    (continuous_pow 2).continuousAt.eventually_lt continuousAt_const (by norm_num)
  have h0 : (0 : ℝ) ^ 2 < 1 := by norm_num
  have h := admFlux_tendsto (f := lpRatio) (f' := fun x => -x / lpRatio x) A
    (hnear.mono fun x hx => hasDerivAt_lpRatio hx)
    (continuousAt_id.neg.div (hasDerivAt_lpRatio h0).continuousAt (lpRatio_pos 0 h0).ne')
    (by simp [lpRatio])
  simpa using h

/-! ## 3b. The isotropic Schwarzschild dictionary, `Φ = A/ρ`, `A = M/2` -/

theorem hasDerivAt_conformalFactor (x : ℝ) :
    HasDerivAt conformalFactor (2 * (1 + x)) x := by
  have h := ((hasDerivAt_id x).const_add 1).pow 2
  have e : conformalFactor = fun y => (1 + y) ^ 2 := rfl
  rw [e]
  simpa [Pi.pow_def] using h

theorem one_add_logSlope_isotropic {A ρ : ℝ} (hρ : ρ ≠ 0) (h1 : 1 + A / ρ ≠ 0) :
    1 + logSlope (fun r => conformalFactor (A / r)) ρ
      = (1 - A / ρ) / (1 + A / ρ) := by
  have e : logSlope (fun r => conformalFactor (A / r)) ρ
      = -(2 * (A / ρ)) / (1 + A / ρ) := by
    rw [logSlope, (hasDerivAt_profile hρ (hasDerivAt_conformalFactor _)).deriv,
      conformalFactor, div_eq_div_iff (pow_ne_zero 2 h1) h1]
    field_simp
  rw [e, eq_div_iff h1, add_mul, div_mul_cancel₀ _ h1]
  ring

/-- The Schwarzschild areal component, obtained by differentiating
`R = ρ(1+A/ρ)²`. -/
theorem gRR_schwarzschild_derived {A ρ : ℝ} (hρ : ρ ≠ 0) (h1 : 1 + A / ρ ≠ 0) :
    gRR (fun r => conformalFactor (A / r)) ρ = gRR_schwarzschild (A / ρ) := by
  have hd := hasDerivAt_profile hρ (hasDerivAt_conformalFactor (A / ρ))
  rw [gRR_eq_logSlope hd.differentiableAt (pow_ne_zero 2 h1),
    one_add_logSlope_isotropic hρ h1, gRR_schwarzschild, one_div, ← inv_pow, inv_div]

/-- **ADM mass `M = 2A`** of the isotropic dictionary. -/
theorem admMass_isotropic (A : ℝ) :
    Tendsto (admFlux (fun r => conformalFactor (A / r))) atTop (𝓝 (2 * A)) := by
  have h := admFlux_tendsto (f := conformalFactor) (f' := fun x => 2 * (1 + x)) A
    (Eventually.of_forall hasDerivAt_conformalFactor)
    (by fun_prop) (by simp [conformalFactor])
  simpa using h

/-- **Constant quasi-local mass.** `(R/2)(1 - 1/g_RR) = 2A` at every radius,
equal to the ADM mass. At the horizon `g_RR` diverges and Lean's `x / 0 = 0`
convention gives `1/g_RR = 0`, which is also the limiting value. -/
theorem misnerSharp_isotropic {A ρ : ℝ} (hρ : ρ ≠ 0) (h1 : 1 + A / ρ ≠ 0) :
    areal (fun r => conformalFactor (A / r)) ρ / 2
      * (1 - 1 / gRR (fun r => conformalFactor (A / r)) ρ) = 2 * A := by
  rw [gRR_schwarzschild_derived hρ h1, areal, gRR_schwarzschild, conformalFactor]
  have hA : A = A / ρ * ρ := (div_mul_cancel₀ A hρ).symm
  generalize A / ρ = x at *
  subst hA
  field_simp
  ring

/-! ## 4. The two `Φ` labels in the corpus are different functions -/

/-- The areal label `√(r_s/R)` of the point whose isotropic label is `Φ`. -/
noncomputable def arealPhi (Φ : ℝ) : ℝ := 2 * Real.sqrt Φ / (1 + Φ)

/-- `arealPhi` is `√(r_s/R)` for `r_s = 4A`, `R = ρ(1+A/ρ)²`, `Φ = A/ρ`. -/
theorem arealPhi_sq {A ρ : ℝ} (hA : 0 ≤ A) (hρ : 0 < ρ) :
    arealPhi (A / ρ) ^ 2 = 4 * A / RadialMetric.arealRadius ρ (A / ρ) := by
  have hx : 0 ≤ A / ρ := div_nonneg hA hρ.le
  have h1 : 1 + A / ρ ≠ 0 := by positivity
  rw [arealPhi, div_pow, mul_pow, Real.sq_sqrt hx, RadialMetric.arealRadius]
  field_simp
  ring

/-- In the areal label, `ℓ_P²/ℓ_P0² = 1 - Φ²` is the squared lapse. In the
isotropic label it is not. -/
theorem lpRatio_arealPhi_sq {Φ : ℝ} (h0 : 0 ≤ Φ) :
    1 - arealPhi Φ ^ 2 = lapseSq Φ := by
  have h1 : 1 + Φ ≠ 0 := by positivity
  rw [arealPhi, div_pow, mul_pow, Real.sq_sqrt h0, lapseSq]
  field_simp
  ring

/-- **The labels agree only at the vacuum and the horizon.** -/
theorem arealPhi_eq_self_iff {Φ : ℝ} (h0 : 0 ≤ Φ) :
    arealPhi Φ = Φ ↔ Φ = 0 ∨ Φ = 1 := by
  have h1 : 1 + Φ ≠ 0 := by positivity
  constructor
  · intro h
    have hsq : 4 * Φ = Φ ^ 2 * (1 + Φ) ^ 2 := by
      have h' : arealPhi Φ ^ 2 = Φ ^ 2 := by rw [h]
      rw [arealPhi, div_pow, mul_pow, Real.sq_sqrt h0,
        div_eq_iff (pow_ne_zero 2 h1)] at h'
      linarith
    have hf : Φ * ((Φ - 1) * (Φ ^ 2 + 3 * Φ + 4)) = 0 := by linear_combination -hsq
    rcases mul_eq_zero.mp hf with h | h
    · exact Or.inl h
    · rcases mul_eq_zero.mp h with h | h
      · exact Or.inr (by linarith)
      · nlinarith
  · rintro (rfl | rfl)
    · simp [arealPhi]
    · norm_num [arealPhi]

end RadialGeometry
