<!-- Copyright (c) 2025-2026 Jacob See. Licensed under MIT; see LICENSE. -->

# Shell-capacity self-consistency attempt: Φ(r)² = r_s/r

**Status (2026-12-25): exploratory derivation attempt. It does not close.**
This note records an attempt to obtain the radial dictionary
\(\Phi(r)^2 = r_s/r\) from a shell entanglement capacity \(S \sim 4\pi r^2\).
It does not derive a physical metric. It does not validate any physics claim.
It does not lower a ledger ratchet. All steps are algebra under stated
assumptions; no numerical or Lean check accompanies this note.

Labels used below: **[Assumed]** input not derived here; **[Algebra]**
elementary manipulation; **[Breaks]** a step where the attempt fails;
**[Identification]** a chosen dictionary, not a derivation.

## 1. Goal and conventions

Use \(G = c = \hbar = 1\) where convenient, areal radius \(R\), and
Schwarzschild radius \(r_s = 2GM\). Let \(0 \le \Phi \le 1\) be the model's
chain-overlap density (COD) with the chosen profile of
`lean_proofs/DynamicCODScale.lean`:

\[
\ell_P(\Phi) = \ell_{P0}\sqrt{1-\Phi^2}.
\]

**[Assumed]** The profile itself is a model choice, not derived from the
Omega axioms (ledger row `lp-phi-profile`). On the Schwarzschild exterior the
areal-gauge lapse obeys

\[
N^2(R) = 1 - \frac{r_s}{R}.
\]

**[Algebra]** The target dictionary \(\Phi(R)^2 = r_s/R\) is equivalent on
the physical range to

\[
\left(\frac{\ell_P(\Phi)}{\ell_{P0}}\right)^2
= 1-\Phi^2
= 1-\frac{r_s}{R}
= N^2(R).
\]

So the target is exactly the statement that the COD Planck length equals the
Schwarzschild lapse times the vacuum baseline. That observation already
locates the burden: the shell-capacity argument must produce this lapse
matching, not just a dimensionless ratio.

## 2. Shell-capacity inputs

**[Assumed]** Take the spherical shell at areal radius \(R\) to have an
area-law entanglement capacity

\[
S_{\rm shell}(R;\Phi) = c\, \frac{4\pi R^2}{\ell_P(\Phi)^2},
\]

with an order-one constant \(c\) (\(c = 1/4\) for the Bekenstein-Hawking
normalisation \(S = A/(4G)\) in Planck units, \(c = 1\) if only the stated
scaling \(S \sim 4\pi r^2\) is kept). Ratios below do not depend on \(c\).

Additional assumptions needed to use this expression:

- **[Assumed]** the local ultraviolet cutoff in the area law is
  \(\ell_P(\Phi)\), not the vacuum baseline \(\ell_{P0}\);
- **[Assumed]** the black-hole horizon entropy is compared using the
  baseline cutoff,
  \[
  S_{\rm BH} = c\,\frac{4\pi r_s^2}{\ell_{P0}^2},
  \]
  because the COD profile gives \(\ell_P(1) = 0\);
- **[Assumed]** a static spherical exterior in areal gauge, so
  \(N^2(R) = 1-r_s/R\) can be imposed.

None of these three assumptions is derived from Q-region data.

## 3. Four ways to impose self-consistency

### 3.1 Equate full shell capacity to horizon entropy

**[Algebra]** Setting \(S_{\rm shell}(R;\Phi) = S_{\rm BH}\) gives

\[
\frac{R^2}{\ell_{P0}^2(1-\Phi^2)}
= \frac{r_s^2}{\ell_{P0}^2}
\;\Longrightarrow\;
1-\Phi^2 = \frac{R^2}{r_s^2}
\;\Longrightarrow\;
\Phi^2 = 1 - \frac{R^2}{r_s^2}.
\]

**[Breaks]** On the exterior \(R \ge r_s\) the right side is non-positive,
so there is no real \(\Phi \in [0,1]\). At \(R = r_s\) it gives \(\Phi = 0\),
the opposite endpoint from the Lean convention. The dependence is
quadratic in \(r_s/R\), not linear. This attempt fails on range, endpoint
and functional form.

### 3.2 Define the overlap squared as the capacity ratio

**[Algebra]** If \(\Phi^2 := S_{\rm BH}/S_{\rm shell}(R)\), then:

- with the vacuum cutoff in both entropies,
  \[
  \Phi^2 = \frac{r_s^2}{R^2},
  \qquad\text{i.e.}\qquad
  \Phi = \frac{r_s}{R}.
  \]
  This gives the right endpoints but the wrong power: the result is
  \(\Phi = r_s/R\), not \(\Phi^2 = r_s/R\).
- with the local cutoff in \(S_{\rm shell}\) and the baseline cutoff in
  \(S_{\rm BH}\),
  \[
  \Phi^2 = \frac{r_s^2}{R^2}(1-\Phi^2)
  \;\Longrightarrow\;
  \Phi^2 = \frac{r_s^2}{R^2 + r_s^2}.
  \]
  At \(R = r_s\) this gives \(\Phi^2 = 1/2\), not \(1\), and at large \(R\)
  it decays as \(r_s^2/R^2\). It misses the horizon endpoint and the power.

**[Breaks]** A pure area-law ratio is quadratic in the areas. It can
produce \(r_s/R\) only as \(\Phi\), not as \(\Phi^2\). Nothing in the
capacity statement selects the squared assignment or fixes the cutoff.

### 3.3 Include the gravitational redshift

**[Algebra]** The capacity measured at infinity is
\(S_\infty(R) = N(R) S_{\rm shell}(R)\). If the target dictionary is assumed,
\(1-\Phi^2 = N^2\), then

\[
S_\infty(R)
= N \cdot \frac{c\,4\pi R^2}{\ell_{P0}^2 N^2}
= \frac{c\,4\pi R^2}{\ell_{P0}^2 N}.
\]

Equating this to \(S_{\rm BH}\) gives

\[
\frac{R^2}{r_s^2 N} = 1
\;\Longrightarrow\;
N = \frac{R^2}{r_s^2},
\]

which is impossible on the exterior: \(N < 1\) while \(R^2/r_s^2 \ge 1\)
for \(R > r_s\), and at \(R = r_s\) the two sides are \(0\) and \(1\).
The target dictionary makes the local area-law capacity diverge as
\(1/N^2\) at the horizon while the horizon entropy is finite.

**[Breaks]** A redshifted finite capacity cannot be matched to a finite
horizon entropy under the target dictionary. For comparison, matching
\(S_\infty(R)\) to the baseline area law \(c\,4\pi R^2/\ell_{P0}^2\) instead
gives \(1-\Phi^2 = N\), i.e.
\(\Phi^2 = 1-\sqrt{1-r_s/R}\), which shares the endpoints but is not the
target function.

### 3.4 Use a capacity linear in R, or match the lapse directly

**[Identification]** Two routes reach the target expression, but neither is
a derivation from \(S \sim 4\pi R^2\):

- The Bekenstein bound for a region of radius \(R\) and mass \(M\) is
  \(S_{\rm bound} \sim M R \propto r_s R\), linear in \(R\). Then
  \(S_{\rm BH}/S_{\rm bound}(R) = r_s/R\). Identifying \(\Phi^2\) with that
  ratio gives the target, but this replaces the stated area-law input by a
  linear-in-\(R\) capacity and still chooses the squared assignment.
- Equivalently, the incremental capacity
  \(dS_{\rm shell}/dR \propto R/\ell_{P0}^2\) has the ratio
  \([dS/dR](r_s)/[dS/dR](R) = r_s/R\). One must still *define*
  \(\Phi^2\) to be that ratio.
- Directly assuming \(\ell_P(\Phi)/\ell_{P0} = N(R)\) gives
  \(\Phi^2 = r_s/R\) immediately. The shell capacity is not used. This is
  the coordinate-dependent lapse-conformal identity already noted in
  `Omega_Theory_v4.0_Radial_Metric.md` §5.

## 4. Where it breaks exactly

The attempt fails at three distinct points:

1. **Power counting.** The area law \(S \sim R^2/\ell_P^2\) supplies
   \(R^2\) scaling. Ratios of areas are quadratic in \(r_s/R\); the target
   is linear in \(r_s/R\). No algebraic rearrangement of a pure area law
   gives \(\Phi^2 = r_s/R\) without either taking a square root (which
   fixes \(\Phi\), not \(\Phi^2\)) or using a capacity linear in \(R\).
2. **Horizon and range.** Under both the canonical profile and the target,
   \(\ell_P(\Phi) \to 0\) at \(R \to r_s\), so the local area-law capacity
   diverges at the horizon while \(S_{\rm BH}\) is finite. Direct matching
   gives \(\Phi = 0\) at the horizon and nonreal values on the exterior.
   The interior \(R < r_s\) gives \(\Phi^2 > 1\), outside the physical range.
3. **Missing microscopic map.** There is no Q-region construction of
   \(\Phi(R)\) (ledger `phi-functional`), no derivation that \(\Phi\) labels
   the lapse or areal radius (`macroscopic-metric`), and no derivation of
   the profile \(\ell_P(\Phi)\), the shell area law, or the cutoff and
   redshift assignments. Even a capacity ratio that yielded \(r_s/R\)
   would only fix a number; identifying that number with \(\Phi^2\) remains
   a chosen dictionary.

## 5. What would close the attempt

A closed derivation would need all of the following:

- a specified Q-region shell state and a derived continuum/areal placement
  of its entanglement entropy, fixing the cutoff convention;
- a derived map from shell capacity to \(\Phi\), not an assigned ratio;
- an independent derivation of \(\ell_P(\Phi)\), not the chosen
  \(\sqrt{1-\Phi^2}\) profile;
- a check that the horizon entropy stays finite at \(\Phi = 1\) and that the
  exterior solution stays in \(0 \le \Phi \le 1\);
- a separation from the matter-scalar and metric-label roles of \(\Phi\)
  so that no quantity is double-counted.

Until then \(\Phi(r)^2 = r_s/r\) is a candidate dictionary. It is not
derived here, and no physical interpretation or empirical validation is
claimed.

## 6. Ledger consequence

`docs/theory_ledger.json` gains one open row, `phi-r-dictionary`
(status `undetermined`), pointing to this note. Because the attempt adds a
recorded gap rather than closing one, the visible diff raises
`ratchet.max_open` from 14 to 15 and states that reason. No carried
`law_*` field and no Lean statement changes.
