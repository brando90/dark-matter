/-
  Experiment 28: Elementary integer-exponent order-theoretic lemmas checked in core Lean 4
  (anonymous supplement; compiled standalone with `Init`, zero external dependencies, zero `sorry`).

  Scope note (explicit): these lemmas verify cleared-denominator strict monotonicity over `Nat`
  with integer exponents `k > 0` and explicit positivity preconditions (`0 < N0`, `0 < Na`, `0 < Nb`).
  Continuous real-exponent (`alpha, gamma, eta in (0, 1)`) Taylor expansions, global concavity,
  exact nonlinear hump-shaped M1(c) limits, and derivatives are verified symbolically in
  `verify_theorems_sympy.py`.
-/

namespace DarkMatterTheorems

/-- Strict monotonicity of positive integer powers on positive naturals. -/
theorem pow_lt_pow_left_pos {a b k : Nat} (hab : a < b) (hk : 0 < k) :
    a ^ k < b ^ k := by
  induction k with
  | zero => cases hk
  | succ m ih =>
    cases m with
    | zero => simpa using hab
    | succ m' =>
      have hm : 0 < m' + 1 := Nat.succ_pos m'
      have hpow : a ^ (m' + 1) < b ^ (m' + 1) := ih hm
      have h1 : a ^ (m' + 1) * a ≤ a ^ (m' + 1) * b := Nat.mul_le_mul_left _ (Nat.le_of_lt hab)
      have h2 : a ^ (m' + 1) * b < b ^ (m' + 1) * b := Nat.mul_lt_mul_of_pos_right hpow (Nat.lt_of_le_of_lt (Nat.zero_le a) hab)
      have h3 : a ^ (m' + 1) * a < b ^ (m' + 1) * b := Nat.lt_of_le_of_lt h1 h2
      simpa [Nat.pow_succ] using h3

/--
  Lemma 1 (Strict Positivity of Spurious Embedding-Count Excess, Cleared Denominators):
  For positive A, N0, c, Nemb and integer exponent k > 0, N_c = N0 + c * Nemb > N0 > 0,
  so A * N0^k < A * (N0 + c * Nemb)^k.
-/
theorem theorem1_spurious_excess_pos
    (A N0 c Nemb k : Nat)
    (hA : 0 < A) (_hN0 : 0 < N0) (hc : 0 < c) (hE : 0 < Nemb) (hk : 0 < k) :
    A * N0 ^ k < A * (N0 + c * Nemb) ^ k := by
  have hce : 0 < c * Nemb := Nat.mul_pos hc hE
  have hlt : N0 < N0 + c * Nemb := Nat.lt_add_of_pos_right hce
  have hpow : N0 ^ k < (N0 + c * Nemb) ^ k := pow_lt_pow_left_pos hlt hk
  exact Nat.mul_lt_mul_of_pos_left hpow hA

/--
  Lemma 2 (Strict Monotonic Decay of Cross-Vocabulary Gap, Cleared Denominators):
  For A1 > A2, 0 < Na < Nb, and integer exponent k > 0,
  (A1 - A2) * Na^k < (A1 - A2) * Nb^k.
-/
theorem theorem2_delta_v_strict_decay
    (A1 A2 Na Nb k : Nat)
    (hA : A2 < A1) (_hNa : 0 < Na) (hN : Na < Nb) (hk : 0 < k) :
    (A1 - A2) * Na ^ k < (A1 - A2) * Nb ^ k := by
  have hdA : 0 < A1 - A2 := Nat.sub_pos_of_lt hA
  have hpow : Na ^ k < Nb ^ k := pow_lt_pow_left_pos hN hk
  exact Nat.mul_lt_mul_of_pos_left hpow hdA

/--
  Lemma 3 (Strict Growth of Asymptotic Leading-Order c_eff Across Two Scales):
  Given positive ca, cb, Na < Nb, and eta > 0 satisfying the asymptotic proportionality
  ca * Nb^eta = cb * Na^eta, we have ca < cb strictly.
-/
theorem theorem2_asymptotic_c_eff_grows
    (ca cb Na Nb eta : Nat)
    (hca : 0 < ca) (_hNa : 0 < Na) (hN : Na < Nb) (heta : 0 < eta)
    (heq : ca * Nb ^ eta = cb * Na ^ eta) :
    ca < cb := by
  have hpow : Na ^ eta < Nb ^ eta := pow_lt_pow_left_pos hN heta
  have hlt : ca * Na ^ eta < ca * Nb ^ eta := Nat.mul_lt_mul_of_pos_left hpow hca
  rw [heq] at hlt
  exact Nat.lt_of_mul_lt_mul_right hlt

/--
  Lemma 4 (Strict Decay of Overtraining Ratio D(w)/N0(w), Cleared Denominators):
  When D(w) = r * (N0(w) + E(w)) with r, Na, Nb > 0 and decreasing embedding fraction
  Eb * Na < Ea * Nb, we have r * (Nb + Eb) * Na < r * (Na + Ea) * Nb.
-/
theorem theorem3_overtraining_ratio_strict_decay
    (r Na Nb Ea Eb : Nat)
    (hr : 0 < r) (_hNa : 0 < Na) (_hNb : 0 < Nb) (hfrac : Eb * Na < Ea * Nb) :
    r * (Nb + Eb) * Na < r * (Na + Ea) * Nb := by
  have h1 : (Nb + Eb) * Na < (Na + Ea) * Nb := by
    have hmul : Nb * Na = Na * Nb := Nat.mul_comm Nb Na
    rw [Nat.add_mul, Nat.add_mul, hmul]
    exact Nat.add_lt_add_left hfrac (Na * Nb)
  have h2 : r * ((Nb + Eb) * Na) < r * ((Na + Ea) * Nb) :=
    Nat.mul_lt_mul_of_pos_left h1 hr
  simpa [Nat.mul_assoc] using h2

/--
  Lemma 5 (Strict Negative Overtraining Shift at Every Finite Width, Cleared Denominators):
  For G, r, N0, E, gamma > 0, D = r * (N0 + E) > r * N0, so G * (r * N0)^gamma < G * D^gamma.
-/
theorem theorem3_negative_overtraining_shift
    (G r N0 E gamma : Nat)
    (hG : 0 < G) (hr : 0 < r) (_hN0 : 0 < N0) (hE : 0 < E) (hg : 0 < gamma) :
    G * (r * N0) ^ gamma < G * (r * (N0 + E)) ^ gamma := by
  have hrE : 0 < r * E := Nat.mul_pos hr hE
  have hD : r * N0 < r * (N0 + E) := by
    rw [Nat.mul_add]
    exact Nat.lt_add_of_pos_right hrE
  have hpow : (r * N0) ^ gamma < (r * (N0 + E)) ^ gamma := pow_lt_pow_left_pos hD hg
  exact Nat.mul_lt_mul_of_pos_left hpow hG

end DarkMatterTheorems
