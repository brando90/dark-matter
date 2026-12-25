/-
  Experiment 28: Machine-checked algebraic and order-theoretic structural theorems
  underlying Theorems 1, 2, and 3 in `brando90/dark-matter`.

  Compiled standalone with core Lean 4 (`Init`, zero external dependencies, zero `sorry`).
  Exact continuous real-exponent Taylor expansions are verified in `verify_theorems_sympy.py`.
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
      have hbpos : 0 < b ^ (m' + 1) := Nat.pow_pos (Nat.lt_of_le_of_lt (Nat.zero_le a) hab)
      have h1 : a ^ (m' + 1) * a ≤ a ^ (m' + 1) * b := Nat.mul_le_mul_left _ (Nat.le_of_lt hab)
      have h2 : a ^ (m' + 1) * b < b ^ (m' + 1) * b := Nat.mul_lt_mul_of_pos_right hpow (Nat.lt_of_le_of_lt (Nat.zero_le a) hab)
      have h3 : a ^ (m' + 1) * a < b ^ (m' + 1) * b := Nat.lt_of_le_of_lt h1 h2
      simpa [Nat.pow_succ] using h3

/--
  Theorem 1a (Strict Global Positivity of Spurious Embedding-Count Excess):
  If N0 > 0, c > 0, Nemb > 0, A > 0, and exponent k >= 1, then N_c = N0 + c * Nemb > N0,
  so in cleared denominators A * N_c^k > A * N0^k (equivalently A / N0^k - A / N_c^k > 0).
-/
theorem theorem1_spurious_excess_pos
    (A N0 c Nemb k : Nat)
    (hA : 0 < A) (hc : 0 < c) (hE : 0 < Nemb) (hk : 0 < k) :
    A * N0 ^ k < A * (N0 + c * Nemb) ^ k := by
  have hce : 0 < c * Nemb := Nat.mul_pos hc hE
  have hlt : N0 < N0 + c * Nemb := Nat.lt_add_of_pos_right hce
  have hpow : N0 ^ k < (N0 + c * Nemb) ^ k := pow_lt_pow_left_pos hlt hk
  exact Nat.mul_lt_mul_of_pos_left hpow hA

/--
  Theorem 1b (Exact Linear-in-c Leading Binomial Lower Bound):
  For any N0, d : Nat and k >= 1, (N0 + d)^k >= N0^k + k * d * N0^(k - 1),
  establishing that the leading spurious term is strictly positive and scales linearly in d = c * Nemb.
-/
theorem theorem1_binomial_linear_lower_bound (N0 d : Nat) :
    ∀ k : Nat, 0 < k → N0 ^ k + k * d * N0 ^ (k - 1) ≤ (N0 + d) ^ k := by
  intro k hk
  induction k with
  | zero => cases hk
  | succ m ih =>
    cases m with
    | zero =>
      simp
    | succ m' =>
      have hm : 0 < m' + 1 := Nat.succ_pos m'
      have hih := ih hm
      have hstep : (N0 ^ (m' + 1) + (m' + 1) * d * N0 ^ m') * (N0 + d) ≤ (N0 + d) ^ (m' + 1) * (N0 + d) :=
        Nat.mul_le_mul_right (N0 + d) hih
      have hleft :
          N0 ^ (m' + 2) + (m' + 2) * d * N0 ^ (m' + 1)
          ≤ (N0 ^ (m' + 1) + (m' + 1) * d * N0 ^ m') * (N0 + d) := by
        have hexp :
            (N0 ^ (m' + 1) + (m' + 1) * d * N0 ^ m') * (N0 + d)
            = N0 ^ (m' + 2) + (m' + 2) * d * N0 ^ (m' + 1) + (m' + 1) * d * N0 ^ m' * d := by
          simp only [Nat.pow_succ, Nat.add_mul, Nat.mul_add, Nat.succ_mul, Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
          omega
        rw [hexp]
        exact Nat.le_add_right _ _
      have hfinal : N0 ^ (m' + 2) + (m' + 2) * d * N0 ^ (m' + 1) ≤ (N0 + d) ^ (m' + 1) * (N0 + d) :=
        Nat.le_trans hleft hstep
      simpa [Nat.pow_succ] using hfinal

/--
  Theorem 2a (Strict Monotonic Decay of Cross-Vocabulary Gap):
  Given A1 > A2 and 0 < Na < Nb with exponent k >= 1, the cross-vocabulary gap
  Delta_V(N) = (A1 - A2) / N^k strictly decreases from Na to Nb (cleared denominators:
  (A1 - A2) * Na^k < (A1 - A2) * Nb^k).
-/
theorem theorem2_delta_v_strict_decay
    (A1 A2 Na Nb k : Nat)
    (hA : A2 < A1) (hN : Na < Nb) (hk : 0 < k) :
    (A1 - A2) * Na ^ k < (A1 - A2) * Nb ^ k := by
  have hdA : 0 < A1 - A2 := Nat.sub_pos_of_lt hA
  have hpow : Na ^ k < Nb ^ k := pow_lt_pow_left_pos hN hk
  exact Nat.mul_lt_mul_of_pos_left hpow hdA

/--
  Theorem 2b (Impossibility of Constant c Across Two Widths When eta > 0):
  If effective weights c_a, c_b > 0 satisfy c_a / Na^eta = c_b / Nb^eta (cleared denominators:
  c_a * Nb^eta = c_b * Na^eta) with Na < Nb and eta >= 1, then c_a < c_b strictly,
  so no single constant c can match both widths.
-/
theorem theorem2_no_constant_c
    (ca cb Na Nb eta : Nat)
    (hca : 0 < ca) (hN : Na < Nb) (heta : 0 < eta)
    (heq : ca * Nb ^ eta = cb * Na ^ eta) :
    ca < cb := by
  have hpow : Na ^ eta < Nb ^ eta := pow_lt_pow_left_pos hN heta
  have hlt : ca * Na ^ eta < ca * Nb ^ eta := Nat.mul_lt_mul_of_pos_left hpow hca
  rw [heq] at hlt
  exact Nat.lt_of_mul_lt_mul_right hlt

/--
  Theorem 3a (Strict Decay of Effective Overtraining Ratio D(w)/N0(w)):
  When D(w) = r * (N0(w) + E(w)) with r > 0 and embedding fraction E_a / N_a > E_b / N_b
  (cleared denominators: E_a * N_b > E_b * N_a), we have D_a / N_a > D_b / N_b
  (cleared denominators: D_a * N_b > D_b * N_a).
-/
theorem theorem3_overtraining_ratio_strict_decay
    (r Na Nb Ea Eb : Nat)
    (hr : 0 < r) (hfrac : Eb * Na < Ea * Nb) :
    r * (Nb + Eb) * Na < r * (Na + Ea) * Nb := by
  have h1 : (Nb + Eb) * Na < (Na + Ea) * Nb := by
    have hmul : Nb * Na = Na * Nb := Nat.mul_comm Nb Na
    rw [Nat.add_mul, Nat.add_mul, hmul]
    exact Nat.add_lt_add_left hfrac (Na * Nb)
  have h2 : r * ((Nb + Eb) * Na) < r * ((Na + Ea) * Nb) :=
    Nat.mul_lt_mul_of_pos_left h1 hr
  simpa [Nat.mul_assoc] using h2

/--
  Theorem 3b (Strict Negative Residual Shift Relative to Matched D/N0 = r Asymptote):
  When D = r * (N0 + E) with r > 0, E > 0, G > 0, and gamma >= 1, we have D > r * N0,
  hence G * (r * N0)^gamma < G * D^gamma (equivalently G / D^gamma < G / (r * N0)^gamma,
  so L_obs - L_asymp < 0 strictly at every finite width).
-/
theorem theorem3_negative_overtraining_shift
    (G r N0 E gamma : Nat)
    (hG : 0 < G) (hr : 0 < r) (hE : 0 < E) (hg : 0 < gamma) :
    G * (r * N0) ^ gamma < G * (r * (N0 + E)) ^ gamma := by
  have hrE : 0 < r * E := Nat.mul_pos hr hE
  have hD : r * N0 < r * (N0 + E) := by
    rw [Nat.mul_add]
    exact Nat.lt_add_of_pos_right hrE
  have hpow : (r * N0) ^ gamma < (r * (N0 + E)) ^ gamma := pow_lt_pow_left_pos hD hg
  exact Nat.mul_lt_mul_of_pos_left hpow hG

end DarkMatterTheorems
