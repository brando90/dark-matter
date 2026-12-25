"""Symbolic verification of Theorems 1, 2, and 3 using SymPy (continuous real exponents alpha, gamma, eta > 0)."""
from __future__ import annotations

import sympy as sp


def verify_theorem_1() -> None:
    """Theorem 1: Spurious dark matter from embedding counting N_c = N_0 + c*kappa*N_0^(1-eta)."""
    A, alpha, c, kappa, eta, N0 = sp.symbols("A alpha c kappa eta N0", positive=True, real=True)

    # Solve (1 - z) + y * (1 - z)^(1 - eta) = 1 for z in powers of y = c*kappa*Nc^(-eta):
    y = sp.Symbol("y", positive=True, real=True)
    c1, c2, c3 = sp.symbols("c1 c2 c3", real=True)
    z = c1 * y + c2 * y**2 + c3 * y**3
    eq_series = sp.series((1 - z) + y * (1 - z) ** (1 - eta) - 1, y, 0, 4).removeO()
    poly_y = sp.Poly(eq_series, y)
    sol = sp.solve([poly_y.nth(1), poly_y.nth(2), poly_y.nth(3)], (c1, c2, c3), dict=True)[0]
    z_sol = z.subs(sol)
    assert sp.simplify(sol[c1] - 1) == 0
    assert sp.simplify(sol[c2] - (eta - 1)) == 0

    # Expand (1 - z)^(-alpha) in powers of y:
    # L(N0(Nc)) = E + A*Nc^(-alpha) + alpha*A*c*kappa*Nc^(-(alpha+eta))
    #             + (alpha*(alpha + 2*eta - 1)/2)*A*(c*kappa)^2*Nc^(-(alpha+2*eta)) + O(Nc^(-(alpha+3*eta)))
    L_ratio = sp.series((1 - z_sol) ** (-alpha), y, 0, 3).removeO()
    p_L = sp.Poly(sp.expand(L_ratio), y)
    assert p_L.nth(0) == 1
    assert sp.simplify(p_L.nth(1) - alpha) == 0
    expected_coef2 = alpha * (alpha + 2 * eta - 1) / 2
    assert sp.simplify(p_L.nth(2) - expected_coef2) == 0

    # Global strict positivity for all N0, c > 0 and any real alpha > 0:
    excess = A * (N0 ** (-alpha) - (N0 + c * kappa * N0 ** (1 - eta)) ** (-alpha))
    assert sp.simplify(excess.subs(c, 0)) == 0
    assert sp.simplify(sp.diff(excess, c)).is_positive
    print("THEOREM 1 SYMPY VERIFIED: coef1 = alpha, coef2 = alpha*(alpha+2*eta-1)/2, d(excess)/dc > 0")


def verify_theorem_2() -> None:
    """Theorem 2: Monotonic decay of Delta_V(w), global zero-limit of exact M1(c) ratio,
    and asymptotic width-growing c_eff(N0) ~ N0^(+eta).
    """
    A2, alpha, eta, N0, k1, c, dA, dk = sp.symbols(
        "A2 alpha eta N0 k1 c dA dk", positive=True, real=True
    )

    Delta_true = dA * N0 ** (-alpha)
    assert sp.simplify(sp.diff(Delta_true, N0)).is_negative
    log_slope = sp.simplify(N0 * sp.diff(Delta_true, N0) / Delta_true)
    assert sp.simplify(log_slope + alpha) == 0

    # Exact nonlinear M1(c) normalized gap g(x) = (1 + c*k1*x)^(-alpha) - (1 + c*(k1+dk)*x)^(-alpha)
    # where x = N0^(-eta) > 0: vanishes at BOTH x -> 0+ (N0 -> inf) and x -> +inf (N0 -> 0+),
    # so no constant c can match constant positive dA/A2 across the large-N0 asymptote (or >= 3 widths)!
    x = sp.Symbol("x", positive=True, real=True)
    g_exact = (1 + c * k1 * x) ** (-alpha) - (1 + c * (k1 + dk) * x) ** (-alpha)
    assert sp.limit(g_exact, x, 0, "+") == 0
    assert sp.limit((1 + c * k1 * x) ** (-alpha), x, sp.oo) == 0
    assert sp.limit((1 + c * (k1 + dk) * x) ** (-alpha), x, sp.oo) == 0

    # Leading-order large-N0 asymptotic expansion (x -> 0+):
    lead_m1 = sp.simplify(sp.series(A2 * g_exact, x, 0, 2).removeO() / x)
    assert sp.simplify(lead_m1 - alpha * A2 * c * dk) == 0

    c_eff = sp.solve(sp.Eq(alpha * A2 * c * dk * N0 ** (-(alpha + eta)), dA * N0 ** (-alpha)), c)[0]
    expected_c_eff = dA / (alpha * A2 * dk) * N0 ** eta
    assert sp.simplify(c_eff - expected_c_eff) == 0
    assert sp.simplify(sp.diff(c_eff, N0)).is_positive
    print("THEOREM 2 SYMPY VERIFIED: d(Delta_V)/dN0 < 0, exact g(0+)=g(oo)=0, asymptotic c_eff(N0) = (dA/(alpha*A2*dk))*N0^eta")


def verify_theorem_3() -> None:
    """Theorem 3: Overtraining-gradient sign inversion under D(w) = r*(N0 + k_ref*N0^(1-eta))."""
    G, gamma, r, k_ref, eta, N0 = sp.symbols(
        "G gamma r k_ref eta N0", positive=True, real=True
    )
    D_over_N0 = r * (1 + k_ref * N0 ** (-eta))
    assert sp.simplify(sp.diff(D_over_N0, N0)).is_negative

    D_w = r * N0 * (1 + k_ref * N0 ** (-eta))
    Delta_ot = G * (D_w ** (-gamma) - (r * N0) ** (-gamma))

    # Explicit algebraic identity bridge: Delta_ot = -G * r^(-gamma) * f1(N0) * f2(N0)
    f1 = N0 ** (-gamma)
    f2 = 1 - (1 + k_ref * N0 ** (-eta)) ** (-gamma)
    assert sp.simplify(sp.expand(sp.expand_power_base(Delta_ot + G * (r ** (-gamma)) * f1 * f2, force=True))) == 0
    assert sp.simplify(f2.subs(k_ref, 0)) == 0
    assert sp.simplify(sp.diff(f2, k_ref)).is_positive  # => f2 > 0 for all k_ref > 0 => Delta_ot < 0 globally
    assert sp.simplify(sp.diff(f1, N0)).is_negative
    assert sp.simplify(sp.diff(f2, N0)).is_negative  # => |Delta_ot| strictly decreasing in N0
    print("THEOREM 3 SYMPY VERIFIED: d(D/N0)/dN0 < 0, Delta_ot = -G*r^(-gamma)*f1*f2 < 0 globally, |Delta_ot| strictly decreasing in N0")


if __name__ == "__main__":
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    print("ALL 3 THEOREMS SYMBOLICALLY VERIFIED IN SYMPY")
