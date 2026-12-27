"""Exact rational checks for the heat-trace, fourth-moment and comparison constants."""

from fractions import Fraction as Q
from math import comb, factorial


def integral_bounds():
    # Odd and even Taylor truncations of exp(-y) bound it for every y >= 0.
    value = Q(1, 2)
    for m in range(43):
        moment = sum(Q(comb(m, j) * 2 ** (m-j) * 3 ** j, m+j+1)
                     for j in range(m+1))
        value += (-1) ** m * moment / (2 * factorial(m))
        if m == 41:
            lower = value
    return lower, value


def coefficient_bounds(x):
    # log x = -2 atanh((1-x)/(1+x)), 0 < x < 1.
    r = (1-x) / (1+x)
    assert 0 < r < 1
    upper = 2 - 4 * sum(r ** j / j for j in range(1, 34, 2))
    return upper - 4 * r ** 35 / (35 * (1-r*r)), upper


def verify_all():
    # 1. Heat-trace derivative bound: M = 26765/14904 < 1.79583
    phi = [Q(0), Q(2, 3), Q(1, 6), Q(1, 3), Q(5, 18), Q(4, 9)]
    beta_ode = [Q(0), Q(1, 2), Q(-1, 2), Q(-1)]
    res = [Q(0)] * 8
    res[1] = Q(1)
    for j, c in enumerate(phi):
        res[j] -= c
        if j >= 1:
            for k, w in enumerate(beta_ode):
                res[j - 1 + k] -= w * j * c
    assert res == [0] * 6 + [Q(20, 9), Q(20, 9)]

    s = Q(1, 6)
    phi_s = sum(c * s**j for j, c in enumerate(phi))
    assert phi_s == Q(8227, 69984)
    middle = Q(1, 2) - 3 * s**2 + 2 * s**3
    assert middle == Q(23, 54)
    M = (1 - 2 * phi_s) / middle
    assert M == Q(26765, 14904)
    assert Q("1.79582") < M < Q("1.79583")

    # 2. Explicit limsup constant at alpha=3/2, beta=1/2: (8*pi/3)*sqrt(M/2) < 7.93846
    def atan_sum(x, last):
        return sum((-1)**j * x**(2 * j + 1) / (2 * j + 1) for j in range(last + 1))

    pi_hi = 16 * atan_sum(Q(1, 5), 6) - 4 * atan_sum(Q(1, 239), 1)
    assert pi_hi < Q(355, 113)
    assert Q(32, 9) * Q(355, 113)**2 * M < Q("7.93846")**2

    # 3. Fourth-moment virial ODE: theta = 31/56 > 0.55357, alpha = 137/81 > 1.69135, beta = 25/81
    mu, lam0, kappa0, theta1, tau0 = Q(1, 6), Q(8, 5), Q(13, 4), Q(319, 500), Q(3, 5)
    assert 6 * (1 - 2 * mu) == 4
    assert 6 * mu**2 == Q(1, 6)
    assert 6 - 12 * mu - lam0 == Q(12, 5)
    assert Q(9, 2) - 6 * (2 * mu - mu**2) - lam0 / 2 - lam0**2 / 4 == Q(92, 75)
    assert lam0**2 / 16 == Q(4, 25)
    assert 2 + kappa0 - tau0 == Q(93, 20)
    assert Q(1, 2) + (1 - tau0) / (4 * kappa0) == Q(69, 130)
    assert tau0**2 / (4 * kappa0) == Q(9, 325)

    gamma0 = Q(4, 25) / Q(69, 130)
    q0 = Q(92, 75) + gamma0 * (theta1 - Q(9, 325))
    assert gamma0 == Q(104, 345) and q0 == Q(20278, 14375)
    assert q0 - Q(93, 20) * gamma0 == Q(128, 14375) > 0

    inv_p = Q(1, 10**5)
    c0_sq = 1 + 8 * inv_p
    delta = 1 - 2 * inv_p - c0_sq / 6
    assert c0_sq == Q("1.00008") and delta == Q("0.8333")

    x = Q(224, 31)
    ratio = (1 + (4 + Q(36, 25) / q0) * c0_sq) / delta
    assert ratio == Q(3052453624, 422441435) < x
    assert (gamma0 / delta) * c0_sq / x < Q(1, 2)
    assert theta1 <= Q(1, 2) + 1 / x

    theta = 4 / x
    alpha = 1 + 1 / (2 - theta)
    beta = (1 - theta) / (2 - theta)
    assert theta == Q(31, 56) and theta > Q("0.55357")
    assert alpha == Q(137, 81) and alpha > Q("1.69135")
    assert beta == Q(25, 81) and alpha + beta == 2

    # 4. Leading error of the coupled Wang--Xie variational coefficient.
    lo, hi = integral_bounds()
    assert Q("0.64750304384844") < lo < hi < Q("0.64750304384845")
    lower, upper = coefficient_bounds(lo)[0], coefficient_bounds(hi)[1]
    assert Q("1.13073643100949") < lower < upper < Q("1.13073643100950")
    print("[OK] 1.13073643100949 < 2(1 + log I) < 1.13073643100950.")
    print(f"[OK] M = {M} < 1.79583; explicit C < 7.93846.")
    print(f"[OK] theta = {theta} > 0.55357; alpha = {alpha} > 1.69135; beta = {beta}.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    verify_all()
