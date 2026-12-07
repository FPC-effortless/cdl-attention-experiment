"""Exact SymPy checks for selected COG GEO FORMAL 003 algebra.

These checks establish the listed symbolic identities and finite-dimensional
examples only. They are not a proof assistant or a proof of the full specification.
"""

import sympy as sp


def check_affine_associativity():
    # Generic symbolic 2x2 matrices. Matrix multiplication is noncommutative
    # even though the scalar entries are commuting SymPy symbols.
    A = sp.Matrix(2, 2, sp.symbols("a11 a12 a21 a22"))
    B = sp.Matrix(2, 2, sp.symbols("b11 b12 b21 b22"))
    C = sp.Matrix(2, 2, sp.symbols("c11 c12 c21 c22"))
    a = sp.Matrix(2, 1, sp.symbols("a1 a2"))
    b = sp.Matrix(2, 1, sp.symbols("b1 b2"))
    c = sp.Matrix(2, 1, sp.symbols("c1 c2"))

    # F_A(x)=A*x+a, etc.; composition is written in outer-to-inner order.
    def compose(outer, inner):
        M1, u1 = outer
        M2, u2 = inner
        return M1 * M2, M1 * u2 + u1

    FA, FB, FC = (A, a), (B, b), (C, c)
    left = compose(compose(FC, FB), FA)
    right = compose(FC, compose(FB, FA))
    assert all(sp.simplify(x) == 0 for x in left[0] - right[0])
    assert all(sp.simplify(x) == 0 for x in left[1] - right[1])
    # This is not an accidentally commutative scalar calculation.
    assert any(sp.simplify(x) != 0 for x in A * B - B * A)
    return "symbolic generic 2x2 affine composition is associative; A and B need not commute"


def check_marginal_collision_and_joint_difference():
    w1, w2 = sp.Rational(1, 2), sp.Rational(1, 4)
    r = sp.symbols("r")  # r is the exact second-step phase e^(i theta_2)
    L = sp.Matrix(2, 2, sp.symbols("l11 l12 l21 l22"))
    v1_A = sp.Matrix([sp.Rational(1, 2), 0])
    v2_A = sp.Matrix([0, sp.Rational(3, 4)])
    v1_B = sp.Matrix([0, sp.Rational(1, 2)])
    v2_B = sp.Matrix([sp.Rational(3, 4), 0])

    def position(v1, v2):
        return (1 - w2) * w1 * v1 + w2 * v2

    p_A, p_B = position(v1_A, v2_A), position(v1_B, v2_B)
    assert p_A == sp.Matrix([sp.Rational(3, 16), sp.Rational(3, 16)])
    assert p_B == p_A
    c2 = 1 - (1 - w1) * (1 - w2)
    assert c2 == sp.Rational(5, 8)
    z2 = (1 - w2) * r * w1 + w2
    assert sp.simplify(z2 - (sp.Rational(3, 8) * r + sp.Rational(1, 4))) == 0

    # The common first write is followed by rotation r and retention 1-w2.
    def joint(v1, v2):
        return (1 - w2) * r * w1 * L * v1 + w2 * L * v2

    delta = joint(v1_A, v2_A) - joint(v1_B, v2_B)
    expected = sp.Rational(3, 16) * (r - 1) * L * sp.Matrix([1, -1])
    assert all(sp.simplify(x) == 0 for x in delta - expected)
    return "exact A/B P and C collision; Z2=3r/8+1/4; J difference=(3/16)(r-1)L(1,-1)"


def check_three_write_normalized_coefficients():
    w1, w2, w3 = sp.symbols("w1 w2 w3")
    alphas = [
        w1 * (1 - w2) * (1 - w3),
        w2 * (1 - w3),
        w3,
    ]
    expected = 1 - (1 - w1) * (1 - w2) * (1 - w3)
    assert sp.factor(sum(alphas) - expected) == 0
    return "three-write retained coefficients telescope to 1-product(1-w_i)"


def check_diagonal_rotation_diagonal_not_diagonal_orthogonal():
    # R45 is orthogonal, but D2 R45 D1 has nonorthogonal rows. Any D R with
    # diagonal D and orthogonal R has diagonal (D R)(D R)^T = D^2.
    s = sp.sqrt(2) / 2
    R45 = sp.Matrix([[s, -s], [s, s]])
    D1 = sp.diag(1, 2)
    D2 = sp.diag(1, 2)
    A = D2 * R45 * D1
    assert R45.T * R45 == sp.eye(2)
    gram = sp.simplify(A * A.T)
    assert gram[0, 1] == -3
    assert gram[1, 0] == -3
    return "D2*R45*D1 has nonorthogonal rows, so it cannot equal diagonal*orthogonal"


def check_rotation_noncommutation():
    # Exact signed-permutation quarter turns, about x and z axes.
    Rx = sp.Matrix([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    Rz = sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert Rx.T * Rx == sp.eye(3)
    assert Rz.T * Rz == sp.eye(3)
    assert Rx * Rz != Rz * Rx
    return "exact orthogonal signed-permutation rotations Rx and Rz do not commute"


def normalized_walsh(n):
    d = 1 << n
    H = sp.zeros(d, d)
    for i in range(d):
        for j in range(d):
            parity = (i & j).bit_count() % 2
            H[i, j] = (-1) ** parity / sp.sqrt(d)
    return H


def check_walsh_orthogonality_and_norm():
    for n in range(0, 4):  # dimensions 1, 2, 4, 8
        H = normalized_walsh(n)
        d = 1 << n
        assert H.T * H == sp.eye(d)
        x = sp.Matrix(sp.symbols(f"x0:{d}"))
        assert sp.expand((H * x).dot(H * x) - x.dot(x)) == 0

    # Frobenius norm invariance for a symbolic 4x4 matrix under H^T B H.
    H4 = normalized_walsh(2)
    B = sp.Matrix(4, 4, sp.symbols("b0:16"))
    M = H4.T * B * H4
    assert sp.expand(sum(x**2 for x in M) - sum(x**2 for x in B)) == 0
    return "normalized Walsh H is orthogonal for d=1,2,4,8; vector 2-norm and matrix Frobenius norm are preserved"


def main():
    checks = [
        check_affine_associativity,
        check_marginal_collision_and_joint_difference,
        check_three_write_normalized_coefficients,
        check_diagonal_rotation_diagonal_not_diagonal_orthogonal,
        check_rotation_noncommutation,
        check_walsh_orthogonality_and_norm,
    ]
    for check in checks:
        print(f"PASS: {check()}")


if __name__ == "__main__":
    main()
