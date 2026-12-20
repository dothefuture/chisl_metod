import numpy as np
import matplotlib.pyplot as plt


def gauss_solve(A, b, pivot=True):
    M = np.column_stack((A, b)).astype(float)
    n = len(b)
    swaps = 0
    print("Расширенная матрица", M, sep="\n")
    for k in range(n):
        j = k + np.argmax(abs(M[k:, k])) if pivot else k
        if j != k:
            M[[j, k]] = M[[k, j]]
            swaps += 1
            print("Обмен строк", k + 1, j + 1)
        if abs(M[k, k]) < 1e-14:
            raise ValueError("Нулевой ведущий элемент")
        for i in range(k + 1, n):
            factor = M[i, k] / M[k, k]
            M[i, k:] -= factor * M[k, k:]
            print(f"R{i+1} -= {factor:g} R{k+1}", M, sep="\n")
    x = np.zeros(n)
    for i in reversed(range(n)):
        x[i] = (M[i, n] - M[i, i + 1 : n] @ x[i + 1 :]) / M[i, i]
        print("Обратный ход", i + 1, x[i])
    return x, swaps


for name, A, b in [
    ("1", [[2, 4, -2], [1, 3, 1], [3, 5, -3]], [2, 7, 1]),
    ("2A", [[10, 2, 1], [1, 8, 2], [2, 1, 12]], [13, 11, 15]),
    ("2B", [[1, 2, 10], [2, 8, 1], [12, 1, 2]], [13, 11, 15]),
]:
    A = np.array(A)
    d = abs(A.diagonal())
    s = abs(A).sum(1) - d
    print(
        name,
        "диагональ, остальные, строгое преобладание",
        list(zip(d.tolist(), s.tolist(), (d > s).tolist())),
    )
    print(
        "det, rank, cond", np.linalg.det(A), np.linalg.matrix_rank(A), np.linalg.cond(A)
    )
    ref = np.linalg.solve(A, b)
    print("NumPy", ref)
    for mode in [False, True]:
        x, m = gauss_solve(A, b, mode)
        print(
            "pivot, x, совпадение, обмены, ошибка, Ax",
            mode,
            x,
            np.allclose(x, ref),
            m,
            max(abs(x - ref)),
            A @ x,
        )
        assert np.allclose(A @ x, b)
