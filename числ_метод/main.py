def print_augmented(A, b, title=""):
    """Печатает расширенную матрицу [A | b]."""
    if title:
        print(f"\n{title}")
    n = len(A)
    for i in range(n):
        row = "  ".join(f"{A[i][j]:9.4f}" for j in range(n))
        print(f"[ {row} | {b[i]:9.4f} ]")


def gauss_solve(A, b, verbose=True, eps=1e-12, pivoting=True):
    """
    Решает СЛАУ Ax = b методом Гаусса с частичным выбором ведущего элемента.
    Возвращает вектор решения x.
    """
    A = [row[:] for row in A]   # копия, чтобы не портить исходную матрицу
    b = b[:]
    n = len(A)
    if verbose:
        print_augmented(A, b, "Исходная расширенная матрица [A | b]")

    # ── Прямой ход ──────────────────────────────────────────
    for k in range(n):
        # 1. Выбор ведущего элемента: ищем максимум по модулю в столбце k
        pivot = max(range(k, n), key=lambda i: abs(A[i][k])) if pivoting else k
        if abs(A[pivot][k]) < eps:
            raise ValueError("Матрица вырождена или близка к вырожденной")

        # 2. При необходимости меняем строки
        if pivot != k:
            A[k], A[pivot] = A[pivot], A[k]
            b[k], b[pivot] = b[pivot], b[k]
            if verbose:
                print(f"\nШаг {k+1}: меняем строки {k+1} и {pivot+1}")
                print_augmented(A, b)

        # 3. Исключаем элементы под диагональю в столбце k
        for i in range(k + 1, n):
            factor = A[i][k] / A[k][k]
            if abs(factor) < eps:
                continue
            for j in range(k, n):
                A[i][j] -= factor * A[k][j]
            b[i] -= factor * b[k]
            if verbose:
                print(f"\nШаг {k+1}: R{i+1} = R{i+1} − ({factor:.4f}) · R{k+1}")
                print_augmented(A, b)

    # ── Обратный ход ────────────────────────────────────────
    x = [0.0] * n
    if verbose:
        print("\nОбратная подстановка:")
    for i in range(n - 1, -1, -1):
        s = sum(A[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (b[i] - s) / A[i][i]
        if verbose:
            print(f"x{i+1} = ({b[i]:.4f} − {s:.4f}) / {A[i][i]:.4f} = {x[i]:.4f}")
    return x


# ── Пример: система 2×2 ────────────────────────────────────
A = [
    [0.0001, 1],
    [1, 1],
]
b = [1, 2]

x1 = gauss_solve(A, b, verbose=False, pivoting=False)
x2 = gauss_solve(A, b, verbose=False)

print("Без выбора:", x1)
print("С выбором:", x2)

# ── Проверка через NumPy ───────────────────────────────────
import numpy as np

print("Решения близки:", np.allclose(x1, x2))

print("Невязка без выбора:", b - np.dot(A, x1))
print("Невязка с выбором:", b - np.dot(A, x2))

print("В x = (1 - y) / 0.0001 ошибка y усиливается в 10000 раз.")
print("После перестановки x = 2 - y, поэтому ошибка y не усиливается.")