import numpy as np
import matplotlib.pyplot as plt


def jacobi(A, b, eps, max_iter, x0=None):
    d = A.diagonal()
    s = abs(A).sum(1) - abs(d)
    print("Строка, диагональ, остальные, строгое преобладание")
    for i, v in enumerate(d):
        print(i + 1, abs(v), s[i], abs(v) > s[i])
    if (d == 0).any():
        raise ValueError("Ноль на диагонали")
    B = np.eye(len(b)) - A / d[:, None]
    print("Спектральный радиус", max(abs(np.linalg.eigvals(B))))
    x = np.zeros(len(b)) if x0 is None else x0.copy()
    log = []
    for k in range(1, max_iter + 1):
        y = B @ x + b / d
        r = max(abs(A @ y - b))
        step = max(abs(y - x))
        log.append((k, r, step))
        x = y
        if r > 1e150:
            return x, np.array(log), "расходится, остановка до переполнения"
        if max(r, step) < eps:
            return x, np.array(log), "сошёлся"
    return x, np.array(log), "лимит"


def plot(ax, h, name):
    np.savetxt(
        name + ".csv",
        h,
        delimiter=",",
        header="iteration,residual,step",
        fmt=["%d", "%.12g", "%.12g"],
    )
    ax.semilogy(h[:, 0], h[:, 1], label="Невязка")
    ax.semilogy(h[:, 0], h[:, 2], "--", label="Шаг")
    ax.set_xlabel("Итерация")
    ax.legend()
    ax.grid(alpha=0.2)


for n in (20, 50):
    t = np.arange(1, n + 1) / (n + 1)
    exact = t * (1 - t) / 2
    L = np.eye(n, k=1)
    A = (2 * np.eye(n) - L - L.T) * (n + 1) ** 2
    x, h, status = jacobi(A, np.ones(n), 1e-8, 30000)
    print("Сетка", n, len(h), status, max(abs(x - exact)))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.plot(t, exact, label="Точное")
    a.plot(t, x, "o", ms=3, label="Якоби")
    a.set_xlabel("x")
    a.set_ylabel("u")
    a.legend()
    plot(b, h, "grid" + str(n))
    fig.tight_layout()
    fig.savefig(f"grid{n}.png", dpi=150)

A = np.array([[1, 2, -3, 1], [4, -1, 1, 2], [2, 3, 1, -1], [1, -2, 3, 5]], float)
b = np.array([5, 0, 10, 3])
p = [1, 0, 3, 2]
for name, order, start in [
    ("original", np.arange(4), np.zeros(4)),
    ("swapped", p, np.zeros(4)),
    ("ones", p, np.ones(4)),
    ("random", p, np.random.default_rng(0).normal(size=4)),
]:
    x, h, status = jacobi(A[order], b[order], 1e-10, 500, start)
    print("Старт", name, len(h), status, h[-1, 1], x)
    fig, ax = plt.subplots()
    plot(ax, h, name)
    fig.tight_layout()
    fig.savefig(name + ".png", dpi=140)
print("Контрольное решение", np.linalg.solve(A, b))

from itertools import permutations


def radius(order):
    M = A[list(order)]
    return max(abs(np.linalg.eigvals(np.eye(4) - M / M.diagonal()[:, None])))


best = min(permutations(range(4)), key=radius)
print("Минимальный радиус по 24 перестановкам", radius(best), np.array(best) + 1)
if radius(best) < 1:
    x, h, status = jacobi(A[list(best)], b[list(best)], 1e-10, 500)
    print("Лучший порядок", status, len(h), x)
