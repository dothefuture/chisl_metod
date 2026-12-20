import numpy as np
import matplotlib.pyplot as plt


def bisection(f, a, b, eps=1e-10, max_iter=200):
    if f(a) * f(b) > 0:
        raise ValueError("Нет смены знака")
    history = []
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        history.append((k, a, b, c, f(c), b - a))
        if f(c) == 0:
            return c, history
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
        if b - a <= eps:
            return (a + b) / 2, history
    raise RuntimeError("Лимит итераций")


f = lambda x: x**3 - 2 * x - 5
print("1. f(2), f(3)", f(2), f(3))
x, h = bisection(f, 2, 3, 1e-6)
print("k a b c f(c) b-a до деления")
for row in h:
    print(*row)
print("После делений", len(h), h[-1][-1] / 2, x, f(x))
if abs(f(x)) >= 1e-6:
    x, h = bisection(f, 2, 3, 1e-7)
    print("Уточнение для невязки", len(h), x, f(x))
g = lambda x: x**3 - 4 * x
print("2. x, g(x)")
for z in np.arange(-3, 3.1, 0.5):
    print(z, g(z))
print("Интервал, корень, эталон, ошибка, шаги")
for r in [-2, 0, 2]:
    a, b = r - 0.5, r + 0.5
    x, h = bisection(g, a, b, 1e-8)
    print(a, b, x, r, abs(x - r), len(h))
print("Без локализации", bisection(g, -3, 3, 1e-8))
f = lambda x: np.exp(x) - 3 * x
print("3. f(0),f(1)", f(0), f(1))
epsilons = 10.0 ** (-np.arange(2, 11, 2))
steps = []
print("eps, n, длина, невязка, теория")
for e in epsilons:
    x, h = bisection(f, 0, 1, e)
    steps.append(len(h))
    print(e, len(h), h[-1][-1] / 2, abs(f(x)), int(np.ceil(np.log2(1 / e))))
plt.semilogx(epsilons, steps, "o-")
plt.xlabel("Допуск")
plt.ylabel("Деления")
plt.grid()
plt.tight_layout()
plt.savefig("steps.png", dpi=150)
