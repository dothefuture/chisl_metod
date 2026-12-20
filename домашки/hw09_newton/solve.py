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


def newton(f, df, x, eps=1e-10, max_iter=80):
    h = []
    for k in range(1, max_iter + 1):
        if df(x) == 0:
            break
        y = x - f(x) / df(x)
        h.append((k, x, f(x), df(x), y - x))
        if abs(f(y)) < eps:
            return y, h
        if len(h) > 1 and y == h[-2][1]:
            break
        x = y
    return None, h


def secant(f, a, b, eps=1e-10, max_iter=80):
    h = []
    for k in range(1, max_iter + 1):
        if f(a) == f(b):
            break
        c = b - f(b) * (b - a) / (f(b) - f(a))
        h.append((k, a, b, c, f(c)))
        if abs(f(c)) < eps:
            return c, h
        a, b = b, c
    return None, h


def report(title, pair):
    x, h = pair
    print(title)
    for row in h:
        print(*row)
    print("Итог", title, x, len(h))


def compare(f, df, a, b):
    print("Знаки", f(a), f(b))
    report("Бисекция", bisection(f, a, b))
    report("Секущие", secant(f, a, b))
    report("Ньютон", newton(f, df, a))


compare(lambda x: x**3 - 2 * x - 5, lambda x: 3 * x * x - 2, 2, 3)
g = lambda x: x**3 - 2 * x + 2
dg = lambda x: 3 * x * x - 2
t = np.linspace(-3, 3, 500)
plt.plot(t, g(t))
plt.axhline(0, color="black")
plt.grid()
plt.xlabel("x")
plt.ylabel("x³ − 2x + 2")
plt.savefig("cubic.png", dpi=150)
report("Ньютон от нуля", newton(g, dg, 0))
compare(g, dg, -2, -1)


def f(x):
    return np.cos(x) - k * x


def df(x):
    return -np.sin(x) - k


k = 0.5
compare(f, df, 0, 2)
for k in [0.5, 1, 2, 5]:
    x, h = newton(f, df, 0)
    print("k, корень, шаги", k, x, len(h))
k = 0.5
ref = bisection(f, 0, 2, 1e-15)[0]
for eps in [1e-4, 1e-8, 1e-12]:
    x, h = newton(f, df, 0, eps)
    print("eps, шаги, ошибка", eps, len(h), abs(x - ref))
