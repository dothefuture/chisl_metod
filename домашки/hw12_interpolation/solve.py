import numpy as np
import matplotlib.pyplot as plt


def linear_interp(x, y, t):
    i = np.clip(np.searchsorted(x, t), 1, len(x) - 1)
    return y[i - 1] + (t - x[i - 1]) * (y[i] - y[i - 1]) / (x[i] - x[i - 1])


def lagrange(x, y, t):
    result = 0.0
    for i, value in enumerate(y):
        term = value
        for j in range(len(x)):
            if j != i:
                term = term * (t - x[j]) / (x[i] - x[j])
        result += term
    return result


def compare(title, x, y, points, exact=None):
    y = np.array(y)
    t = np.linspace(x[0], x[-1], 601)
    print(title, "x, эталон, линейная, ошибка, Лагранж, ошибка")
    plt.figure(figsize=(9, 5))
    if exact:
        plt.plot(t, exact(t), "k", lw=3, label="Функция")
    else:
        plt.scatter(
            12, 23.1, color="black", marker="*", s=110, label="Измерение", zorder=6
        )
    errors = []
    for z in points:
        a, b = linear_interp(x, y, z), lagrange(x, y, z)
        assert np.isclose(a, np.interp(z, x, y))
        if exact:
            v = exact(z)
            errors.append([abs(a - v), abs(b - v)])
            print(
                f"{z:6.2f} {v:10.6f} {a:10.6f} {abs(a-v):10.6f} {b:10.6f} {abs(b-v):10.6f}"
            )
        else:
            print(f"Час {z}: линейная {a:.3f}, Лагранж {b:.3f}, разность {a-b:.3f}")
    if errors:
        print("Максимальные ошибки", np.max(errors, axis=0))
    for func, label, style in [
        (linear_interp, "Линейная", "--"),
        (lagrange, "Лагранж", ":"),
    ]:
        (line,) = plt.plot(t, func(x, y, t), style, lw=2, label=label)
        if not exact:
            v = func(x, y, 12)
            err = abs(v - 23.1)
            print(f"{label}: {v:.1f} °C, ошибка {err:.4f} °C или {err/23.1:.2%}")
            plt.scatter(12, v, color=line.get_color(), s=60, zorder=5)
    plt.scatter(x, y, label="Узлы", color="teal", zorder=4)
    plt.title(title)
    plt.xlabel("x" if exact else "Часы")
    plt.ylabel("y" if exact else "°C")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(title[0] + ".png", dpi=150)


compare(
    "1. Экспонента",
    np.arange(0, 3.1, 0.5),
    [1, 1.649, 2.718, 4.482, 7.389, 12.182, 20.086],
    np.arange(0.25, 3, 0.5),
    np.exp,
)
x = np.arange(-2, 2.1, 0.5)
compare("2. Модуль", x, abs(x), [-1.75, -0.75, -0.25, 0.25, 0.75, 1.75], abs)
compare(
    "3. Температура",
    np.delete(np.arange(0, 24, 2), 6),
    [15.2, 14.1, 13.5, 14.8, 17.2, 20.5, 24, 23.2, 20.1, 17.5, 15.8],
    [3, 7, 12, 13, 19],
)
