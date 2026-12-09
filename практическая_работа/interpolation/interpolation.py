from bisect import bisect_right
from math import exp, prod
from pathlib import Path

import matplotlib.pyplot as plt


NODES = (0, 1, 2, 3, 4)
VALUES = (1.0, 2.718, 7.389, 20.086, 54.598)
POINTS = (0.5, 1.5, 2.5, 3.5)


def linear(x):
    """Линейная интерполяция на отрезке между соседними узлами."""
    i = min(bisect_right(NODES, x) - 1, len(NODES) - 2)
    fraction = (x - NODES[i]) / (NODES[i + 1] - NODES[i])
    return VALUES[i] + fraction * (VALUES[i + 1] - VALUES[i])


def lagrange(x):
    """Полином Лагранжа по всем пяти узлам."""
    result = 0.0
    for i, xi in enumerate(NODES):
        basis = prod(
            (x - xj) / (xi - xj)
            for j, xj in enumerate(NODES)
            if j != i
        )
        result += VALUES[i] * basis
    return result


def main():
    print(
        f"{'x':>4} {'e^x':>11} {'Линейная':>11} {'Её ошибка':>11}"
        f" {'Лагранж':>11} {'Его ошибка':>11}"
    )
    for x in POINTS:
        exact = exp(x)
        line = linear(x)
        polynomial = lagrange(x)
        print(
            f"{x:4.1f} {exact:11.6f} {line:11.6f} {abs(line - exact):11.6f}"
            f" {polynomial:11.6f} {abs(polynomial - exact):11.6f}"
        )

    grid = [i / 100 for i in range(401)]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.plot(grid, [exp(x) for x in grid], label=r"$e^x$", color="black")
    ax.plot(NODES, VALUES, "--", label="Линейная интерполяция")
    ax.plot(grid, [lagrange(x) for x in grid], "-.", label="Полином Лагранжа")
    ax.scatter(NODES, VALUES, color="black", label="Узлы", zorder=5)
    ax.set(xlabel="x", ylabel="y", title="Интерполяция табличных значений")
    ax.set_xticks(NODES)
    ax.grid(alpha=0.25)
    ax.legend()

    output = Path(__file__).with_suffix(".png")
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"\nГрафик сохранён в {output}")


if __name__ == "__main__":
    main()
