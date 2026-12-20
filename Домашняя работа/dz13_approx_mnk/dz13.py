"""ДЗ 13. Сравнение моделей на воспроизводимых выборках."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
report = []


def fit(title, matrix, y, sigma=1):
    scale = np.broadcast_to(sigma, y.shape)
    a, b = matrix / scale[:, None], y / scale
    coef = np.linalg.lstsq(a, b, rcond=None)[0]
    np.testing.assert_allclose(coef, np.linalg.solve(a.T @ a, a.T @ b), atol=1e-8)
    pred = matrix @ coef
    residual = y - pred
    score = 1 - residual @ residual / np.sum((y-y.mean())**2)
    report.append(f"{title}  coef={coef.round(4)}  RMSE={np.mean(residual**2)**.5:.4f}  R^2={score:.4f}")
    return coef, pred


def plot(name, x, y, curves, xlabel="x"):
    for errors in (False, True):
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        if errors:
            ax.axhline(0, color="grey")
        else:
            ax.scatter(x, y, color="black", s=14, label="Наблюдения")
        for label, pred in curves.items():
            if errors:
                ax.scatter(x, y-pred, s=15, label=label)
            else:
                ax.plot(x, pred, label=label)
        ax.set(xlabel=xlabel, ylabel="Остаток" if errors else "y")
        ax.legend()
        fig.savefig(folder / (name + ("_residuals" if errors else "") + ".png"))
        plt.close(fig)


x = np.linspace(0, 10, 25)
sigma = np.repeat([.5, 3], [10, 15])
y = 4*x - 1 + np.random.default_rng(3).normal(0, sigma)
a = np.column_stack((np.ones_like(x), x))
lines = {}
for label, scale in [("МНК", 1), ("Взвешенный МНК", sigma)]:
    _, lines[label] = fit(label, a, y, scale)
    report.append(f"RMSE первых 10 точек {np.mean((y[:10]-lines[label][:10])**2)**.5:.4f}")
plot("linear", x, y, lines)

x = np.linspace(-3, 3, 50)
y = x**3 - 2*x**2 + x + 5 + np.random.default_rng(4).normal(0, np.sqrt(2), x.size)
curves = {}
for d in range(1, 6):
    label = f"Степень {d}"
    coef, pred = fit(label, np.vander(x, d+1, increasing=True), y)
    report.append(f"Прогноз при x=4  {np.polynomial.polynomial.polyval(4, coef):.3f}")
    if d % 2:
        curves[label] = pred
plot("poly", x, y, curves)

rng = np.random.default_rng(5)
features = rng.uniform(0, 5, (2, 100)).T
y = features @ [2, 3] + 4 + rng.normal(size=100)
_, pred = fit("Два признака", np.column_stack((np.ones(100), features)), y)
fit("Без константы", features, y)
order = pred.argsort()
plot("multiple", pred[order], y[order], {"Идеальное совпадение": pred[order]}, "Прогноз")
output = "\n".join(report)
print(output)
(folder / "dz13_vyvod.txt").write_text(output, encoding="utf8")

