"""Срезы, маски и агрегирование данных по столбцам."""
import numpy as np

a = np.arange(24).reshape(6, 4)
print(a.shape, a.ndim, a.size, a.dtype)
print("Последние две строки", a[-2:])
print("Чётные значения", a[a % 2 == 0])
print("Суммы строк", a.sum(axis=1))
centered = a - a.mean(axis=0)
print("Центрированная матрица", centered)
assert np.allclose(centered.mean(axis=0), 0)
assert a.sum() == sum(range(24))
