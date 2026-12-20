import numpy as np
import matplotlib.pyplot as plt
import math, time, sys


def stats(a):
    s = q = 0.0
    for x in a:
        s += x
        q += x * x
    mu = s / len(a)
    return mu, math.sqrt(q / len(a) - mu * mu)


def clip(a):
    out = []
    for x in a:
        if x < 0:
            x = 0
        elif x > 1:
            x = 1
        out.append(x)
    return out


def rows(m):
    result = []
    for row in m:
        s = 0.0
        for x in row:
            s += x
        result.append(s)
    return result


def center(m):
    out = np.empty_like(m)
    for j in range(m.shape[1]):
        avg = sum(m[:, j]) / len(m)
        for i in range(len(m)):
            out[i, j] = m[i, j] - avg
    return out


def largest(a):
    k = 0
    for i, v in enumerate(a):
        if v > a[k]:
            k = i
    return a[k], k


def rectify(a):
    for i, x in enumerate(a):
        if x < 0:
            a[i] = -x
    return a


def total(a):
    s = 0.0
    for x in a:
        s += x
    return s


def measure(fn, a):
    best = float("inf")
    for _ in range(3):
        b = a.copy()
        start = time.perf_counter()
        v = fn(b)
        elapsed = time.perf_counter() - start
        best = min(best, elapsed)
        result = v
        del v
    return result, best


rng = np.random.default_rng(42)
a = rng.normal(size=10**6)
m = a.reshape(-1, 10)
pairs = [
    (total, np.sum),
    (stats, lambda a: (a.mean(), a.std())),
    (lambda a: [math.sin(x) + x * x for x in a], lambda a: np.sin(a) + a**2),
    (clip, lambda a: np.clip(a, 0, 1)),
    (rows, lambda m: m.sum(axis=1)),
    (center, lambda m: m - m.mean(axis=0)),
    (largest, lambda a: (a.max(), a.argmax())),
    (lambda a: [x for x in a if x > 0], lambda a: a[a > 0]),
    (rectify, lambda a: np.abs(a, out=a)),
    (lambda a: [x for x in a if -1 < x < 1], lambda a: a[(a > -1) & (a < 1)]),
]
print("№, цикл мс, NumPy мс, ускорение")
for i, (slow, fast) in enumerate(pairs, 1):
    data = m if i in (5, 6) else a
    u, t = measure(slow, data)
    v, s = measure(fast, data)
    assert np.allclose(u, v)
    print(i, round(t * 1000, 2), round(s * 1000, 2), round(t / s, 2))
    if i == 8:
        print(
            "Байты списка с элементами и массива",
            sys.getsizeof(u) + sum(map(sys.getsizeof, u)),
            v.nbytes,
        )


def loop_version(mat):
    maxima = []
    indices = []
    for col in mat.T:
        value, index = largest(col)
        maxima.append(value)
        indices.append(index)
    return rows(mat), maxima, indices


def numpy_version(mat):
    return mat.sum(1), mat.max(0), mat.argmax(0)


m = np.random.default_rng(42).normal(size=(200000, 5))
r, t = measure(loop_version, m)
v, s = measure(numpy_version, m)
print("Дополнение, мс и ускорение", 1000 * t, 1000 * s, t / s)
print(
    "Совпадение сумм, максимумов и индексов",
    np.allclose(r[0], v[0]),
    np.array_equal(r[1], v[1]),
    np.array_equal(r[2], v[2]),
)
print(v[1], v[2])
