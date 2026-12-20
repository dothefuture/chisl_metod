import numpy as np
import matplotlib.pyplot as plt
import timeit, tracemalloc


def loop(n):
    out = []
    for i in range(n):
        out.append(i * i)
    return out


def comprehension(n):
    return [i * i for i in range(n)]


def mapping(n):
    return list(map(lambda i: i * i, range(n)))


sizes = [50000, 200000, 800000]
x = np.arange(3)
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5))
for i, fn in enumerate([loop, comprehension, mapping]):
    ts = []
    ms = []
    for n in sizes:
        t = min(timeit.repeat(lambda: fn(n), number=1, repeat=5)) * 1000
        tracemalloc.start()
        out = fn(n)
        peak = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
        ts.append(t)
        ms.append(peak)
        print(fn.__name__, n, round(t, 3), "мс", round(peak, 3), "МиБ")
    a.plot(sizes, ts, "o-", label=fn.__name__)
    b.bar(x + (i - 1) * 0.25, ms, 0.25, label=fn.__name__)
a.set(xlabel="N", ylabel="мс")
b.set_ylabel("Пик памяти, МиБ")
b.set_xticks(x, [f"N={v}" for v in sizes])
a.legend()
b.legend()
fig.savefig("hw2_squares.png", dpi=150, bbox_inches="tight")
print(
    "Пик задаёт итоговый список. Включение обходится без явного вызова append. В map есть вызов lambda для каждого числа."
)
