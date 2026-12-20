import numpy as np
import matplotlib.pyplot as plt
import timeit

sizes = [100, 1000, 10000, 100000]
print("n, list/set/dict в мкс, ускорения set/dict")
rows = []
for n in sizes:
    data = list(range(n))
    row = [
        min(timeit.repeat("-1 in d", globals={"d": d}, number=1000, repeat=5)) * 1000
        for d in (data, set(data), dict.fromkeys(data))
    ]
    rows.append(row)
    print(n, *row, row[0] / row[1], row[0] / row[2])
for label, col in zip(["list", "set", "dict"], zip(*rows)):
    plt.loglog(sizes, col, "o-", label=label)
plt.grid(True, which="both", alpha=0.2)
plt.xlabel("Элементы")
plt.ylabel("мкс / проверка")
plt.legend()
plt.savefig("hw1_search.png", dpi=150, bbox_inches="tight")
print(
    "Для отсутствующего ключа список просматривается целиком. В set и dict хеширование даёт почти постоянное среднее время. При поиске первого элемента списка прохода по остальным не будет."
)
