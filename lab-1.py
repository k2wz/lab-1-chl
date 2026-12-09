from math import log
from time import perf_counter
import matplotlib.pyplot as plt

def power_naive(a, y, b):
    value = 1
    for _ in range(y):
        value = value * a % b
    return value


def count_naive(a: int, b: int, c: int) -> int:
    return sum(power_naive(a, y, b) == c for y in range(b))


def count_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in range(b))


def count_iter(a: int, b: int, c: int) -> int:
    total, value = 0, 1
    for _ in range(b):
        total += value == c
        value = value * a % b
    return total


def sparse_y(b):
    return {i * (b - 1) // 499 for i in range(500)}


def count_sp_naive(a: int, b: int, c: int) -> int:
    return sum(power_naive(a, y, b) == c for y in sparse_y(b))


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in sparse_y(b))


def count_sp_iter(a: int, b: int, c: int) -> int:
    ys = sparse_y(b)
    total, value = 0, 1
    for y in range(b):
        if y in ys and value == c:
            total += 1
        value = value * a % b
    return total


def neighbors(a, b, c):
    yield a, b, (c + 1) % b
    for d in (-1, 1):
        yield (a + d) % b, b, c
    for d in (-1, 1):
        new_b = b + d
        if new_b >= 2:
            yield a % new_b, new_b, c % new_b
    yield a, b, (c - 1) % b


def sensitivity(p, q, n, new_n):
    change = max(abs(new - old) / max(abs(old), 1)
                 for old, new in zip(p, q))
    if change == 0:
        return 0
    return abs(new_n - n) / max(n, 1) / change


def kappa(p, count=count_iter):
    n = count(*p)
    return max(sensitivity(p, q, n, count(*q)) for q in neighbors(*p))


def timed(count, a, b, c):
    start = perf_counter()
    result = count(a, b, c)
    return result, perf_counter() - start


def full_experiment():
    print("\n6.1  a b c | naive fastpow iter")
    for a, b, c, expected in [(2, 7, 4, 2), (2, 7, 3, 0), (3, 11, 1, 3), (0, 7, 0, 6), (0, 7, 1, 1)]:
        answers = [f(a, b, c) for f in (count_naive, count_fastpow, count_iter)]
        assert answers == [expected] * 3
        print(a, b, c, "|", *answers)

    print("\n6.2  b | naive fastpow iter (секунды)")
    bs = [100, 300, 1000, 3000, 10**4]
    plt.figure()
    times = []
    for count in (count_naive, count_fastpow, count_iter):
        seconds = [timed(count, 2, b, 1)[1] for b in bs]
        times.append(seconds)
        plt.loglog(bs, seconds, "o-", label=count.__name__)
        slope = log(seconds[-1] / seconds[0]) / log(bs[-1] / bs[0])
        print(f"Наклон {count.__name__}: {slope:.2f}")
    for b, row in zip(bs, zip(*times)):
        print(b, "|", *(f"{t:.6g}" for t in row))
    naive, _, iterative = times
    print(f"При b=10^4 наивный медленнее в {naive[-1] / iterative[-1]:.0f} раз")
    print(f"Оценка наивного при b=10^5: {naive[-1] * 100:.1f} с")
    plt.xlabel("b")
    plt.ylabel("Время, с")
    plt.legend()
    plt.tight_layout()


def sensitivity_experiment():
    print("\n7.2  a b c | N | c+1 a-1 a+1 b-1 b+1 c-1")
    jumps = []
    for b in (7, 11, 13, 17):
        for a in (2, 3, 5):
            for c in range(b):
                p = (a, b, c)
                n = count_iter(*p)
                values = [count_iter(*q) for q in neighbors(*p)]
                print(*p, "|", n, "|", *values)
                if n != values[0] and len(jumps) < 3:
                    jumps.append((p, n, values[0]))
    print("Три скачка при c+1 (p, N, новое N):", jumps)

    print("\np | N | κ")
    points = [(2, 7, 1), (2, 7, 3), (2, 7, 4), (3, 7, 0), (3, 11, 1),
              (3, 11, 2), (5, 13, 1), (5, 13, 2), (5, 17, 1), (5, 17, 0)]
    scores = []
    for p in points:
        score = kappa(p)
        scores.append((score, p))
        print(p, "|", count_iter(*p), "|", f"{score:.6g}")
    print("Максимум среди 10 точек (κ, p):", max(scores))
    print("Сравнение: κ(2, 7, 1) =", kappa((2, 7, 1)), "при N > 0, κ(2, 7, 3) =", kappa((2, 7, 3)), "при N = 0")

    bs = range(2, 51)
    histogram = [0] * 51
    fractions = []
    best_score, best_point = -1, None
    stable = None
    examples = []
    for b in bs:
        changed = 0
        for a in range(b):
            for c in range(b):
                p = (a, b, c)
                n = count_iter(*p)
                histogram[n] += 1
                score = kappa(p)
                changed += score > 0
                if score > best_score:
                    best_score, best_point = score, p
                if score == 0 and b > 2 and stable is None:
                    stable = p
                if n == 0 and len(examples) < 3:
                    for q in neighbors(*p):
                        new_n = count_iter(*q)
                        if new_n > 0:
                            examples.append((p, q, n, new_n, sensitivity(p, q, n, new_n)))
                            break
        fractions.append(changed / b**2)

    print("\np → p' | N → N' | строгое S | регуляризованное S")
    for p, q, n, new_n, s in examples:
        print(f"{p} → {q} | {n} → {new_n} | +∞ | {s:.6g}")
    print("\nДля b ≤ 50")
    print("N = 0:", histogram[0], "| N ≥ 2:", sum(histogram[2:]))
    print("Максимум κ:", best_score, "в точке", best_point)
    print("Устойчивая точка:", stable)

    plt.figure()
    plt.bar(range(51), histogram, width=1)
    plt.xlabel("N")
    plt.ylabel("Количество точек")
    plt.tight_layout()
    plt.figure()
    plt.plot(bs, fractions)
    plt.xlabel("b")
    plt.ylabel("Доля точек, где N меняется")
    plt.tight_layout()


def sparse_experiment():
    print("\n8.3  a b c | naive fastpow iter")
    for a, b, c in [(0, 1000, 0), (1, 1000, 1), (2, 1000, 4), (2, 10**5, 1)]:
        answers = [f(a, b, c) for f in (count_sp_naive, count_sp_fastpow, count_sp_iter)]
        assert answers[0] == answers[1] == answers[2]
        print(a, b, c, "|", *answers)

    print("\nb | naive fastpow iter (секунды)")
    last = {}
    for b in (10**3, 10**5, 10**7, 10**9, 10**12, 10**15):
        row = []
        for count, work in [(count_sp_naive, sum(sparse_y(b))), (count_sp_fastpow, b.bit_length()), (count_sp_iter, b)]:
            if count in last:
                old_work, old_time = last[count]
                estimate = old_time * work / old_work
                if estimate > 60:
                    row.append(f"не выполнять (~{estimate:.3g} с)")
                    continue
            _, seconds = timed(count, 2, b, 1)
            last[count] = (work, seconds)
            row.append(f"{seconds:.6g}")
        print(b, "|", " | ".join(row), flush=True)

    print("\nb | Nsp | κ при a=2, c=1")
    for b in (10**6, 10**9, 10**12):
        p = (2, b, 1)
        print(b, "|", count_sp_fastpow(*p), "|", f"{kappa(p, count_sp_fastpow):.6g}")

    b = 10**12
    for a in (0, 1, b - 1):
        print(f"При b=10^12, c=1, a={a}: Nsp={count_sp_fastpow(a, b, 1)}")


if __name__ == "__main__":
    full_experiment()
    sensitivity_experiment()
    sparse_experiment()
    plt.show()