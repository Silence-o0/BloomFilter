import math
import random
import string
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass


class BloomFilter:
    def __init__(self, m: int, k: int):
        self.m = m
        self.k = k
        self.bits = bytearray((m + 7) // 8)

    def _hashes(self, item: str):
        data = item.encode("utf-8")
        h1 = int.from_bytes(hashlib.md5(data).digest(), "big")
        h2 = int.from_bytes(hashlib.sha1(data).digest(), "big")
        for i in range(self.k):
            yield (h1 + i * h2) % self.m

    def add(self, item: str) -> None:
        for idx in self._hashes(item):
            self.bits[idx >> 3] |= 1 << (idx & 7)

    def __contains__(self, item: str) -> bool:
        for idx in self._hashes(item):
            if not (self.bits[idx >> 3] >> (idx & 7)) & 1:
                return False
        return True


def random_word(rng: random.Random, length: int = 12) -> str:
    return "".join(rng.choices(string.ascii_letters + string.digits, k=length))


def theoretical_fpp(m: int, n: int, k: int) -> float:
    return (1.0 - math.exp(-k * n / m)) ** k


def optimal_k(m: int, n: int) -> float:
    return (m / n) * math.log(2)


@dataclass
class TrialResult:
    k: int
    theoretical: float
    empirical: float


def run_trial(args):
    m, n, k, queries, seed = args
    rng = random.Random(seed)
    bf = BloomFilter(m, k)
    inserted = set()
    while len(inserted) < n:
        inserted.add(random_word(rng))
    for w in inserted:
        bf.add(w)

    false_positives = 0
    tested = 0
    while tested < queries:
        candidate = random_word(rng)
        if candidate in inserted:
            continue
        tested += 1
        if candidate in bf:
            false_positives += 1

    empirical = false_positives / tested
    return TrialResult(k=k, theoretical=theoretical_fpp(m, n, k), empirical=empirical)


def find_minimal_k(m: int, n: int, k_range, queries: int = 20000, workers: int | None = None):
    jobs = [(m, n, k, queries, 1000 + k) for k in k_range]
    results: list[TrialResult] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_trial, job) for job in jobs]
        for fut in as_completed(futures):
            results.append(fut.result())
    results.sort(key=lambda r: r.k)
    best_theory = min(results, key=lambda r: r.theoretical)
    best_empirical = min(results, key=lambda r: r.empirical)
    return results, best_theory, best_empirical


if __name__ == "__main__":
    configurations = [
        (1000, 100),
        (10000, 1000),
        (10000, 2000),
        (50000, 5000),
    ]

    for m, n in configurations:
        k_opt_real = optimal_k(m, n)
        k_opt_int = max(1, round(k_opt_real))
        k_range = range(1, max(20, k_opt_int * 2 + 2))

        print(f"Configuration: m={m} bits, n={n} elements")
        print(f"Theoretical optimal k = (m/n)*ln2 = {k_opt_real:.3f}")
        print(f"Nearest integer k*    = {k_opt_int}")
        print(f"{'k':>3} | {'theoretical FPP':>17} | {'empirical FPP':>15}")

        results, best_theory, best_empirical = find_minimal_k(m, n, k_range)
        for r in results:
            marker = " <-- min (theory)" if r.k == best_theory.k else ""
            print(f"{r.k:>3} | {r.theoretical:>17.6f} | {r.empirical:>15.6f}{marker}")

        print(f"Minimal theoretical FPP at k = {best_theory.k}")
        print(f"Minimal empirical   FPP at k = {best_empirical.k}")
        print()
