from __future__ import annotations

import math


def stretch_from_k(k: int) -> float:
    return float(2 * max(1, k) - 1)


def odd_stretch_to_k(t: float) -> int:
    return max(1, int(math.floor((float(t) + 1.0) / 2.0)))


def odd_stretch_size_upper_bound(n: int, t: float) -> float:
    k = odd_stretch_to_k(t)
    return float(max(1, k) * (max(1, n) ** (1.0 + 1.0 / max(1, k))))


def baswana_size_upper_bound(n: int, k: int) -> float:
    k = max(1, k)
    return float(k * (max(1, n) ** (1.0 + 1.0 / k)))


def greedy_time_work_units(n: int, m: int) -> float:
    return float(max(1, m) * max(1, n + m) * max(1.0, math.log2(max(2, n))))


def baswana_time_work_units(m: int, k: int) -> float:
    return float(max(1, k) * max(1, m))


def linear_space_work_units(n: int, m: int) -> float:
    return float(max(1, n) + max(1, m))


def three_spanner_size_upper_bound(n: int) -> float:
    return float(2.0 * (max(1, n) ** 1.5))


def three_spanner_time_work_units(m: int) -> float:
    return float(max(1, m))
