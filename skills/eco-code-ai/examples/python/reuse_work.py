"""Hoist loop-invariant integer work without changing returned values."""


def reference(values: list[int], scale: int) -> list[int]:
    return [value * (sum(range(1000)) + scale) for value in values]


def optimized(values: list[int], scale: int) -> list[int]:
    factor = sum(range(1000)) + scale
    return [value * factor for value in values]


if __name__ == "__main__":
    data = [2, -1, 0, 7]
    assert optimized(data, 3) == reference(data, 3)
    print(optimized(data, 3))
