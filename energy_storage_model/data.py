def build_sample_price_series(hours: int, seed: int = None) -> list:
    import random

    if seed is not None:
        random.seed(seed)

    return [random.uniform(20, 100) for _ in range(hours)]