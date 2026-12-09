import numpy as np
import pandas as pd


def generate(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    temperature = rng.normal(85, 5, n)
    pressure = rng.normal(1.4, 0.15, n)
    mixing_time = rng.normal(30, 4, n)
    batch_size = rng.normal(500, 50, n)
    material = rng.uniform(40, 100, n)

    # defect rate با منطق واقع‌گرایانه: دما و فشار بهینه + زمان کافی
    defect = (
        2.0
        + 0.04 * (temperature - 85) ** 2 * 0.1
        + 5.0 * np.abs(pressure - 1.4) * 10
        + 0.15 * np.abs(mixing_time - 30)
        + 0.05 * (100 - material)
        + rng.normal(0, 1.0, n)
    )
    defect = np.clip(defect, 0, 100)

    return pd.DataFrame({
        "temperature": temperature,
        "pressure": pressure,
        "mixing_time": mixing_time,
        "batch_size": batch_size,
        "raw_material_quality_index": material,
        "defect_rate": defect,
    })