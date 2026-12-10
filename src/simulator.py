"""Симулятор телеметрии асинхронного двигателя.

Температура обмотки считается по упрощённой тепловой модели:
    T = T_окр + (P_меди + P_стали) * k_охл + шум
где
    P_меди ~ I^2 * ПВ         (потери в обмотке, ток пропорционален моменту)
    P_стали ~ (n/1000)^1.6    (потери в стали растут со скоростью)
    k_охл зависит от типа охлаждения; у самовентилируемого двигателя (fan)
    охлаждение ухудшается на низких оборотах.

Два режима работы:
    normal — «весна»: умеренная нагрузка, исправные вентиляторы
    drift  — «лето + перегрузка»: жарко, высокий момент, часть вентиляторов
             отказала (больше natural-охлаждения). Модель, обученная на normal,
             в этом режиме ошибается сильнее — это и ловит мониторинг.
"""
import numpy as np
import pandas as pd

COOLING_TYPES = ["fan", "liquid", "natural"]

REGIMES = {
    "normal": {
        "ambient_mean": 22.0, "ambient_std": 4.0, "ambient_clip": (10, 35),
        "torque": (5, 35), "duty": (0.3, 1.0),
        "cooling_p": [0.6, 0.3, 0.1],
    },
    "drift": {
        "ambient_mean": 36.0, "ambient_std": 4.0, "ambient_clip": (25, 48),
        "torque": (25, 55), "duty": (0.6, 1.0),
        "cooling_p": [0.45, 0.2, 0.35],
    },
}


def cooling_factor(cooling: np.ndarray, speed_rpm: np.ndarray) -> np.ndarray:
    fan = 1.0 / (0.6 + 0.4 * speed_rpm / 3000.0)  # 1.67 на нуле оборотов, 1.0 на 3000
    return np.select(
        [cooling == "liquid", cooling == "natural"],
        [np.full_like(speed_rpm, 0.55), np.full_like(speed_rpm, 1.6)],
        default=fan,
    )


def winding_temperature(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    copper = 0.035 * df["current_a"].to_numpy() ** 2 * df["duty_cycle"].to_numpy()
    iron = 6.0 * (df["speed_rpm"].to_numpy() / 1000.0) ** 1.6
    k = cooling_factor(df["cooling"].to_numpy(), df["speed_rpm"].to_numpy())
    noise = rng.normal(0, 1.5, len(df))
    return df["ambient_c"].to_numpy() + (copper + iron) * k + noise


def generate(n: int, regime: str = "normal", seed: int | None = None,
             with_target: bool = True) -> pd.DataFrame:
    """Генерирует n строк телеметрии в заданном режиме."""
    cfg = REGIMES[regime]
    rng = np.random.default_rng(seed)
    torque = rng.uniform(*cfg["torque"], n)
    df = pd.DataFrame({
        "speed_rpm": rng.uniform(500, 3000, n).round(0),
        "torque_nm": torque.round(2),
        # ток измеряется датчиком: пропорционален моменту + шум измерения
        "current_a": (2.0 + 0.9 * torque + rng.normal(0, 0.8, n)).round(2),
        "ambient_c": np.clip(rng.normal(cfg["ambient_mean"], cfg["ambient_std"], n),
                             *cfg["ambient_clip"]).round(1),
        "duty_cycle": rng.uniform(*cfg["duty"], n).round(3),
        "cooling": rng.choice(COOLING_TYPES, n, p=cfg["cooling_p"]),
    })
    if with_target:
        df["winding_temp_c"] = winding_temperature(df, rng).round(2)
    return df


def true_temperature(row: dict, rng: np.random.Generator) -> float:
    """«Реальная» температура для одной строки — имитация показания термодатчика."""
    df = pd.DataFrame([row])
    return float(winding_temperature(df, rng)[0])
