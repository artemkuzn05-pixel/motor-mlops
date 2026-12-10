"""DVC-стадия prepare: очистка сырых данных и разбиение train/test.

Выходы:
    data/processed/train.csv, data/processed/test.csv
    data/reference.csv — эталонная выборка для мониторинга дрейфа (Evidently)
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from common import FEATURES, PROJECT_DIR, TARGET, load_params
from simulator import COOLING_TYPES

RAW = PROJECT_DIR / "data" / "raw" / "telemetry.csv"
OUT_DIR = PROJECT_DIR / "data" / "processed"
REFERENCE = PROJECT_DIR / "data" / "reference.csv"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=FEATURES + [TARGET])
    mask = (
        (df["speed_rpm"] >= 0)
        & (df["current_a"] > 0)
        & df["duty_cycle"].between(0, 1)
        & df["cooling"].isin(COOLING_TYPES)
    )
    return df[mask].reset_index(drop=True)


def main() -> None:
    params = load_params()["prepare"]
    raw = pd.read_csv(RAW)
    df = clean(raw)
    print(f"Строк: {len(raw)} -> после очистки {len(df)}")

    train, test = train_test_split(
        df, test_size=params["test_size"], random_state=params["seed"], stratify=df["cooling"]
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT_DIR / "train.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)

    # эталон для мониторинга: выборка из train (Evidently быстрее на паре тысяч строк)
    reference = train.sample(n=min(2000, len(train)), random_state=params["seed"])
    reference[FEATURES + [TARGET]].to_csv(REFERENCE, index=False)
    print(f"train={len(train)}, test={len(test)}, reference={len(reference)}")


if __name__ == "__main__":
    main()
