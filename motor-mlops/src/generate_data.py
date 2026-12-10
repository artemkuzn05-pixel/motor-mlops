"""Генерирует «сырые» данные телеметрии — имитация выгрузки с производства.

Примеры:
    python src/generate_data.py                       # версия 1: 5000 строк
    python src/generate_data.py --rows 3000 --seed 2 --append   # «пришли новые данные»
После генерации данные берутся под контроль DVC:  dvc add data/raw/telemetry.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from simulator import generate

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "telemetry.csv"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--regime", choices=["normal", "drift"], default="normal")
    p.add_argument("--append", action="store_true", help="дописать к существующему файлу")
    p.add_argument("--out", type=Path, default=RAW_PATH)
    args = p.parse_args()

    df = generate(args.rows, regime=args.regime, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.append and args.out.exists():
        df = pd.concat([pd.read_csv(args.out), df], ignore_index=True)
    df.to_csv(args.out, index=False)
    print(f"Сохранено {len(df)} строк -> {args.out}")


if __name__ == "__main__":
    main()
