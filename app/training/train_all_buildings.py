"""
Campus Digital Twin — Step 3: Train LSTM for ALL buildings
===============================================================
Loops the single-building training code (lstm_common.py) over all
8 VIT Vellore buildings, for both electricity and water.

Run: python3 train_all_buildings.py

Output:
  models/lstm_<BUILDING>_electricity_kwh.pt   (8 files)
  models/lstm_<BUILDING>_water_lpm.pt         (8 files)
  models/training_summary.csv                  (one row per model, MAE etc.)
"""

import os
import pandas as pd
from app.ml.lstm_common import train_one_building

BUILDINGS = ["TT", "SMV", "SJT", "PRP", "MB", "GDN", "CDMM", "CBMR"]
METERS = ["electricity_kwh", "water_lpm"]
EPOCHS = 10


def main():
    results = []
    total = len(BUILDINGS) * len(METERS)
    count = 0

    for building in BUILDINGS:
        for meter in METERS:
            count += 1
            model_path = f"models/lstm_{building}_{meter}.pt"

            if os.path.exists(model_path):
                print(f"[{count}/{total}] {building} / {meter} — already trained, skipping ({model_path})")
                continue

            print(f"\n[{count}/{total}] Training {building} / {meter} ...")
            result = train_one_building(building, meter, epochs=EPOCHS, verbose=True)
            if result:
                results.append(result)

    summary = pd.DataFrame(results)
    summary.to_csv("models/training_summary.csv", index=False)

    print(f"\n{'='*60}")
    print("ALL DONE. Summary:")
    print(f"{'='*60}")
    print(summary[["building_id", "meter_type", "sample_mae"]].to_string(index=False))
    print(f"\nFull summary saved to models/training_summary.csv")


if __name__ == "__main__":
    main()
