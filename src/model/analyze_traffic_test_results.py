
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

path = r"C:\PRJ_698_DATA\traffic\predictions\traffic_chronological_test.csv"
df = pd.read_csv(path)

print("=" * 65)
print("CHRONOLOGICAL TEST RESULTS BY JUNCTION")
print("=" * 65)

for junction in sorted(df["Junction"].unique()):
    part = df[df["Junction"] == junction]

    actual = part["Vehicles"]
    predicted = part["PredictedVehicles"]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    print(f"\nJunction {junction}")
    print("Test rows:", len(part))
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")

print("\nAnalysis completed.")
