from pathlib import Path
from ultralytics import YOLO

# Paths
MODEL_PATH = Path(r"C:\PRJ_698\runs\detect\train-2\weights\best.pt")
DATA_PATH = Path(r"C:\PRJ_698\data_small.yaml")

print("=" * 60)
print("ROAD DAMAGE DETECTION - BASELINE EVALUATION")
print("=" * 60)

print("\nLoading trained model...")
model = YOLO(MODEL_PATH)

print("Model loaded successfully!")

print("\nRunning validation...")

metrics = model.val(
    data=DATA_PATH,
    imgsz=320,
    batch=4,
    device="cpu",
    workers=0,
    plots=True
)

print("\n" + "=" * 60)
print("BASELINE EVALUATION COMPLETED")
print("=" * 60)

print(f"mAP50:     {metrics.box.map50:.4f}")
print(f"mAP50-95:  {metrics.box.map:.4f}")
print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall:    {metrics.box.mr:.4f}")

print("\nEvaluation results have been saved by Ultralytics.")