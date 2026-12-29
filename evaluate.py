"""Оцінити ваги на окремій тестовій вибірці та зберегти метрики."""
import argparse
import json

from config import BEST, IMGSZ, ROOT
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=str, default=str(BEST))
    args = parser.parse_args()
    model = YOLO(args.weights)
    metrics = model.val(
        data=str(ROOT / "data.yaml"), split="test", imgsz=IMGSZ, batch=12, workers=0,
        project=str(ROOT / "YOLODemo"), name="test", plots=True,
    )
    report = {"overall": dict(zip(["precision", "recall", "mAP50", "mAP50-95"],
                                  map(float, metrics.box.mean_results()))),
              "classes": metrics.summary()}
    path = metrics.save_dir / "metrics.json"
    path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
