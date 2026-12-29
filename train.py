from config import IMGSZ, ROOT
import torch
from ultralytics import YOLO


def main():
    gpu = torch.cuda.is_available()
    model = YOLO(ROOT / "yolo11n.pt")
    model.train(
        data=str(ROOT / "data.yaml"),
        epochs=30,
        imgsz=IMGSZ,
        batch=12 if gpu else 4,
        device=0 if gpu else "cpu",
        workers=0,
        freeze=10,
        fliplr=0.0,  # Цифри та напис STOP не варто віддзеркалювати.
        cache="ram",
        seed=42,
        project=str(ROOT / "YOLODemo"),
        name="road_signs",
    )
    print("Best weights:", model.trainer.best)


if __name__ == "__main__":
    main()
