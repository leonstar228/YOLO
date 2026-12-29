import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BEST = ROOT / "YOLODemo/road_signs/weights/best.pt"
IMGSZ = 384

# Зберігати службові файли поруч із проєктом і використовувати локальні ваги.
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "Ultralytics"))
