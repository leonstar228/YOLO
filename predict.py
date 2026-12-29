"""Пошук знаків на фото або відстеження у відео."""
import argparse
from pathlib import Path
from config import BEST, IMGSZ, ROOT

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=ROOT / "images/test/road302.png")
    parser.add_argument("--weights", type=Path, default=BEST)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--show", action="store_true", help="Показати результат у вікні OpenCV")
    args = parser.parse_args()
    for file in (args.source, args.weights):
        if not file.is_file():
            parser.error(f"Файл не знайдено: {file}")
    if not 0 <= args.conf <= 1:
        parser.error("--conf має бути від 0 до 1")

    model = YOLO(args.weights)
    video = args.source.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
    options = dict(source=str(args.source), imgsz=IMGSZ, conf=args.conf,
                   line_width=1,
                   project=str(ROOT / "predictions"), name=args.source.stem,
                   save=True, stream=True, verbose=False)
    if video:
        results = model.track(**options, persist=True, tracker="bytetrack.yaml")
    else:
        results = model.predict(**options)
    try:
        if args.show:
            cv2.namedWindow("YOLO11 - Road signs", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("YOLO11 - Road signs", 800, 600)
        for result in results:
            if not video:
                print(result.verbose())
                for box in result.boxes:
                    print(result.names[int(box.cls.item())], f"{box.conf.item():.1%}")
            if args.show:
                cv2.imshow("YOLO11 - Road signs", result.plot())
                if cv2.waitKey(1 if video else 0) & 0xFF in (27, ord("q")):
                    break
    finally:
        results.close()
        for writer in model.predictor.vid_writer.values():
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    print("Saved to:", model.predictor.save_dir)


if __name__ == "__main__":
    main()
