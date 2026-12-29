"""Зібрати датасет з road-signs.zip та експорту MakeSense.ai."""
import random
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = (ROOT / "makesense/labels.txt").read_text().splitlines()
IDS = {name.lower(): i for i, name in enumerate(NAMES)}


def convert(xml, width, height):
    lines = []
    for obj in ElementTree.fromstring(xml).findall("object"):
        name = obj.findtext("name")
        if name == "trafficlight":
            continue
        b = obj.find("bndbox")
        x1, y1, x2, y2 = [int(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, width), min(y2, height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError((x1, y1, x2, y2))
        xywh = ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)
        lines.append(f"{IDS[name]} " + " ".join(f"{v:.6f}" for v in xywh))
    return list(dict.fromkeys(lines))


def prepare():
    rng = random.Random(42)
    with ZipFile(ROOT / "makesense/annotations.zip") as archive:
        manual = {Path(f).stem: archive.read(f).decode().splitlines()
                  for f in archive.namelist() if f.endswith(".txt")}
    groups = defaultdict(list)
    labels, previews = {}, []
    with ZipFile(ROOT / "road-signs.zip") as source:
        # Спочатку залишаємо фото з ручною розміткою, потім відсіюємо схожі кадри.
        files = sorted((f for f in source.namelist() if f.endswith(".png")),
                       key=lambda f: (Path(f).stem not in manual, f))
        for f in files:
            stem = Path(f).stem
            im = cv2.imdecode(np.frombuffer(source.read(f), np.uint8), cv2.IMREAD_GRAYSCALE)
            small = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA)
            if any(cv2.norm(small, old, cv2.NORM_L1) < 6 * small.size for old in previews):
                continue
            previews.append(small)
            lines = manual.get(stem)
            if lines is None:
                lines = convert(source.read(f"annotations/{stem}.xml"), im.shape[1], im.shape[0])
            labels[stem] = lines
            classes = tuple(sorted({int(line.split()[0]) for line in lines}))
            groups[classes].append(stem)
        print("Similar images skipped:", len(files)-len(previews))
        # Розподіляємо кожну комбінацію класів окремо.
        splits = {"train": [], "val": [], "test": []}
        for classes, items in groups.items():
            fixed = [s for s in items if s in manual]
            others = [s for s in items if s not in manual]
            rng.shuffle(others)
            if classes == (IDS["speedlimit"],):
                others = others[:120]
            if not classes:
                others = others[:20]  # кадри зі світлофорами як приклади фону
            n = round(len(others)*0.15)
            splits["val"].extend(others[:n])
            splits["test"].extend(others[n:2*n])
            splits["train"].extend(fixed + others[2*n:])
        if not set(manual) <= set(splits["train"]):
            raise ValueError("Missing MakeSense images")
        for split, items in splits.items():
            images, txt = ROOT / "images" / split, ROOT / "labels" / split
            images.mkdir(parents=True, exist_ok=True)
            txt.mkdir(parents=True, exist_ok=True)
            counts = Counter()
            for stem in items:
                (images / f"{stem}.png").write_bytes(source.read(f"images/{stem}.png"))
                (txt / f"{stem}.txt").write_text("".join(s+"\n" for s in labels[stem]), encoding="ascii")
                counts.update(NAMES[int(s.split()[0])] for s in labels[stem])
            print(split, len(items), dict(counts))


if __name__ == "__main__":
    prepare()
