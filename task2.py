import argparse
import csv
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2

from task1 import (
    ROOT, RESULTS, Box, Detection, YoloV4, add_detector_options,
    confidence_threshold, draw_box, draw_detections, read_image,
    save_image, select_detections,
)


ANNOTATIONS = ROOT / "coco" / "annotations" / "instances_val2017.json"
COCO_IMAGES = ROOT / "coco" / "val2017"
EVALUATION = RESULTS / "task2"
IOU_THRESHOLD = 0.5
IMAGE_COUNT = 10
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
DARKNET_NAMES = {
    "motorbike": "motorcycle", "aeroplane": "airplane", "sofa": "couch",
    "pottedplant": "potted plant", "diningtable": "dining table", "tvmonitor": "tv",
}


@dataclass(frozen=True)
class Annotation:
    class_id: int
    box: Box
    crowd: bool


@dataclass
class CocoImage:
    image_id: int
    file_name: str
    annotations: list[Annotation]

    @property
    def classes(self) -> set[int]:
        return {item.class_id for item in self.annotations if not item.crowd}


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    fn: int

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        denominator = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denominator if denominator else 0.0


def add_coco_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--images-dir", type=Path, default=COCO_IMAGES)
    parser.add_argument("--download-missing", action="store_true")


def load_coco(path: Path, model_names: tuple[str, ...]) -> dict[int, CocoImage]:
    if not path.is_file():
        raise FileNotFoundError(f"Відсутня розмітка COCO: {path}")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    model_ids = {
        DARKNET_NAMES.get(name, name): model_id
        for model_id, name in enumerate(model_names)
    }
    coco_ids = {
        item["id"]: model_ids[item["name"]]
        for item in data["categories"] if item["name"] in model_ids
    }
    if len(set(coco_ids.values())) != len(model_names):
        raise ValueError("Категорії JSON мають відповідати 80 класам моделі COCO.")

    images = {
        item["id"]: CocoImage(item["id"], item["file_name"], [])
        for item in data["images"]
    }
    for item in data["annotations"]:
        x, y, w, h = item["bbox"]
        if w > 0 and h > 0 and item["category_id"] in coco_ids:
            annotation = Annotation(
                coco_ids[item["category_id"]], (x, y, w, h), bool(item.get("iscrowd", 0))
            )
            images[item["image_id"]].annotations.append(annotation)
    return images


def select_available(
    candidates: list[CocoImage], images_dir: Path, count: int, download_missing: bool
) -> list[CocoImage]:
    available = [
        item for item in candidates
        if download_missing or (images_dir / item.file_name).is_file()
    ]
    if len(available) < count:
        raise ValueError(
            f"Знайдено {len(available)} придатних фото з {count} потрібних. "
            "Розпакуйте val2017 або додайте --download-missing."
        )
    return available[:count]


def coco_image_path(record: CocoImage, images_dir: Path, download_missing: bool) -> Path:
    path = images_dir / record.file_name
    if path.is_file() or not download_missing:
        return path
    filename = f"{record.image_id:012d}.jpg"
    if record.file_name != filename:
        raise ValueError(f"Некоректне ім’я зображення COCO val2017: {record.file_name}")
    images_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://images.cocodataset.org/val2017/{filename}"
    print(f"Завантаження {filename}")
    with NamedTemporaryFile(dir=images_dir, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with urlopen(url, timeout=30) as response:
            temporary.write_bytes(response.read())
        read_image(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def intersection(first: Box, second: Box) -> float:
    x1, y1, w1, h1 = first
    x2, y2, w2, h2 = second
    width = max(0.0, min(x1 + w1, x2 + w2) - max(x1, x2))
    height = max(0.0, min(y1 + h1, y2 + h2) - max(y1, y2))
    return width * height


def iou(first: Box, second: Box) -> float:
    overlap = intersection(first, second)
    union = first[2] * first[3] + second[2] * second[3] - overlap
    return overlap / union if union > 0 else 0.0


def match_predictions(detections: list[Detection], annotations: list[Annotation]) -> Counts:
    ground_truth = defaultdict(dict)
    crowds = defaultdict(list)
    for index, item in enumerate(annotations):
        if item.crowd:
            crowds[item.class_id].append(item.box)
        else:
            ground_truth[item.class_id][index] = item.box

    tp = fp = 0
    for item in sorted(detections, key=lambda prediction: prediction.confidence, reverse=True):
        remaining = ground_truth[item.class_id]
        overlap, matched = max(
            ((iou(item.box, box), index) for index, box in remaining.items()),
            default=(0.0, -1),
        )
        if overlap >= IOU_THRESHOLD:
            del remaining[matched]
            tp += 1
            continue

        area = item.box[2] * item.box[3]
        if not any(intersection(item.box, box) / area >= IOU_THRESHOLD
                   for box in crowds[item.class_id]):
            fp += 1
    return Counts(tp, fp, sum(len(items) for items in ground_truth.values()))


def write_tables(output: Path, sample: list[CocoImage], metrics: dict, totals: dict) -> None:
    with (output / "precision_recall.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        table = csv.writer(stream, delimiter=";")
        header = ["confidence"]
        for index, record in enumerate(sample, start=1):
            header.extend((f"{index} p ({record.file_name})", f"{index} r ({record.file_name})"))
        table.writerow(header + ["micro precision", "micro recall", "micro F1"])
        for threshold, total in totals.items():
            row = [threshold]
            for record in sample:
                result = metrics[threshold][record.image_id]
                row.extend((f"{result.precision:.4f}", f"{result.recall:.4f}"))
            table.writerow(row + [f"{total.precision:.4f}", f"{total.recall:.4f}", f"{total.f1:.4f}"])

    with (output / "per_image_counts.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        table = csv.writer(stream, delimiter=";")
        table.writerow(["confidence", "image", "classes", "TP", "FP", "FN", "precision", "recall", "F1"])
        for threshold, results in metrics.items():
            for record in sample:
                item = results[record.image_id]
                table.writerow([
                    threshold, record.file_name, len(record.classes), item.tp, item.fp, item.fn,
                    f"{item.precision:.4f}", f"{item.recall:.4f}", f"{item.f1:.4f}",
                ])


def save_worst_cases(output: Path, sample: list[CocoImage], frames: dict, predictions: dict,
                     metrics: dict, names: tuple[str, ...]) -> list[str]:
    worst = sorted(sample, key=lambda item: (metrics[item.image_id].f1, item.image_id))[:3]
    lines = []
    for index, record in enumerate(worst, start=1):
        image = frames[record.image_id]
        result = draw_detections(image, predictions[record.image_id], names)
        ground_truth = image.copy()
        for item in record.annotations:
            if not item.crowd:
                draw_box(ground_truth, item.box, names[item.class_id], (60, 220, 110))
        base = output / "worst_examples" / f"{index}_{record.image_id:012d}"
        save_image(base.with_name(base.name + "_pred.png"), result)
        save_image(base.with_name(base.name + "_gt.png"), ground_truth)
        value = metrics[record.image_id]
        lines.append(f"{record.file_name} — TP={value.tp}, FP={value.fp}, FN={value.fn}, F1={value.f1:.4f}")
    return lines


def evaluate(args: argparse.Namespace) -> None:
    detector = YoloV4(args.models, args.size)
    records = load_coco(args.annotations, detector.names)
    eligible = sorted(
        (record for record in records.values() if len(record.classes) >= 3),
        key=lambda record: record.image_id,
    )
    random.Random(args.seed).shuffle(eligible)
    sample = select_available(eligible, args.images_dir, IMAGE_COUNT, args.download_missing)
    thresholds = sorted(set(args.thresholds))
    metrics = {threshold: {} for threshold in thresholds}
    predictions = {threshold: {} for threshold in thresholds}
    frames = {}
    for index, record in enumerate(sample, start=1):
        path = coco_image_path(record, args.images_dir, args.download_missing)
        print(f"[{index}/{IMAGE_COUNT}] {path.name}")
        image = read_image(path)
        frames[record.image_id] = image
        candidates = detector.predict_candidates(image, thresholds[0])
        for threshold in thresholds:
            detections = select_detections(candidates, threshold, args.nms)
            predictions[threshold][record.image_id] = detections
            metrics[threshold][record.image_id] = match_predictions(detections, record.annotations)

    totals = {threshold: sum(metrics[threshold].values(), Counts(0, 0, 0))
              for threshold in thresholds}

    best = max(thresholds, key=lambda threshold: (totals[threshold].f1, totals[threshold].recall, -threshold))
    args.output.mkdir(parents=True, exist_ok=True)
    write_tables(args.output, sample, metrics, totals)
    worst = save_worst_cases(args.output, sample, frames, predictions[best], metrics[best], detector.names)
    summary = [
        "YOLOv4 — оцінка на 10 зображеннях COCO val2017.",
        f"Вхід: {args.size}×{args.size}. NMS IoU: {args.nms}. Збіг з розміткою: IoU ≥ {IOU_THRESHOLD}.",
        "Мікроусереднення: TP, FP і FN підсумовано по всіх 10 зображеннях.",
        "За відсутності передбачень precision прийнято рівною 0.",
    ]
    for threshold, result in totals.items():
        summary.append(
            f"Поріг {threshold:g} — precision {result.precision:.4f}, "
            f"recall {result.recall:.4f}, F1 {result.f1:.4f} "
            f"(TP={result.tp}, FP={result.fp}, FN={result.fn})."
        )
    low, high = thresholds[0], thresholds[-1]
    if low != high:
        first, last = totals[low], totals[high]
        summary.append(
            f"При зміні порога з {low:g} до {high:g} кількість прогнозів, "
            f"врахованих в оцінці, змінилася з {first.tp + first.fp} до {last.tp + last.fp}. "
            f"Кількість пропусків змінилася з {first.fn} до {last.fn}."
        )
    summary.extend([
        f"Для цієї вибірки найкращий поріг за мікро-F1: {best:g}.",
        "Три найгірші приклади за F1 на вибраному порозі:",
        *worst,
    ])
    (args.output / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    settings = {
        "confidence": best, "nms": args.nms, "size": args.size,
        "selection_metric": "micro_F1", "iou_threshold": IOU_THRESHOLD,
        "image_ids": [record.image_id for record in sample],
    }
    (args.output / "best_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Найкращий поріг: {best:g} | F1: {totals[best].f1:.4f} | Результати: {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_detector_options(parser)
    add_coco_options(parser)
    parser.add_argument("--thresholds", type=confidence_threshold, nargs="+", default=THRESHOLDS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=EVALUATION)
    args = parser.parse_args()
    try:
        evaluate(args)
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Помилка: {error}\n")


if __name__ == "__main__":
    main()
