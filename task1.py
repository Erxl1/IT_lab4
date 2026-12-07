import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_CONFIDENCE = 0.2
DEFAULT_SIZE = 416
DEFAULT_NMS = 0.4

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    class_id: int
    confidence: float
    box: Box


def probability(value: str) -> float:
    number = float(value)
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError("Потрібне число між 0 і 1.")
    return number


def confidence_threshold(value: str) -> float:
    number = probability(value)
    if number < MIN_CONFIDENCE:
        raise argparse.ArgumentTypeError(f"Мінімальний поріг: {MIN_CONFIDENCE}.")
    return number


def input_size(value: str) -> int:
    number = int(value)
    if number < 32 or number % 32:
        raise argparse.ArgumentTypeError("Розмір входу має бути кратним 32.")
    return number


def add_model_dir(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models", type=Path, default=MODELS)


def add_detector_options(parser: argparse.ArgumentParser) -> None:
    add_model_dir(parser)
    parser.add_argument("--size", type=input_size, default=DEFAULT_SIZE)
    parser.add_argument("--nms", type=probability, default=DEFAULT_NMS)


class YoloV4:
    def __init__(self, model_dir: Path, size: int):
        load_darknet = getattr(cv2.dnn, "readNetFromDarknet", None)
        if load_darknet is None:
            raise RuntimeError(
                'Error with OpenCV 4.x')
        config = model_dir / "yolov4.cfg"
        weights = model_dir / "yolov4.weights"
        names = model_dir / "coco.names"
        for path in (config, weights, names):
            if not path.is_file():
                raise FileNotFoundError(f"Відсутній файл моделі: {path}")
        self.names = tuple(
            line.strip()
            for line in names.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        )
        if len(self.names) != 80 or len(set(self.names)) != 80:
            raise ValueError("coco.names має містити 80 різних класів в оригінальному порядку.")

        self.net = load_darknet(
            np.fromfile(config, dtype=np.uint8),
            np.fromfile(weights, dtype=np.uint8),
        )
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.output_layers = self.net.getUnconnectedOutLayersNames()
        if len(self.output_layers) != 3:
            raise ValueError("Модель YOLOv4 має повертати три вихідні шари.")
        self.size = size

    def predict_candidates(self, image: np.ndarray, threshold: float) -> list[Detection]:
        height, width = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            image, 1 / 255.0, (self.size, self.size), swapRB=True, crop=False
        )
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)
        candidates = []
        for output in outputs:
            rows = output.reshape(-1, 5 + len(self.names))
            class_scores = rows[:, 5:]
            class_ids = class_scores.argmax(axis=1)
            scores = class_scores[np.arange(len(rows)), class_ids]
            for index in np.flatnonzero(scores > threshold):
                cx, cy, w, h = rows[index, :4] * (width, height, width, height)
                left = max(0.0, cx - w / 2)
                top = max(0.0, cy - h / 2)
                right = min(width, cx + w / 2)
                bottom = min(height, cy + h / 2)
                if right > left and bottom > top:
                    box = (float(left), float(top), float(right - left), float(bottom - top))
                    candidates.append(Detection(int(class_ids[index]), float(scores[index]), box))
        return candidates


def select_detections(
    candidates: list[Detection],
    confidence: float,
    nms: float,
    allowed_classes: set[int] | None = None,
) -> list[Detection]:
    by_class = defaultdict(list)
    for detection in candidates:
        if detection.confidence > confidence and (
            allowed_classes is None or detection.class_id in allowed_classes
        ):
            by_class[detection.class_id].append(detection)

    detections = []
    for group in by_class.values():
        indices = cv2.dnn.NMSBoxes(
            [item.box for item in group],
            [item.confidence for item in group],
            confidence,
            nms,
        )
        detections.extend(group[int(index)] for index in np.asarray(indices).reshape(-1))
    return sorted(detections, key=lambda item: item.confidence, reverse=True)


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) if data.size else None
    if image is None:
        raise ValueError(f"Не вдалося прочитати зображення: {path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise OSError(f"Не вдалося зберегти зображення: {path}")
    encoded.tofile(path)


def draw_box(image: np.ndarray, box: Box, text: str, color: tuple[int, int, int]) -> None:
    height, width = image.shape[:2]
    x, y, w, h = box
    x1 = min(width - 1, max(0, round(x)))
    y1 = min(height - 1, max(0, round(y)))
    x2 = min(width - 1, max(x1, round(x + w)))
    y2 = min(height - 1, max(y1, round(y + h)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, 1)
    label_height = text_height + baseline + 5
    label_x = max(0, min(x1, width - text_width - 5))
    label_y = max(0, min(y1 - label_height if y1 >= label_height else y1, height - label_height))
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.rectangle(
        image, (label_x, label_y), (label_x + text_width + 4, label_y + label_height),
        color, cv2.FILLED,
    )
    cv2.putText(image, text, (label_x + 2, label_y + text_height + 2),
                font, scale, (0, 0, 0), 1, cv2.LINE_AA)


def draw_detections(
    image: np.ndarray, detections: list[Detection], names: tuple[str, ...]
) -> np.ndarray:
    result = image.copy()
    for item in reversed(detections):
        color = tuple(65 + (item.class_id * factor) % 191 for factor in (53, 97, 137))
        draw_box(result, item.box, f"{names[item.class_id]} {item.confidence:.2f}", color)
    return result


def image_paths(inputs: list[Path]) -> list[Path]:
    paths = []
    for path in inputs:
        if path.is_dir():
            paths.extend(
                child for child in sorted(path.iterdir())
                if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS
            )
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(f"Шлях не існує: {path}")
    if not paths:
        raise ValueError("У вказаному каталозі немає зображень.")
    return paths


def run_detection(
    detector: YoloV4, paths: list[Path], output: Path, confidence: float,
    nms: float, allowed_classes: set[int] | None = None,
) -> None:
    for index, path in enumerate(paths, start=1):
        image = read_image(path)
        candidates = detector.predict_candidates(image, confidence)
        detections = select_detections(candidates, confidence, nms, allowed_classes)
        result = draw_detections(image, detections, detector.names)
        destination = output / f"{index:03d}_{path.stem}_detected.png"
        save_image(destination, result)
        counts = Counter(detector.names[item.class_id] for item in detections)
        description = ", ".join(f"{name}: {count}" for name, count in counts.items())
        print(f"{path.name} → {destination.name} | {description or 'Об’єктів не виявлено'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    add_detector_options(parser)
    parser.add_argument("--confidence", type=confidence_threshold, default=0.5)
    parser.add_argument("--output", type=Path, default=RESULTS / "task1")
    args = parser.parse_args()
    try:
        paths = image_paths(args.images)
        detector = YoloV4(args.models, args.size)
        run_detection(detector, paths, args.output, args.confidence, args.nms)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Помилка: {error}\n")


if __name__ == "__main__":
    main()
