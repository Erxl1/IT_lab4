import argparse
import json
from pathlib import Path

import cv2

from task1 import (
    RESULTS, YoloV4, add_model_dir, confidence_threshold, image_paths,
    input_size, probability, run_detection,
)
from task2 import (
    DARKNET_NAMES, EVALUATION, add_coco_options, coco_image_path, load_coco,
    select_available,
)

TARGET_CLASSES = ("baseball bat", "baseball glove")

def positive_count(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("Кількість фото має бути додатною.")
    return count


def select_coco_examples(
    args: argparse.Namespace, names: tuple[str, ...], allowed_classes: set[int]
) -> list[Path]:
    records = load_coco(args.annotations, names)
    eligible = []
    for record in records.values():
        classes = record.classes
        target_count = len(classes & allowed_classes)
        if len(classes) >= 5 and target_count:
            eligible.append((-target_count, record.image_id, record))
    eligible.sort()
    sample = select_available(
        [record for _, _, record in eligible], args.images_dir, args.count, args.download_missing
    )
    paths = []
    for record in sample:
        names_in_image = ", ".join(names[index] for index in sorted(record.classes))
        print(f"{record.file_name} | класи за розміткою COCO: {names_in_image}")
        paths.append(coco_image_path(record, args.images_dir, args.download_missing))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="*")
    parser.add_argument("--settings", type=Path, default=EVALUATION / "best_settings.json")
    parser.add_argument("--count", type=positive_count, default=3)
    parser.add_argument("--output", type=Path)
    add_model_dir(parser)
    add_coco_options(parser)
    args = parser.parse_args()
    try:
        if not args.settings.is_file():
            raise FileNotFoundError(
                f"Відсутні налаштування {args.settings}. Спочатку запустіть task2_evaluate.py."
            )
        settings = json.loads(args.settings.read_text(encoding="utf-8-sig"))
        if type(settings["size"]) is not int:
            raise ValueError("Розмір входу має бути цілим числом.")
        size = input_size(str(settings["size"]))
        confidence = confidence_threshold(str(settings["confidence"]))
        nms = probability(str(settings["nms"]))

        detector = YoloV4(args.models, size)
        model_ids = {DARKNET_NAMES.get(name, name): index for index, name in enumerate(detector.names)}
        allowed_classes = {model_ids[name] for name in TARGET_CLASSES}
        paths = image_paths(args.images) if args.images else select_coco_examples(
            args, detector.names, allowed_classes
        )
        output = args.output or RESULTS / "task3_variant_07"
        labels = ", ".join(f"{detector.names[index]} (ID {index})" for index in sorted(allowed_classes))
        print(f"Варіант 7 | {', '.join(TARGET_CLASSES)} | confidence={confidence:g} | NMS={nms:g}")
        run_detection(detector, paths, output, confidence, nms, allowed_classes)
    except (OSError, ValueError, KeyError, RuntimeError, argparse.ArgumentTypeError, cv2.error) as error:
        parser.exit(1, f"Помилка: {error}\n")


if __name__ == "__main__":
    main()
