"""Prepare a signer-separated, duplicate-free YOLO classification dataset."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ARCHIVE_PATH = (
    BASE_DIR / "ASL-HG American Sign Language Hand Gesture Image D.zip"
)
DEFAULT_OUTPUT_PATH = BASE_DIR / "asl_hg_yolo_dataset"
PROCESSED_ARCHIVE_NAME = "ASL_Processed_Images.zip"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
EXPECTED_CLASSES = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") | set("0123456789")
PARTICIPANT_SPLITS = {
    **{participant: "train" for participant in range(1, 8)},
    8: "val",
    9: "test",
    10: "test",
}
PARTICIPANT_PATTERN = re.compile(r"P(\d+)_", re.IGNORECASE)


def _find_processed_archive(outer_archive: zipfile.ZipFile) -> zipfile.ZipInfo:
    matches = [
        member
        for member in outer_archive.infolist()
        if PurePosixPath(member.filename).name.lower()
        == PROCESSED_ARCHIVE_NAME.lower()
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {PROCESSED_ARCHIVE_NAME} in the outer "
            f"archive, found {len(matches)}."
        )
    return matches[0]


def _parse_image_path(
    member_name: str,
) -> tuple[str, int, str] | None:
    path = PurePosixPath(member_name)
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        return None

    if len(path.parts) != 4 or path.parts[0].lower() != "asl_processed":
        raise ValueError(f"Unexpected image path in processed archive: {member_name}")

    label = path.parts[2]
    if label not in EXPECTED_CLASSES:
        raise ValueError(f"Unexpected class label {label!r} in {member_name}")

    participant_match = PARTICIPANT_PATTERN.match(path.name)
    if participant_match is None:
        raise ValueError(
            f"Cannot determine participant from image filename: {member_name}"
        )

    participant = int(participant_match.group(1))
    if participant not in PARTICIPANT_SPLITS:
        raise ValueError(
            f"Unexpected participant P{participant} in {member_name}; "
            "expected P1 through P10."
        )

    return label, participant, PARTICIPANT_SPLITS[participant]


def prepare_yolo_dataset(
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict:
    """Create train/val/test class-folder splits without modifying the source."""
    archive_path = Path(archive_path)
    output_path = Path(output_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"ASL-HG archive not found: {archive_path}")
    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}. Choose a new output path; "
            "existing data is never overwritten."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    kept_counts: Counter[tuple[str, str]] = Counter()
    seen_hashes: dict[str, dict[str, str]] = {}
    manifest_rows = []
    duplicate_count = 0
    image_count = 0

    with tempfile.TemporaryDirectory(
        prefix=".asl_hg_yolo_",
        dir=output_path.parent,
    ) as temporary_directory:
        staging_path = Path(temporary_directory) / output_path.name
        staging_path.mkdir()

        with zipfile.ZipFile(archive_path) as outer_archive:
            processed_member = _find_processed_archive(outer_archive)
            processed_bytes = outer_archive.read(processed_member)

        with zipfile.ZipFile(io.BytesIO(processed_bytes)) as processed_archive:
            for member in processed_archive.infolist():
                if member.is_dir():
                    continue

                parsed = _parse_image_path(member.filename)
                if parsed is None:
                    continue

                label, participant, split = parsed
                image_bytes = processed_archive.read(member)
                image_hash = hashlib.sha256(image_bytes).hexdigest()
                image_count += 1

                existing = seen_hashes.get(image_hash)
                if existing is not None:
                    if existing["label"] != label:
                        raise ValueError(
                            "An exact duplicate image has conflicting labels: "
                            f"{existing['source_path']} and {member.filename}."
                        )
                    duplicate_count += 1
                    manifest_rows.append(
                        {
                            "source_path": member.filename,
                            "label": label,
                            "participant": f"P{participant}",
                            "split": split,
                            "sha256": image_hash,
                            "status": "duplicate_dropped",
                            "output_path": "",
                            "duplicate_of": existing["source_path"],
                        }
                    )
                    continue

                output_directory = staging_path / split / label
                output_directory.mkdir(parents=True, exist_ok=True)
                filename = f"P{participant}_{image_hash[:20]}.jpg"
                relative_output = Path(split) / label / filename
                (staging_path / relative_output).write_bytes(image_bytes)

                seen_hashes[image_hash] = {
                    "label": label,
                    "source_path": member.filename,
                    "split": split,
                    "output_path": relative_output.as_posix(),
                }
                kept_counts[(split, label)] += 1
                manifest_rows.append(
                    {
                        "source_path": member.filename,
                        "label": label,
                        "participant": f"P{participant}",
                        "split": split,
                        "sha256": image_hash,
                        "status": "kept",
                        "output_path": relative_output.as_posix(),
                        "duplicate_of": "",
                    }
                )

        missing_classes = {
            split: sorted(
                label
                for label in EXPECTED_CLASSES
                if kept_counts[(split, label)] == 0
            )
            for split in ("train", "val", "test")
        }
        missing_classes = {
            split: labels for split, labels in missing_classes.items() if labels
        }
        if missing_classes:
            raise ValueError(
                "The signer-separated, deduplicated dataset does not contain "
                f"every class in every split: {missing_classes}"
            )

        report = {
            "source_archive": str(archive_path.resolve()),
            "output_dataset": str(output_path.resolve()),
            "source_images": image_count,
            "kept_images": len(seen_hashes),
            "duplicate_copies_removed": duplicate_count,
            "classes": sorted(EXPECTED_CLASSES),
            "participants_by_split": {
                "train": [f"P{i}" for i in range(1, 8)],
                "val": ["P8"],
                "test": ["P9", "P10"],
            },
            "class_counts": {
                split: {
                    label: kept_counts[(split, label)]
                    for label in sorted(EXPECTED_CLASSES)
                }
                for split in ("train", "val", "test")
            },
        }

        with (staging_path / "manifest.csv").open(
            "w",
            encoding="utf-8",
            newline="",
        ) as manifest_file:
            fieldnames = [
                "source_path",
                "label",
                "participant",
                "split",
                "sha256",
                "status",
                "output_path",
                "duplicate_of",
            ]
            writer = csv.DictWriter(manifest_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(manifest_rows)

        with (staging_path / "dataset_report.json").open(
            "w",
            encoding="utf-8",
        ) as report_file:
            json.dump(report, report_file, indent=2)
            report_file.write(os.linesep)

        shutil.copytree(staging_path, output_path)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Create a signer-separated, duplicate-free YOLO classification "
            "dataset from the nested ASL-HG processed ZIP."
        )
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=DEFAULT_ARCHIVE_PATH,
        help="Path to the outer ASL-HG ZIP archive.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="New output directory; an existing directory is never overwritten.",
    )
    arguments = parser.parse_args()

    report = prepare_yolo_dataset(arguments.archive, arguments.output)
    print(f"Source images: {report['source_images']}")
    print(f"Images kept: {report['kept_images']}")
    print(f"Exact duplicate copies removed: {report['duplicate_copies_removed']}")
    print(f"YOLO classification dataset: {report['output_dataset']}")
    print("Signer split: P1-P7 train, P8 validation, P9-P10 test")
    for split, counts in report["class_counts"].items():
        print(f"{split}: {sum(counts.values())} images across 36 classes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
