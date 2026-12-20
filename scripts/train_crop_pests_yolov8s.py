"""
Skrip terpisah untuk mengunduh dataset Kaggle AgroPest-12 (`rupankarmajumdar/crop-pests-dataset`)
melalui `kagglehub`, menyiapkan `data_crop_pests.yaml` ber-path absolut, mengaudit struktur
split YOLO, dan melatih model Object Detection `YOLOv8s`.

Skrip ini terpisah dari aplikasi SafeVision APD (`app.py`) agar kedua eksperimen tidak saling
memengaruhi.

Contoh pemakaian:
    # 1. Unduh & audit dataset saja (cepat, cocok untuk verifikasi di CI/GitHub Actions)
    python scripts/train_crop_pests_yolov8s.py --download-only

    # 2. Training penuh YOLOv8s (disarankan pada lingkungan GPU seperti Kaggle/Colab)
    python scripts/train_crop_pests_yolov8s.py --epochs 60 --imgsz 640 --batch 16
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml

DATASET_SLUG = "rupankarmajumdar/crop-pests-dataset"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_OUTPUT_DIR = Path("runs") / "crop_pests_yolov8s"


def download_crop_pests_dataset(dataset_slug: str = DATASET_SLUG) -> Path:
    """Mengunduh versi terbaru dataset Kaggle melalui CDN/API `kagglehub`."""
    # Hapus variabel env Kaggle yang kosong (mis. dari GitHub Secrets yang belum diisi)
    # agar kagglehub tetap dapat mengunduh dataset publik secara anonim tanpa error auth.
    for env_key in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        if env_key in os.environ and not os.environ[env_key].strip():
            os.environ.pop(env_key, None)

    import kagglehub

    dataset_path = Path(kagglehub.dataset_download(dataset_slug)).resolve()
    print(f"Path to dataset files: {dataset_path}")
    return dataset_path


def find_source_yaml(dataset_root: Path) -> Path | None:
    """Mencari berkas `data.yaml` (atau file `.yaml` dataset) di dalam direktori hasil unduhan."""
    direct = dataset_root / "data.yaml"
    if direct.is_file():
        return direct

    named_matches = sorted(dataset_root.rglob("data.yaml"))
    if named_matches:
        return named_matches[0]

    yaml_matches = sorted(dataset_root.rglob("*.yaml"))
    return yaml_matches[0] if yaml_matches else None


def _find_split_image_dir(base_dir: Path, split_aliases: tuple[str, ...]) -> Path | None:
    """Mencari direktori gambar untuk suatu split (`train`, `valid`/`val`, atau `test`)."""
    candidates: list[Path] = []
    for alias in split_aliases:
        candidates.extend(
            [
                base_dir / alias / "images",
                base_dir / "images" / alias,
                base_dir / alias,
            ]
        )

    for candidate in candidates:
        if candidate.is_dir() and any(
            p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in candidate.iterdir()
        ):
            return candidate.resolve()

    # Fallback pencarian bertingkat bila dataset dibungkus subfolder tambahan
    for alias in split_aliases:
        for found in sorted(base_dir.rglob(alias)):
            if not found.is_dir():
                continue
            img_sub = found / "images"
            target = img_sub if img_sub.is_dir() else found
            if any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in target.iterdir()):
                return target.resolve()

    return None


def _count_files(directory: Path | None, extensions: set[str]) -> int:
    """Menghitung jumlah berkas dengan ekstensi tertentu di dalam direktori."""
    if directory is None or not directory.is_dir():
        return 0
    return sum(
        1 for item in directory.iterdir() if item.is_file() and item.suffix.lower() in extensions
    )


def _infer_labels_dir(images_dir: Path | None) -> Path | None:
    """Menentukan direktori label `.txt` yang berpasangan dengan direktori gambar YOLO."""
    if images_dir is None:
        return None
    if images_dir.name == "images":
        sibling = images_dir.parent / "labels"
        if sibling.is_dir():
            return sibling
    if images_dir.parent.name == "images":
        alt = images_dir.parent.parent / "labels" / images_dir.name
        if alt.is_dir():
            return alt
    return None


def normalize_class_names(raw_names: Any) -> list[str]:
    """Menormalisasi field `names` dari `data.yaml` (list maupun dict) menjadi list terurut."""
    if isinstance(raw_names, dict):
        return [str(raw_names[k]) for k in sorted(raw_names, key=lambda x: int(x))]
    if isinstance(raw_names, list):
        return [str(item) for item in raw_names]
    return []


def prepare_yolo_dataset_config(
    dataset_root: Path,
    output_yaml: Path,
) -> dict[str, Any]:
    """
    Membuat berkas `data_crop_pests.yaml` dengan path absolut yang kompatibel lintas OS
    sekaligus mengembalikan ringkasan audit split gambar & label YOLO.
    """
    source_yaml = find_source_yaml(dataset_root)
    raw_cfg: dict[str, Any] = {}
    search_root = dataset_root

    if source_yaml is not None:
        with source_yaml.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
            if isinstance(loaded, dict):
                raw_cfg = loaded
        search_root = source_yaml.parent

    train_dir = _find_split_image_dir(search_root, ("train",))
    val_dir = _find_split_image_dir(search_root, ("valid", "val"))
    test_dir = _find_split_image_dir(search_root, ("test",))

    if train_dir is None or val_dir is None:
        raise FileNotFoundError(
            f"Struktur split YOLO (`train/` dan `valid/` atau `val/`) tidak ditemukan di {dataset_root}"
        )

    class_names = normalize_class_names(raw_cfg.get("names"))
    nc = int(raw_cfg.get("nc", len(class_names))) if class_names else int(raw_cfg.get("nc", 0))

    normalized_cfg: dict[str, Any] = {
        "path": str(search_root.resolve()),
        "train": str(train_dir),
        "val": str(val_dir),
    }
    if test_dir is not None:
        normalized_cfg["test"] = str(test_dir)
    if nc > 0:
        normalized_cfg["nc"] = nc
    if class_names:
        normalized_cfg["names"] = class_names

    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    with output_yaml.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(normalized_cfg, handle, sort_keys=False, allow_unicode=True)

    splits_summary = {}
    for split_name, img_dir in (("train", train_dir), ("val", val_dir), ("test", test_dir)):
        lbl_dir = _infer_labels_dir(img_dir)
        splits_summary[split_name] = {
            "images_dir": str(img_dir) if img_dir else None,
            "labels_dir": str(lbl_dir) if lbl_dir else None,
            "images": _count_files(img_dir, IMAGE_EXTENSIONS),
            "labels": _count_files(lbl_dir, {".txt"}),
        }

    return {
        "dataset_slug": DATASET_SLUG,
        "dataset_root": str(dataset_root),
        "source_yaml": str(source_yaml) if source_yaml else None,
        "generated_yaml": str(output_yaml.resolve()),
        "nc": nc,
        "names": class_names,
        "splits": splits_summary,
    }


def resolve_training_device(requested_device: str) -> str:
    """Memilih perangkat training secara otomatis (`0` jika GPU CUDA tersedia, selain itu `cpu`)."""
    if requested_device != "auto":
        return requested_device
    import torch

    return "0" if torch.cuda.is_available() else "cpu"


def train_yolov8s_detector(
    data_yaml: Path,
    *,
    weights: str = "yolov8s.pt",
    epochs: int = 60,
    imgsz: int = 640,
    batch: int = 16,
    patience: int = 10,
    seed: int = 42,
    workers: int = 2,
    device: str = "auto",
    project_dir: Path = DEFAULT_OUTPUT_DIR,
    run_name: str = "train",
) -> Path:
    """Melatih model Object Detection YOLOv8s menggunakan Ultralytics."""
    from ultralytics import YOLO

    resolved_device = resolve_training_device(device)
    use_amp = resolved_device != "cpu"

    print(
        f"Memulai training YOLOv8s | data={data_yaml} | epochs={epochs} | "
        f"imgsz={imgsz} | batch={batch} | device={resolved_device}"
    )

    model = YOLO(weights)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,
        seed=seed,
        deterministic=True,
        device=resolved_device,
        workers=workers,
        amp=use_amp,
        cache=False,
        plots=True,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
    )

    save_dir = Path(getattr(results, "save_dir", project_dir / run_name)).resolve()
    best_pt = save_dir / "weights" / "best.pt"
    print(f"Training selesai. Direktori output: {save_dir}")
    if best_pt.is_file():
        print(f"Checkpoint terbaik tersimpan di: {best_pt}")
    return save_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unduh dataset AgroPest-12 via kagglehub dan latih model YOLOv8s Object Detection."
    )
    parser.add_argument(
        "--dataset",
        default=DATASET_SLUG,
        help="Slug dataset Kaggle untuk kagglehub (default: rupankarmajumdar/crop-pests-dataset).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Direktori penyimpanan config YAML hasil normalisasi & output training.",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Hanya unduh dataset, buat data_crop_pests.yaml, dan tampilkan ringkasan audit tanpa training.",
    )
    parser.add_argument("--weights", default="yolov8s.pt", help="Bobot awal YOLOv8 (default: yolov8s.pt).")
    parser.add_argument("--epochs", type=int, default=60, help="Jumlah epoch training (default: 60).")
    parser.add_argument("--imgsz", type=int, default=640, help="Resolusi input gambar (default: 640).")
    parser.add_argument("--batch", type=int, default=16, help="Ukuran batch training (default: 16).")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (default: 10).")
    parser.add_argument("--seed", type=int, default=42, help="Seed reproduksibilitas (default: 42).")
    parser.add_argument("--workers", type=int, default=2, help="Jumlah dataloader worker (default: 2).")
    parser.add_argument(
        "--device",
        default="auto",
        help="Perangkat training: 'auto', 'cpu', atau indeks GPU mis. '0' (default: auto).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = download_crop_pests_dataset(args.dataset)
    generated_yaml = args.output_dir / "data_crop_pests.yaml"
    summary = prepare_yolo_dataset_config(dataset_root, generated_yaml)

    summary_path = args.output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Ringkasan Dataset AgroPest-12 (YOLO Object Detection) ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.download_only:
        print("\nMode --download-only aktif: unduh & verifikasi dataset selesai.")
        return

    train_yolov8s_detector(
        generated_yaml,
        weights=args.weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        seed=args.seed,
        workers=args.workers,
        device=args.device,
        project_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
