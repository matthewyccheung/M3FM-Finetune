#!/usr/bin/env python
import argparse
import csv
import json
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk


def dicom_files(root):
    files = []
    for path in Path(root).rglob("*"):
        if path.is_file() and path.name != "LICENSE":
            files.append(path)
    return sorted(files)


def read_first_dicom(files):
    for path in files:
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
            if getattr(ds, "Modality", None):
                return path, ds
        except Exception:
            continue
    return None, None


def clean_name(value):
    value = str(value or "unknown")
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in value)


def read_ct_image(files):
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(path) for path in files])
    image = reader.Execute()
    array = sitk.GetArrayFromImage(image).astype(np.int16)
    spacing = image.GetSpacing()
    pixel_size = [float(spacing[2]), float(spacing[1]), float(spacing[0])]
    return array, pixel_size


def process_zip(zip_path, out_dir, tmp_root):
    zip_path = Path(zip_path)
    series_uid = zip_path.stem
    out_dir = Path(out_dir)
    tmp_root = Path(tmp_root)
    with tempfile.TemporaryDirectory(prefix="tcia_", dir=tmp_root) as tmp_dir:
        tmp_dir = Path(tmp_dir)
        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(tmp_dir)
        except Exception as exc:
            return {
                "series_uid": series_uid,
                "status": "bad_zip",
                "patient_id": "",
                "modality": "",
                "npy_path": "",
                "pixel_size": "",
                "shape": "",
                "zip_path": str(zip_path),
                "error": str(exc),
            }

        files = dicom_files(tmp_dir)
        first_path, ds = read_first_dicom(files)
        if ds is None:
            return {
                "series_uid": series_uid,
                "status": "no_dicom",
                "patient_id": "",
                "modality": "",
                "npy_path": "",
                "pixel_size": "",
                "shape": "",
                "zip_path": str(zip_path),
                "error": "no readable DICOM files",
            }
        modality = str(getattr(ds, "Modality", ""))
        patient_id = clean_name(getattr(ds, "PatientID", "unknown"))
        if modality != "CT":
            return {
                "series_uid": series_uid,
                "status": "skipped_non_ct",
                "patient_id": patient_id,
                "modality": modality,
                "npy_path": "",
                "pixel_size": "",
                "shape": "",
                "zip_path": str(zip_path),
                "error": "",
            }

        out_path = out_dir / "{}__{}.npy".format(patient_id, series_uid)
        meta_path = out_dir / "{}__{}.json".format(patient_id, series_uid)
        if out_path.exists() and meta_path.exists():
            try:
                array = np.load(out_path, mmap_mode="r")
                shape = list(array.shape)
                meta = json.loads(meta_path.read_text())
                return {
                    "series_uid": series_uid,
                    "status": "skipped_existing",
                    "patient_id": patient_id,
                    "modality": modality,
                    "npy_path": str(out_path),
                    "pixel_size": str(meta["pixel_size"]),
                    "shape": str(shape),
                    "zip_path": str(zip_path),
                    "error": "",
                }
            except Exception:
                out_path.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)

        try:
            array, pixel_size = read_ct_image(files)
            if array.ndim != 3:
                raise ValueError("expected 3D CT array, got {}".format(array.shape))
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_path, array)
            meta_path.write_text(
                "{\n"
                '  "patient_id": "%s",\n'
                '  "series_uid": "%s",\n'
                '  "modality": "%s",\n'
                '  "pixel_size": %s,\n'
                '  "shape": %s,\n'
                '  "zip_path": "%s"\n'
                "}\n" % (patient_id, series_uid, modality, pixel_size, list(array.shape), str(zip_path))
            )
            return {
                "series_uid": series_uid,
                "status": "converted",
                "patient_id": patient_id,
                "modality": modality,
                "npy_path": str(out_path),
                "pixel_size": str(pixel_size),
                "shape": str(list(array.shape)),
                "zip_path": str(zip_path),
                "error": "",
            }
        except Exception as exc:
            out_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            return {
                "series_uid": series_uid,
                "status": "failed",
                "patient_id": patient_id,
                "modality": modality,
                "npy_path": "",
                "pixel_size": "",
                "shape": "",
                "zip_path": str(zip_path),
                "error": str(exc),
            }


def write_status(path, rows):
    fields = ["series_uid", "status", "patient_id", "modality", "npy_path", "pixel_size", "shape", "zip_path", "error"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Convert TCIA per-series ZIP downloads to M3FM-ready CT .npy files.")
    parser.add_argument("--zip-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--status-csv", required=True, type=Path)
    parser.add_argument("--tmp-dir", type=Path, default=Path("/scratch/yc130/M3FM/tmp"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-zips", type=int)
    args = parser.parse_args()

    zips = sorted(args.zip_dir.glob("*.zip"))
    if args.max_zips:
        zips = zips[:args.max_zips]
    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("ZIPs: {}".format(len(zips)), flush=True)
    print("Output: {}".format(args.out_dir), flush=True)
    rows = []
    counts = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_zip, zip_path, args.out_dir, args.tmp_dir) for zip_path in zips]
        for index, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            counts[row["status"]] = counts.get(row["status"], 0) + 1
            if index % 20 == 0 or row["status"] == "failed" or index == len(zips):
                print("done {}/{} {}".format(index, len(zips), counts), flush=True)
                write_status(args.status_csv, rows)
    write_status(args.status_csv, rows)
    print("Completed {}".format(counts), flush=True)


if __name__ == "__main__":
    main()
