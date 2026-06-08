#!/usr/bin/env python
import argparse
import csv
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


DEFAULT_BASE_URL = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage"


def parse_manifest(path):
    path = Path(path)
    metadata = {}
    series_uids = []
    in_series = False
    with path.open() as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if in_series:
                series_uids.append(line)
                continue
            if line == "ListOfSeriesToDownload=":
                in_series = True
                continue
            if "=" in line:
                key, value = line.split("=", 1)
                metadata[key] = value
    if not series_uids:
        raise ValueError("No series UIDs found in {}".format(path))
    return metadata, series_uids


def is_valid_zip(path):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path) as zf:
            return zf.testzip() is None
    except zipfile.BadZipFile:
        return False


def download_series(series_uid, zip_dir, session, base_url, retries, timeout, new_file_names):
    zip_dir = Path(zip_dir)
    zip_path = zip_dir / "{}.zip".format(series_uid)
    tmp_path = zip_dir / "{}.zip.tmp".format(series_uid)
    if is_valid_zip(zip_path):
        return {
            "series_uid": series_uid,
            "status": "skipped",
            "zip_path": str(zip_path),
            "bytes": zip_path.stat().st_size,
            "error": "",
        }

    params = {"SeriesInstanceUID": series_uid}
    if new_file_names:
        params["NewFileNames"] = "Yes"

    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            with session.get(base_url, params=params, stream=True, timeout=timeout) as response:
                response.raise_for_status()
                content_type = response.headers.get("Content-Type", "")
                if "zip" not in content_type.lower() and "application/octet-stream" not in content_type.lower():
                    text = response.content[:500].decode("utf-8", errors="replace")
                    raise RuntimeError("unexpected content type {}: {}".format(content_type, text))
                tmp_path.parent.mkdir(parents=True, exist_ok=True)
                with tmp_path.open("wb") as f:
                    for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
            if not is_valid_zip(tmp_path):
                raise RuntimeError("downloaded file is not a valid zip")
            tmp_path.replace(zip_path)
            return {
                "series_uid": series_uid,
                "status": "downloaded",
                "zip_path": str(zip_path),
                "bytes": zip_path.stat().st_size,
                "error": "",
            }
        except Exception as exc:
            last_error = "{}".format(exc)
            if tmp_path.exists():
                tmp_path.unlink()
            time.sleep(min(60, 2 ** attempt))

    return {
        "series_uid": series_uid,
        "status": "failed",
        "zip_path": str(zip_path),
        "bytes": 0,
        "error": last_error,
    }


def extract_zip(zip_path, extract_dir):
    zip_path = Path(zip_path)
    target = Path(extract_dir) / zip_path.stem
    done = target / ".extracted"
    if done.exists():
        return "skipped"
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target)
    done.write_text("ok\n")
    return "extracted"


def write_rows(path, rows):
    fieldnames = ["series_uid", "status", "zip_path", "bytes", "error"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Download TCIA/NBIA .tcia manifests without NBIA Data Retriever.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-series", type=int)
    parser.add_argument("--new-file-names", action="store_true", help="Ask NBIA to name files by acquisition/instance.")
    parser.add_argument("--extract", action="store_true", help="Extract each series zip after download.")
    args = parser.parse_args()

    metadata, series_uids = parse_manifest(args.manifest)
    if args.max_series:
        series_uids = series_uids[:args.max_series]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    zip_dir = args.out_dir / "zips"
    extract_dir = args.out_dir / "dicom"
    progress_csv = args.out_dir / "download_status.csv"
    (args.out_dir / "manifest_metadata.txt").write_text(
        "\n".join("{}={}".format(k, v) for k, v in sorted(metadata.items())) + "\n"
    )
    (args.out_dir / "series_uids.txt").write_text("\n".join(series_uids) + "\n")

    print("Manifest: {}".format(args.manifest), flush=True)
    print("Series: {}".format(len(series_uids)), flush=True)
    print("Output: {}".format(args.out_dir), flush=True)
    print("Base URL: {}".format(args.base_url), flush=True)

    rows = []
    downloaded = skipped = failed = extracted = 0
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=args.workers, pool_maxsize=args.workers)
    session.mount("https://", adapter)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                download_series,
                uid,
                zip_dir,
                session,
                args.base_url,
                args.retries,
                args.timeout,
                args.new_file_names,
            )
            for uid in series_uids
        ]
        for index, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            if row["status"] == "downloaded":
                downloaded += 1
                if args.extract:
                    extract_status = extract_zip(row["zip_path"], extract_dir)
                    if extract_status == "extracted":
                        extracted += 1
            elif row["status"] == "skipped":
                skipped += 1
            else:
                failed += 1
            rows.append(row)
            if index % 10 == 0 or row["status"] == "failed" or index == len(series_uids):
                total_gib = sum(r["bytes"] for r in rows) / 1024 ** 3
                print(
                    "done {}/{} downloaded={} skipped={} failed={} extracted={} {:.2f} GiB".format(
                        index, len(series_uids), downloaded, skipped, failed, extracted, total_gib
                    ),
                    flush=True,
                )
                write_rows(progress_csv, rows)

    write_rows(progress_csv, rows)
    if failed:
        print("Completed with {} failed series. See {}".format(failed, progress_csv), file=sys.stderr)
        sys.exit(2)
    print("Completed successfully. See {}".format(progress_csv), flush=True)


if __name__ == "__main__":
    main()
