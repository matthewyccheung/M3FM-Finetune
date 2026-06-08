#!/usr/bin/env python
import argparse
import ast
import csv
import hashlib
import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd


def parse_list(value):
    if value is None or value == "":
        return None
    return ast.literal_eval(value)


def stable_split(key, train=0.70, val=0.15):
    value = int(hashlib.md5(str(key).encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if value < train:
        return "train"
    if value < train + val:
        return "val"
    return "test"


def load_converted_cts(status_csv):
    rows = []
    with Path(status_csv).open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["status"] in {"converted", "skipped_existing"} and row["modality"] == "CT" and row["npy_path"]:
                row["shape_list"] = parse_list(row["shape"])
                row["pixel_size_list"] = parse_list(row["pixel_size"])
                rows.append(row)
    return rows


def choose_one_series_per_patient(rows):
    selected = {}
    for row in rows:
        patient = row["patient_id"]
        slices = row["shape_list"][0] if row["shape_list"] else 0
        current = selected.get(patient)
        if current is None or slices > (current["shape_list"][0] if current["shape_list"] else 0):
            selected[patient] = row
    return list(selected.values())


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("{} rows -> {}".format(len(rows), path), flush=True)


def nsclc_clinical_text(row, include_histology=True, include_stage=True):
    parts = []
    if pd.notna(row.get("age")):
        parts.append("The patient is {:.1f} years old.".format(float(row["age"])))
    if pd.notna(row.get("gender")):
        parts.append("Gender is {}.".format(str(row["gender"]).strip()))
    if include_histology and pd.notna(row.get("Histology")):
        parts.append("Histology is {}.".format(str(row["Histology"]).strip()))
    if include_stage:
        for col, label in [
            ("clinical.T.Stage", "clinical T stage"),
            ("Clinical.N.Stage", "clinical N stage"),
            ("Clinical.M.Stage", "clinical M stage"),
            ("Overall.Stage", "overall stage"),
        ]:
            if pd.notna(row.get(col)):
                parts.append("{} is {}.".format(label.capitalize(), str(row[col]).strip()))
    return " ".join(parts)


def build_nsclc(args):
    converted = choose_one_series_per_patient(load_converted_cts(args.nsclc_status_csv))
    by_patient = {row["patient_id"]: row for row in converted}
    clinical = pd.read_csv(args.nsclc_clinical_csv)
    rows_2yr = []
    rows_survival = []
    rows_event = []
    rows_histology = []
    rows_overall_stage = []
    histologies = sorted(x for x in clinical["Histology"].dropna().unique())
    histology_map = {name: i for i, name in enumerate(histologies)}
    stages = sorted(x for x in clinical["Overall.Stage"].dropna().unique())
    overall_stage_map = {name: i for i, name in enumerate(stages)}

    for _, clin in clinical.iterrows():
        patient = str(clin["PatientID"])
        ct = by_patient.get(patient)
        if ct is None:
            continue
        survival_time = float(clin["Survival.time"])
        event = int(clin["deadstatus.event"])
        base = {
            "case_id": patient,
            "split": stable_split(patient),
            "ct_path": ct["npy_path"],
            "pixel_size": json.dumps(ct["pixel_size_list"]),
            "clinical_txt": nsclc_clinical_text(clin),
        }

        rows_event.append({
            **base,
            "question": "Did this patient die during the available follow-up period?",
            "label": event,
        })

        if event == 1 and survival_time <= 730:
            rows_2yr.append({
                **base,
                "question": "Will this patient die within two years after the pretreatment CT?",
                "label": 1,
            })
        elif survival_time > 730:
            rows_2yr.append({
                **base,
                "question": "Will this patient die within two years after the pretreatment CT?",
                "label": 0,
            })

        labels = []
        masks = []
        for year in range(1, 7):
            threshold = 365 * year
            if event == 1 and survival_time <= threshold:
                labels.append(1)
                masks.append(1)
            elif survival_time > threshold:
                labels.append(0)
                masks.append(1)
            else:
                labels.append(0)
                masks.append(0)
        if any(masks):
            rows_survival.append({
                **base,
                "question": "Predict the overall survival risk over six years.",
                "label": json.dumps(labels),
                "label_mask": json.dumps(masks),
            })

        histology = clin.get("Histology")
        if pd.notna(histology):
            rows_histology.append({
                **base,
                "clinical_txt": nsclc_clinical_text(clin, include_histology=False),
                "question": "What is the lung cancer histology?",
                "label": histology_map[histology],
            })

        overall_stage = clin.get("Overall.Stage")
        if pd.notna(overall_stage):
            rows_overall_stage.append({
                **base,
                "clinical_txt": nsclc_clinical_text(clin, include_stage=False),
                "question": "What is the overall clinical stage of this lung cancer?",
                "label": overall_stage_map[overall_stage],
            })

    fields = ["case_id", "split", "ct_path", "pixel_size", "clinical_txt", "question", "label"]
    write_csv(args.out_dir / "nsclc_2yr_mortality.csv", rows_2yr, fields)
    write_csv(args.out_dir / "nsclc_followup_death_event.csv", rows_event, fields)
    write_csv(args.out_dir / "nsclc_histology.csv", rows_histology, fields)
    write_csv(args.out_dir / "nsclc_overall_stage.csv", rows_overall_stage, fields)
    write_csv(args.out_dir / "nsclc_6yr_survival.csv", rows_survival, fields + ["label_mask"])
    (args.out_dir / "nsclc_histology_label_map.json").write_text(json.dumps(histology_map, indent=2) + "\n")
    (args.out_dir / "nsclc_overall_stage_label_map.json").write_text(
        json.dumps(overall_stage_map, indent=2) + "\n"
    )


def parse_lidc_xml_malignancy(xml_zip):
    ns = {"n": "http://www.nih.gov"}
    by_series = {}
    with zipfile.ZipFile(xml_zip) as zf:
        for name in zf.namelist():
            if not name.endswith(".xml"):
                continue
            try:
                root = ET.fromstring(zf.read(name))
            except ET.ParseError:
                continue
            series_el = root.find(".//n:SeriesInstanceUid", ns)
            if series_el is None or not series_el.text:
                continue
            values = []
            for el in root.findall(".//n:malignancy", ns):
                try:
                    values.append(int(el.text))
                except Exception:
                    pass
            if values:
                current = by_series.get(series_el.text, [])
                current.extend(values)
                by_series[series_el.text] = current
    return by_series


def build_lidc(args):
    converted = choose_one_series_per_patient(load_converted_cts(args.lidc_status_csv))
    by_patient = {row["patient_id"]: row for row in converted}
    by_series = {row["series_uid"]: row for row in converted}

    nodule_counts = pd.read_excel(args.lidc_nodule_counts_xlsx)
    nodule_counts = nodule_counts.rename(columns={
        nodule_counts.columns[0]: "PatientID",
        nodule_counts.columns[1]: "total_nodules",
        nodule_counts.columns[2]: "nodules_ge3mm",
        nodule_counts.columns[3]: "nodules_lt3mm",
    })
    diagnosis = pd.read_excel(args.lidc_diagnosis_xls)
    diagnosis_patient_col = diagnosis.columns[0]
    diagnosis_label_col = diagnosis.columns[1]
    malignancy_by_series = parse_lidc_xml_malignancy(args.lidc_xml_zip)

    rows_large_nodule = []
    rows_high_burden = []
    rows_diagnosis = []
    rows_xml_malignancy = []

    for _, item in nodule_counts.iterrows():
        patient = str(item["PatientID"])
        ct = by_patient.get(patient)
        if ct is None or pd.isna(item.get("nodules_ge3mm")):
            continue
        ge3 = int(item["nodules_ge3mm"])
        base = {
            "case_id": patient,
            "split": stable_split(patient),
            "ct_path": ct["npy_path"],
            "pixel_size": json.dumps(ct["pixel_size_list"]),
            "clinical_txt": "LIDC-IDRI chest CT.",
        }
        rows_large_nodule.append({
            **base,
            "question": "Does this CT contain at least one annotated pulmonary nodule measuring at least 3 mm?",
            "label": int(ge3 > 0),
        })
        rows_high_burden.append({
            **base,
            "question": "Does this CT contain three or more annotated pulmonary nodules measuring at least 3 mm?",
            "label": int(ge3 >= 3),
        })

    for _, item in diagnosis.iterrows():
        patient = str(item[diagnosis_patient_col])
        ct = by_patient.get(patient)
        if ct is None or pd.isna(item[diagnosis_label_col]):
            continue
        diagnosis_code = int(item[diagnosis_label_col])
        if diagnosis_code == 0:
            continue
        rows_diagnosis.append({
            "case_id": patient,
            "split": stable_split(patient),
            "ct_path": ct["npy_path"],
            "pixel_size": json.dumps(ct["pixel_size_list"]),
            "clinical_txt": "LIDC-IDRI chest CT.",
            "question": "Is the patient-level diagnosis malignant rather than benign?",
            "label": int(diagnosis_code in {2, 3}),
        })

    for series_uid, values in malignancy_by_series.items():
        ct = by_series.get(series_uid)
        if ct is None:
            continue
        max_malignancy = max(values)
        if max_malignancy == 3:
            continue
        rows_xml_malignancy.append({
            "case_id": ct["patient_id"],
            "split": stable_split(ct["patient_id"]),
            "ct_path": ct["npy_path"],
            "pixel_size": json.dumps(ct["pixel_size_list"]),
            "clinical_txt": "LIDC-IDRI chest CT.",
            "question": "Does this CT contain a nodule rated suspicious for malignancy by radiologists?",
            "label": int(max_malignancy >= 4),
        })

    fields = ["case_id", "split", "ct_path", "pixel_size", "clinical_txt", "question", "label"]
    write_csv(args.out_dir / "lidc_large_nodule_ge3mm.csv", rows_large_nodule, fields)
    write_csv(args.out_dir / "lidc_high_nodule_burden_ge3_ge3mm.csv", rows_high_burden, fields)
    write_csv(args.out_dir / "lidc_patient_diagnosis_malignant.csv", rows_diagnosis, fields)
    write_csv(args.out_dir / "lidc_xml_max_malignancy_binary.csv", rows_xml_malignancy, fields)


def main():
    parser = argparse.ArgumentParser(description="Build M3FM CSV manifests from converted public TCIA datasets.")
    parser.add_argument("--out-dir", type=Path, default=Path("/scratch/yc130/M3FM/manifests/public"))
    parser.add_argument("--nsclc-status-csv", type=Path)
    parser.add_argument("--nsclc-clinical-csv", type=Path, default=Path("/scratch/yc130/M3FM/raw/nsclc-radiomics/clinical/Lung1.clinical_-version-1-and-version2.csv"))
    parser.add_argument("--lidc-status-csv", type=Path)
    parser.add_argument("--lidc-nodule-counts-xlsx", type=Path, default=Path("/scratch/yc130/M3FM/raw/lidc-idri/metadata/lidc-idri-nodule-counts-6-23-2015.xlsx"))
    parser.add_argument("--lidc-diagnosis-xls", type=Path, default=Path("/scratch/yc130/M3FM/raw/lidc-idri/metadata/tcia-diagnosis-data-2012-04-20.xls"))
    parser.add_argument("--lidc-xml-zip", type=Path, default=Path("/scratch/yc130/M3FM/raw/lidc-idri/metadata/LIDC-XML-only.zip"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.nsclc_status_csv:
        build_nsclc(args)
    if args.lidc_status_csv:
        build_lidc(args)


if __name__ == "__main__":
    main()
