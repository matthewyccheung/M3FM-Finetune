#!/usr/bin/env python
import argparse
import csv
import html as html_lib
import json
import math
import os
import random
import re
import zipfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, build_opener

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_ASSETS_DIR = Path(os.environ["M3FM_ASSETS_DIR"]) if "M3FM_ASSETS_DIR" in os.environ else (
    Path("/scratch/yc130/M3FM") if Path("/scratch/yc130").exists() else REPO_ROOT
)
DEMO_FILE_ID = "1BqEtw6SXaqeh-deqRjihD7vy6j2HCmWa"
DEMO_URL = "https://drive.google.com/uc?export=download&id={}".format(DEMO_FILE_ID)

DEMO_ROWS = {
    "heart": {
        "ct_path": "demo_data/ct_npy/heart.npy",
        "pixel_size": [2.50, 0.57, 0.57],
        "coords": [52, 119, 120, 290, 189, 428],
        "clinical_txt": (
            "The patient is 64.0 years old. Gender is Female. Race is white. "
            "Ethnicity is neither hispanic nor latino. Height is 65.0 inches. "
            "Weight is 130.0 pounds. Education is high school graduate/ged. Former smoker. "
            "Smoking duration is 46.0 pack years. Smoking intensity is 20.0 cigarettes per day. "
            "1.0 years since quit smoking. The patient had hypertension diagnosed at 56.0 years old. "
            "The patient had pneumonia diagnosed at 61.0 years old. The patient had stroke diagnosed "
            "at 60.0 years old. Patient's mother have lung cancer."
        ),
        "question": "Is there any significant cardiovascular abnormality?",
        "label": "1",
    },
    "cancer_risk": {
        "ct_path": "demo_data/ct_npy/cancer_risk.npy",
        "pixel_size": [2.0, 0.53, 0.53],
        "coords": [7, 132, 112, 450, 233, 490],
        "clinical_txt": (
            "The patient is 68.0 years old. Gender is Female. Race is white. "
            "Ethnicity is neither hispanic nor latino. Height is 62.0 inches. Weight is 134.0 pounds. "
            "Education is associate degree/ some college. Current smoker. Smoking duration is 37.5 "
            "pack years. Smoking intensity is 15.0 cigarettes per day. The patient had diabetes "
            "diagnosed at 68.0 years old. The patient had hypertension diagnosed at 64.0 years old. "
            "Patient's brother(s) (including half-brothers) have lung cancer. Patient's mother have "
            "lung cancer."
        ),
        "question": "Predict the lung cancer risk over six years.",
        "label": "[1, 1, 1, 1, 1, 1]",
        "label_mask": "[1, 1, 1, 1, 1, 1]",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune M3FM on a CSV manifest of CT volumes, clinical text, and labels."
    )
    parser.add_argument("--manifest", type=Path, help="CSV manifest with one row per CT exam.")
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR,
                        help="Directory for large assets such as demo_data and downloaded weights.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ASSETS_DIR / "runs/m3fm_finetune")
    parser.add_argument("--config-file", type=Path, default=Path("config_files/config_m3mf_heart.py"))
    parser.add_argument("--weights", type=Path, help="Pretrained .pth file. Defaults to config model_weight.")
    parser.add_argument("--download-demo-data", action="store_true", help="Download/unzip official demo_data if missing.")
    parser.add_argument("--demo-data-zip", type=Path, default=Path("demo_data.zip"))
    parser.add_argument("--write-demo-manifest", type=Path, help="Write a one-case NLST demo manifest and exit.")
    parser.add_argument("--demo-task", choices=["heart", "cancer_risk"], default="heart")

    parser.add_argument("--task-name", help="Task key used by M3FM. Defaults to the config task.")
    parser.add_argument("--task-type", choices=["classification", "survival"], default="classification")
    parser.add_argument("--question", help="Prompt used when a manifest row has no question column.")
    parser.add_argument("--num-classes", type=int, default=2, help="Number of classes for classification tasks.")
    parser.add_argument("--class-weights", help="Comma/JSON list of class weights for classification loss.")
    parser.add_argument("--auto-class-weights", action="store_true",
                        help="Set inverse-frequency classification weights from the training split.")
    parser.add_argument("--max-followup", type=int, default=6, help="Follow-up bins for survival/cancer-risk labels.")
    parser.add_argument("--head-dim", type=int, help="Hidden width for a newly initialized task head.")
    parser.add_argument("--modalities", help="Override config modalities, e.g. img,txt,task or img,task.")

    parser.add_argument("--ct-column", default="ct_path")
    parser.add_argument("--clinical-column", default="clinical_txt")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--label-columns", help="Comma-separated label columns, useful for survival labels.")
    parser.add_argument("--mask-column", default="label_mask")
    parser.add_argument("--mask-columns", help="Comma-separated survival label-mask columns.")
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-splits", default="val,valid,validation")
    parser.add_argument("--default-pixel-size", help="Fallback z,y,x voxel size in mm, e.g. 1.0,0.7,0.7.")

    parser.add_argument("--crop-size", help="Override crop size S,H,W. Must match one tokenizer scale.")
    parser.add_argument("--cube-size", help="Override patch/cube size S,H,W.")
    parser.add_argument("--hu-range", help="Override HU clipping range, e.g. -135,225.")
    parser.add_argument("--text-max-length", type=int, default=160)
    parser.add_argument("--question-max-length", type=int, default=50)

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-steps", type=int, help="Stop after this many optimizer steps.")
    parser.add_argument("--trainable", choices=["all", "head", "head_task"], default="all")
    parser.add_argument("--selection-metric",
                        help="Validation metric used for best.pt. Defaults to AUROC for classification, mean AUROC for survival.")
    parser.add_argument("--selection-mode", choices=["min", "max"],
                        help="Whether lower or higher selection metric is better. Defaults from the metric.")
    parser.add_argument("--amp", action="store_true", help="Use CUDA mixed precision.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Load one manifest row and print tensor shapes only.")
    return parser.parse_args()


def parse_vector(value, cast=float, expected=None, name="value"):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        out = list(value)
    else:
        text = str(value).strip()
        if text == "":
            return None
        try:
            loaded = json.loads(text)
            out = loaded if isinstance(loaded, list) else [loaded]
        except json.JSONDecodeError:
            out = re.split(r"[,\s;|]+", text.strip("[]() "))
            out = [x for x in out if x != ""]
    out = [cast(x) for x in out]
    if expected is not None and len(out) != expected:
        raise ValueError("{} must contain {} values, got {}".format(name, expected, len(out)))
    return out


def resolve_path(path, base_dir=None, extra_dirs=None):
    if path is None:
        return None
    path = Path(path)
    if path.is_absolute():
        return path
    candidates = []
    if base_dir is not None:
        candidates.append(Path(base_dir) / path)
    for extra_dir in extra_dirs or []:
        candidates.append(Path(extra_dir) / path)
    candidates.append(REPO_ROOT / path)
    candidates.append(Path.cwd() / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def download_file_from_google_drive(file_id, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    opener = build_opener(HTTPCookieProcessor())
    url = "https://drive.google.com/uc?{}".format(urlencode({"export": "download", "id": file_id}))
    response = opener.open(url)
    content_disposition = response.headers.get("Content-Disposition", "")
    if "attachment" not in content_disposition.lower():
        html = response.read().decode("utf-8", errors="ignore")
        form_match = re.search(r'<form[^>]+id="download-form"[^>]+action="([^"]+)"', html)
        if form_match is not None:
            action = html_lib.unescape(form_match.group(1))
            params = {}
            for input_match in re.finditer(r"<input[^>]+>", html):
                tag = input_match.group(0)
                name_match = re.search(r'name="([^"]+)"', tag)
                value_match = re.search(r'value="([^"]*)"', tag)
                if name_match is not None:
                    params[html_lib.unescape(name_match.group(1))] = html_lib.unescape(
                        value_match.group(1) if value_match is not None else ""
                    )
            url = "{}?{}".format(action, urlencode(params))
        else:
            match = re.search(r"confirm=([0-9A-Za-z_]+)", html)
            if match is None and "quota" in html.lower():
                raise RuntimeError("Google Drive reports that the download quota has been exceeded.")
            if match is None:
                raise RuntimeError("Could not get a Google Drive confirmation token for {}".format(file_id))
            url = "https://drive.google.com/uc?{}".format(
                urlencode({"export": "download", "confirm": match.group(1), "id": file_id})
            )
        response = opener.open(url)

    total = int(response.headers.get("Content-Length", "0") or 0)
    downloaded = 0
    last_report = 0
    report_every = 256 * 1024 * 1024
    with destination.open("wb") as f:
        while True:
            chunk = response.read(16 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if downloaded - last_report >= report_every:
                if total:
                    print("Downloaded {:.1f}/{:.1f} GiB".format(
                        downloaded / 1024 ** 3, total / 1024 ** 3
                    ), flush=True)
                else:
                    print("Downloaded {:.1f} GiB".format(downloaded / 1024 ** 3), flush=True)
                last_report = downloaded
    return destination


def ensure_demo_data(download, zip_path, assets_dir):
    assets_dir = Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    demo_dir = assets_dir / "demo_data"
    required = [demo_dir / "vocab.json", demo_dir / "merges.txt"]
    if all(path.exists() for path in required):
        return
    if not download:
        raise FileNotFoundError(
            "demo_data/vocab.json and demo_data/merges.txt are required. "
            "Run with --download-demo-data or place the official demo_data directory under the repo root."
        )
    zip_path = resolve_path(zip_path, extra_dirs=[assets_dir]) if zip_path.exists() else assets_dir / zip_path.name
    if not zip_path.exists():
        print("Downloading official M3FM demo assets from {}".format(DEMO_URL), flush=True)
        download_file_from_google_drive(DEMO_FILE_ID, zip_path)
    print("Extracting {}".format(zip_path), flush=True)
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(assets_dir)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required demo assets after extraction: {}".format(", ".join(missing)))


def write_demo_manifest(path, task):
    row = DEMO_ROWS[task].copy()
    row["case_id"] = "{}_demo".format(task)
    row["split"] = "train"
    row["pixel_size"] = json.dumps(row["pixel_size"])
    row["coords"] = json.dumps(row["coords"])
    fieldnames = ["case_id", "split", "ct_path", "pixel_size", "coords", "clinical_txt", "question", "label"]
    if "label_mask" in row:
        fieldnames.append("label_mask")
    path = resolve_path(path, REPO_ROOT)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})
    print("Wrote {}".format(path))


def load_rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def row_value(row, names):
    for name in names:
        if name in row and str(row[name]).strip() != "":
            return row[name]
    return None


def split_rows(rows, args):
    if args.split_column not in rows[0]:
        return rows, []
    val_splits = {x.strip().lower() for x in args.val_splits.split(",") if x.strip()}
    train = []
    val = []
    for row in rows:
        split = str(row.get(args.split_column, "")).strip().lower()
        if split in val_splits:
            val.append(row)
        elif split == args.train_split.lower() or split == "":
            train.append(row)
    return train, val


def compute_class_weights(rows, label_column, num_classes):
    labels = [int(float(row[label_column])) for row in rows]
    counts = np.bincount(labels, minlength=num_classes)
    if np.any(counts[:num_classes] == 0):
        raise ValueError(
            "Cannot compute class weights: every class must appear in the training split, got counts {}".format(
                counts[:num_classes].tolist()
            )
        )
    total = float(sum(counts[:num_classes]))
    return [total / (num_classes * float(count)) for count in counts[:num_classes]]


def selection_settings(cli_args):
    metric = cli_args.selection_metric
    if metric is None:
        if cli_args.task_type == "survival":
            metric = "mean_auroc"
        elif cli_args.num_classes == 2:
            metric = "auroc"
        else:
            metric = "auroc_ovr_weighted"
    mode = cli_args.selection_mode
    if mode is None:
        mode = "min" if metric in {"loss", "val_loss"} else "max"
    return metric.removeprefix("val_"), mode


def is_better_metric(value, best, mode):
    if value is None:
        return False
    value = float(value)
    if not math.isfinite(value):
        return False
    if mode == "min":
        return value < best
    return value > best


def build_model_args(cli_args):
    from util import ConfigFile

    config_path = resolve_path(cli_args.config_file, REPO_ROOT)
    model_args = ConfigFile(str(config_path))
    if isinstance(model_args.modalities, str):
        model_args.modalities = [x.strip() for x in model_args.modalities.split(",") if x.strip()]
    if cli_args.modalities:
        model_args.modalities = [x.strip() for x in cli_args.modalities.split(",") if x.strip()]
    if cli_args.crop_size:
        model_args.crop_size = [int(x) for x in parse_vector(cli_args.crop_size, int, 3, "--crop-size")]
    if cli_args.cube_size:
        model_args.cube_size = [int(x) for x in parse_vector(cli_args.cube_size, int, 3, "--cube-size")]
    if cli_args.hu_range:
        model_args.hu_range = parse_vector(cli_args.hu_range, float, 2, "--hu-range")
    model_args.gpu = cli_args.gpu

    task_name = cli_args.task_name or model_args.data_name[0]
    model_args.data_name = [task_name]
    head_dim = cli_args.head_dim or getattr(model_args, "embed_dim", 1024)
    if cli_args.task_type == "survival":
        model_args.max_followup = cli_args.max_followup
        model_args.survival_task_names = [task_name]
        task_dim = cli_args.max_followup + 1
        loss_weight = [1.0, 1.0]
    else:
        task_dim = cli_args.num_classes
        loss_weight = parse_vector(cli_args.class_weights, float) if cli_args.class_weights else [1.0] * task_dim
        if len(loss_weight) != task_dim:
            raise ValueError("--class-weights length must equal --num-classes")

    model_args.head_dim_dict = {task_name: head_dim}
    model_args.task_dim_dict = {task_name: task_dim}
    model_args.num_head_dict = {task_name: 1}
    model_args.task_head_map_dict = {task_name: task_name}
    model_args.loss_weight_dict = {task_name: loss_weight}
    model_args.task_base_dict = {task_name: -1.0}
    model_args.model_weight = str(
        resolve_path(cli_args.weights, extra_dirs=[cli_args.assets_dir])
        if cli_args.weights else
        resolve_path(model_args.model_weight, extra_dirs=[cli_args.assets_dir])
    )
    return model_args


def load_ct_array(path):
    loaded = np.load(path)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        key = "ct" if "ct" in loaded.files else loaded.files[0]
        array = loaded[key]
    else:
        array = loaded
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    elif array.ndim == 4 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 3:
        raise ValueError("CT array must have shape [slices, height, width], got {}".format(array.shape))
    return array


class M3FMManifestDataset(Dataset):
    def __init__(self, rows, manifest_dir, cli_args, model_args):
        self.rows = rows
        self.manifest_dir = manifest_dir
        self.cli_args = cli_args
        self.model_args = model_args
        self.assets_dir = Path(cli_args.assets_dir)
        self.task_name = model_args.data_name[0]
        self.default_pixel_size = parse_vector(cli_args.default_pixel_size, float, 3, "--default-pixel-size")
        self.label_columns = (
            [x.strip() for x in cli_args.label_columns.split(",") if x.strip()]
            if cli_args.label_columns else None
        )
        self.mask_columns = (
            [x.strip() for x in cli_args.mask_columns.split(",") if x.strip()]
            if cli_args.mask_columns else None
        )

    def __len__(self):
        return len(self.rows)

    def _pixel_size(self, row):
        value = row_value(row, ["pixel_size", "spacing", "voxel_size"])
        if value is not None:
            return parse_vector(value, float, 3, "pixel_size")
        for names in [
            ("pixel_size_z", "pixel_size_y", "pixel_size_x"),
            ("spacing_z", "spacing_y", "spacing_x"),
            ("slice_spacing", "row_spacing", "col_spacing"),
        ]:
            values = [row.get(name, "") for name in names]
            if all(str(v).strip() != "" for v in values):
                return [float(v) for v in values]
        if self.default_pixel_size is not None:
            return self.default_pixel_size
        raise ValueError("Missing pixel size. Add pixel_size or pixel_size_z,pixel_size_y,pixel_size_x columns.")

    def _coords(self, row, shape):
        value = row_value(row, ["coords", "bbox"])
        if value is not None:
            return [int(round(x)) for x in parse_vector(value, float, 6, "coords")]
        for names in [("z0", "z1", "y0", "y1", "x0", "x1"), ("s0", "s1", "h0", "h1", "w0", "w1")]:
            values = [row.get(name, "") for name in names]
            if all(str(v).strip() != "" for v in values):
                return [int(round(float(v))) for v in values]
        return [0, shape[0], 0, shape[1], 0, shape[2]]

    def _labels(self, row):
        if self.cli_args.task_type == "survival":
            if self.label_columns:
                labels = [float(row[col]) for col in self.label_columns]
            else:
                labels = parse_vector(row.get(self.cli_args.label_column), float, self.cli_args.max_followup, "survival label")
            if self.mask_columns:
                mask = [float(row[col]) for col in self.mask_columns]
            else:
                mask_value = row.get(self.cli_args.mask_column, "")
                mask = parse_vector(mask_value, float, self.cli_args.max_followup, "label_mask") if mask_value else None
            if mask is None:
                mask = [1.0 if label >= 0 else 0.0 for label in labels]
            labels = [0.0 if mask_i == 0 else float(label) for label, mask_i in zip(labels, mask)]
            return (
                torch.tensor([labels], dtype=torch.float32),
                torch.tensor([mask], dtype=torch.float32),
            )
        label = int(float(row[self.cli_args.label_column]))
        if label < 0 or label >= self.cli_args.num_classes:
            raise ValueError("Classification label {} is outside [0, {})".format(label, self.cli_args.num_classes))
        return torch.tensor([[label]], dtype=torch.long), None

    def __getitem__(self, index):
        from data import crop_resize, normalize, to_tensor
        from util import get_sincos_size_embed, txt2embed

        row = self.rows[index]
        ct_path = resolve_path(row[self.cli_args.ct_column], self.manifest_dir, [self.assets_dir])
        ct = load_ct_array(ct_path)
        pixel_size = self._pixel_size(row)
        coords = self._coords(row, ct.shape)
        ct, pixel_size = crop_resize(ct, coords, pixel_size, self.model_args.crop_size)
        ct = normalize([ct], self.model_args.hu_range[0], self.model_args.hu_range[1])[0]
        ct = to_tensor([ct])[0]

        patch_size = self.model_args.cube_size
        sizes = np.array([[pixel_size[0] * patch_size[0],
                           pixel_size[1] * patch_size[1],
                           pixel_size[2] * patch_size[2]]])
        size_embed = get_sincos_size_embed(self.model_args.embed_dim, sizes)
        size_embed = torch.from_numpy(size_embed).to(torch.float32)

        question = row.get("question") or self.cli_args.question or DEMO_ROWS.get(self.task_name, {}).get("question")
        if not question:
            raise ValueError("Missing question. Add a question column or pass --question.")
        question_ids, question_mask = txt2embed(question, max_length=self.cli_args.question_max_length)
        txt = row.get(self.cli_args.clinical_column, "")
        txt_ids, txt_mask = txt2embed(txt, max_length=self.cli_args.text_max_length)
        labels, label_mask = self._labels(row)

        sample = {
            "data": ct,
            "questions": question,
            "questions_ids": torch.LongTensor(question_ids).unsqueeze(0),
            "questions_mask": torch.LongTensor(question_mask).unsqueeze(0),
            "data_size": torch.LongTensor(self.model_args.crop_size).unsqueeze(0),
            "txt_ids": torch.LongTensor(txt_ids).unsqueeze(0),
            "txt_mask": torch.LongTensor(txt_mask).unsqueeze(0),
            "size_embed": size_embed,
            "answers_dict": {self.task_name: labels},
            "clinical_txt": txt,
            "ct_path": str(ct_path),
            "data_name": [self.task_name],
        }
        if label_mask is not None:
            sample["label_mask"] = label_mask
        return sample


def collate_batch(batch):
    output = {
        "data": torch.stack([x["data"] for x in batch]),
        "questions_ids": torch.stack([x["questions_ids"] for x in batch]),
        "questions_mask": torch.stack([x["questions_mask"] for x in batch]),
        "data_size": torch.stack([x["data_size"] for x in batch]),
        "txt_ids": torch.stack([x["txt_ids"] for x in batch]),
        "txt_mask": torch.stack([x["txt_mask"] for x in batch]),
        "size_embed": torch.stack([x["size_embed"] for x in batch]),
        "data_name": [x["data_name"] for x in batch],
        "questions": [x["questions"] for x in batch],
        "clinical_txt": [x["clinical_txt"] for x in batch],
        "ct_path": [x["ct_path"] for x in batch],
        "answers_dict": {},
    }
    for key in batch[0]["answers_dict"]:
        output["answers_dict"][key] = torch.stack([x["answers_dict"][key] for x in batch])
    if "label_mask" in batch[0]:
        output["label_mask"] = torch.stack([x["label_mask"] for x in batch])
    return output


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_trainable(model, mode):
    if mode == "all":
        return
    for param in model.parameters():
        param.requires_grad = False
    prefixes = ["multi_task_head."]
    if mode == "head_task":
        prefixes += ["task_registers", "task_attention.", "cross_embedding_task."]
    for name, param in model.named_parameters():
        if any(name.startswith(prefix) for prefix in prefixes):
            param.requires_grad = True


def parameter_count(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def load_pretrained(model, weight_path):
    weight_path = Path(weight_path)
    if not weight_path.exists():
        raise FileNotFoundError("Pretrained weights not found: {}".format(weight_path))
    checkpoint = torch.load(weight_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        for key in ["model", "state_dict", "model_state_dict"]:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    state_dict = {}
    for key, value in checkpoint.items():
        if key.startswith("module."):
            key = key[len("module."):]
        state_dict[key] = value
    return model.load_state_dict(state_dict, strict=False)


def attach_device(batch, device, gpu):
    batch["device"] = str(device)
    batch["gpu"] = gpu
    return batch


def train_loss(model, batch, device, gpu):
    batch = attach_device(batch, device, gpu)
    loss, loss_dict, task_weight_dict = model(batch)
    return loss, loss_dict, task_weight_dict


def eval_batch(model, batch, device, gpu):
    batch = attach_device(batch, device, gpu)
    model.load_data(batch)
    embeds = model.pred_embeds(batch)
    logits = model.multi_task_head.pred_logits(embeds)
    loss, loss_dict, task_weight_dict = model.multi_task_head.loss(logits, batch)
    return loss, logits, batch


def evaluate(model, loader, task_name, task_type, device, gpu):
    model.eval()
    losses = []
    pred_all = []
    prob_all = []
    target_all = []
    survival_prob_all = []
    survival_target_all = []
    survival_mask_all = []
    with torch.no_grad():
        for batch in loader:
            loss, logits, loaded = eval_batch(model, batch, device, gpu)
            losses.append(float(loss.item()))
            if task_type == "classification":
                task_logits = logits[task_name].squeeze(1)
                probs = torch.softmax(task_logits, dim=1)
                pred = probs.argmax(dim=1)
                target = loaded["answers_dict"][task_name].reshape(-1)
                pred_all.append(pred.detach().cpu())
                prob_all.append(probs.detach().cpu())
                target_all.append(target.detach().cpu())
            elif task_type == "survival":
                probs = torch.sigmoid(logits[task_name]).squeeze(1)
                target = loaded["answers_dict"][task_name]
                mask = loaded.get("label_mask")
                survival_prob_all.append(probs.detach().cpu())
                survival_target_all.append(target.detach().cpu())
                if mask is not None:
                    survival_mask_all.append(mask.detach().cpu())
    metrics = {"loss": float(np.mean(losses)) if losses else math.nan}
    if task_type == "classification" and target_all:
        metrics.update(classification_metrics(
            torch.cat(target_all).numpy(),
            torch.cat(pred_all).numpy(),
            torch.cat(prob_all).numpy(),
        ))
    elif task_type == "survival" and survival_target_all:
        mask = torch.cat(survival_mask_all).numpy() if survival_mask_all else None
        metrics.update(survival_metrics(
            torch.cat(survival_target_all).numpy(),
            torch.cat(survival_prob_all).numpy(),
            mask,
        ))
    return metrics


def classification_metrics(target, pred, probs):
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        confusion_matrix,
        roc_auc_score,
    )

    metrics = {
        "accuracy": float(accuracy_score(target, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(target, pred)),
    }
    labels = sorted(set(int(x) for x in target.tolist()))
    if probs.shape[1] == 2:
        positive_prob = probs[:, 1]
        if len(labels) == 2:
            metrics["auroc"] = float(roc_auc_score(target, positive_prob))
            metrics["auprc"] = float(average_precision_score(target, positive_prob))
            tn, fp, fn, tp = confusion_matrix(target, pred, labels=[0, 1]).ravel()
            metrics["sensitivity"] = float(tp / max(1, tp + fn))
            metrics["specificity"] = float(tn / max(1, tn + fp))
        else:
            metrics["auroc"] = math.nan
            metrics["auprc"] = math.nan
            metrics["sensitivity"] = math.nan
            metrics["specificity"] = math.nan
    else:
        if len(labels) > 1:
            try:
                metrics["auroc_ovr_weighted"] = float(
                    roc_auc_score(target, probs, multi_class="ovr", average="weighted")
                )
            except ValueError:
                metrics["auroc_ovr_weighted"] = math.nan
            try:
                metrics["auprc_weighted"] = float(
                    average_precision_score(
                        np.eye(probs.shape[1])[target.astype(int)],
                        probs,
                        average="weighted",
                    )
                )
            except ValueError:
                metrics["auprc_weighted"] = math.nan
    return metrics


def survival_metrics(target, probs, mask=None):
    from sklearn.metrics import average_precision_score, roc_auc_score

    target = target.reshape(target.shape[0], -1)
    probs = probs.reshape(probs.shape[0], -1)
    if mask is None:
        mask = np.ones_like(target)
    else:
        mask = mask.reshape(target.shape)
    metrics = {}
    aucs = []
    auprcs = []
    for year in range(target.shape[1]):
        valid = mask[:, year] > 0
        if valid.sum() == 0 or len(set(target[valid, year].astype(int).tolist())) < 2:
            metrics["year{}_auroc".format(year + 1)] = math.nan
            metrics["year{}_auprc".format(year + 1)] = math.nan
            continue
        auroc = float(roc_auc_score(target[valid, year], probs[valid, year]))
        auprc = float(average_precision_score(target[valid, year], probs[valid, year]))
        metrics["year{}_auroc".format(year + 1)] = auroc
        metrics["year{}_auprc".format(year + 1)] = auprc
        aucs.append(auroc)
        auprcs.append(auprc)
    metrics["mean_auroc"] = float(np.mean(aucs)) if aucs else math.nan
    metrics["mean_auprc"] = float(np.mean(auprcs)) if auprcs else math.nan
    return metrics


def save_checkpoint(path, model, optimizer, epoch, step, model_args, cli_args, metrics):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "model_args": vars(model_args),
            "cli_args": vars(cli_args),
            "metrics": metrics,
        },
        path,
    )


def main():
    cli_args = parse_args()
    cli_args.assets_dir = Path(cli_args.assets_dir).expanduser().resolve()
    os.environ["M3FM_DEMO_DATA_DIR"] = str(cli_args.assets_dir / "demo_data")
    seed_everything(cli_args.seed)
    if cli_args.write_demo_manifest:
        write_demo_manifest(cli_args.write_demo_manifest, cli_args.demo_task)
        return
    if cli_args.manifest is None:
        raise SystemExit("--manifest is required unless --write-demo-manifest is used.")

    ensure_demo_data(cli_args.download_demo_data, cli_args.demo_data_zip, cli_args.assets_dir)
    model_args = build_model_args(cli_args)
    rows = load_rows(resolve_path(cli_args.manifest, Path.cwd()))
    if not rows:
        raise ValueError("Manifest is empty: {}".format(cli_args.manifest))
    train_rows, val_rows = split_rows(rows, cli_args)
    if not train_rows:
        raise ValueError("No training rows found in manifest.")
    task_name = model_args.data_name[0]
    if cli_args.auto_class_weights:
        if cli_args.task_type != "classification":
            raise ValueError("--auto-class-weights only applies to classification tasks.")
        weights = compute_class_weights(train_rows, cli_args.label_column, cli_args.num_classes)
        model_args.loss_weight_dict[task_name] = weights
        print("Auto class weights from training split: {}".format(
            ", ".join("{:.6g}".format(weight) for weight in weights)
        ), flush=True)
    manifest_dir = resolve_path(cli_args.manifest, Path.cwd()).parent

    train_dataset = M3FMManifestDataset(train_rows, manifest_dir, cli_args, model_args)
    val_dataset = M3FMManifestDataset(val_rows, manifest_dir, cli_args, model_args) if val_rows else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=cli_args.batch_size,
        shuffle=True,
        num_workers=cli_args.num_workers,
        pin_memory=torch.cuda.is_available() and not cli_args.cpu,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cli_args.batch_size,
        shuffle=False,
        num_workers=cli_args.num_workers,
        pin_memory=torch.cuda.is_available() and not cli_args.cpu,
        collate_fn=collate_batch,
    ) if val_dataset is not None else None

    if cli_args.dry_run:
        sample = next(iter(train_loader))
        shapes = {key: tuple(value.shape) for key, value in sample.items() if isinstance(value, torch.Tensor)}
        label_shapes = {key: tuple(value.shape) for key, value in sample["answers_dict"].items()}
        print("Dry run OK")
        print("Tensor shapes:", shapes)
        print("Label shapes:", label_shapes)
        print("Task:", model_args.data_name[0])
        print("Weights:", model_args.model_weight)
        return

    import models.m3fm as m3fm

    use_cuda = torch.cuda.is_available() and not cli_args.cpu
    device = torch.device("cuda:{}".format(cli_args.gpu) if use_cuda else "cpu")
    model = m3fm.__dict__[model_args.model](**vars(model_args))
    load_result = load_pretrained(model, model_args.model_weight)
    model.to(device)
    set_trainable(model, cli_args.trainable)
    total_params, trainable_params = parameter_count(model)
    print(
        "Loaded {} with {} missing and {} unexpected keys".format(
            model_args.model_weight, len(load_result.missing_keys), len(load_result.unexpected_keys)
        ),
        flush=True,
    )
    if load_result.missing_keys:
        print("First missing keys:", load_result.missing_keys[:10], flush=True)
    if load_result.unexpected_keys:
        print("First unexpected keys:", load_result.unexpected_keys[:10], flush=True)
    print("Device: {} | trainable params: {:,}/{:,}".format(device, trainable_params, total_params), flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cli_args.lr,
        weight_decay=cli_args.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=cli_args.amp and use_cuda)
    selection_metric, selection_mode = selection_settings(cli_args)
    best_val = float("inf") if selection_mode == "min" else -float("inf")
    global_step = 0
    cli_args.output_dir.mkdir(parents=True, exist_ok=True)
    print("Best-checkpoint selection: val_{} ({})".format(selection_metric, selection_mode), flush=True)

    for epoch in range(1, cli_args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = []
        for batch_index, batch in enumerate(train_loader, start=1):
            with torch.cuda.amp.autocast(enabled=cli_args.amp and use_cuda):
                loss, _, _ = train_loss(model, batch, device, cli_args.gpu)
                loss_for_backward = loss / cli_args.grad_accum_steps
            scaler.scale(loss_for_backward).backward()
            if batch_index % cli_args.grad_accum_steps == 0 or batch_index == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                running.append(float(loss.item()))
                if global_step % 10 == 0:
                    print("epoch {} step {} train_loss {:.5f}".format(
                        epoch, global_step, float(np.mean(running[-10:]))
                    ), flush=True)
                if cli_args.max_steps and global_step >= cli_args.max_steps:
                    break

        train_loss_epoch = float(np.mean(running)) if running else math.nan
        metrics = {"train_loss": train_loss_epoch}
        if val_loader is not None:
            val_metrics = evaluate(model, val_loader, model_args.data_name[0], cli_args.task_type, device, cli_args.gpu)
            metrics.update({"val_{}".format(key): value for key, value in val_metrics.items()})
            print("epoch {} train_loss {:.5f} val {}".format(epoch, train_loss_epoch, val_metrics), flush=True)
            selection_value = val_metrics.get(selection_metric)
            if is_better_metric(selection_value, best_val, selection_mode):
                best_val = float(selection_value)
                metrics["selection_metric"] = "val_{}".format(selection_metric)
                metrics["selection_value"] = best_val
                save_checkpoint(cli_args.output_dir / "best.pt", model, optimizer, epoch, global_step,
                                model_args, cli_args, metrics)
        else:
            print("epoch {} train_loss {:.5f}".format(epoch, train_loss_epoch), flush=True)
            save_checkpoint(cli_args.output_dir / "latest.pt", model, optimizer, epoch, global_step,
                            model_args, cli_args, metrics)

        if cli_args.max_steps and global_step >= cli_args.max_steps:
            break

    save_checkpoint(cli_args.output_dir / "final.pt", model, optimizer, epoch, global_step,
                    model_args, cli_args, metrics)
    print("Saved final checkpoint to {}".format(cli_args.output_dir / "final.pt"), flush=True)


if __name__ == "__main__":
    main()
