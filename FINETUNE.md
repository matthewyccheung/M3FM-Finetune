# Fine-tuning M3FM

This repo now includes `finetune_m3fm.py`, a PyTorch fine-tuning entry point for the released M3FM weights. It supports:

- binary or multiclass classification tasks, such as CVD, pneumonitis, cancer subtype, adverse event, or treatment response
- six-bin survival/risk tasks using the same hazard-loss path as the released `cancer_risk` head
- reusing an existing released task head or initializing a new task head while loading the pretrained CT/text/task encoders

Install the original repo dependencies plus the tokenizer dependency:

```bash
pip install fairscale opencv-python matplotlib==3.7.1 regex
```

`fairscale` is still recommended for activation checkpointing, but the code now falls back to normal modules if it is unavailable.

## Scratch Layout

Use `/scratch/yc130/M3FM` for large files:

```bash
export M3FM_ASSETS_DIR=/scratch/yc130/M3FM
mkdir -p $M3FM_ASSETS_DIR/{manifests,ct_npy,runs}
```

The fine-tuning script defaults to this scratch directory on this machine. It expects the released tokenizer and model files under:

```text
/scratch/yc130/M3FM/demo_data/
  vocab.json
  merges.txt
  model_heart.pth
  model_cancer_risk.pth
```

Keep your converted CT arrays in `/scratch/yc130/M3FM/ct_npy`, manifests in `/scratch/yc130/M3FM/manifests`, and checkpoints in `/scratch/yc130/M3FM/runs`.

## Data Format

Create one CSV row per CT exam. Required columns:

```csv
case_id,split,ct_path,pixel_size,coords,clinical_txt,question,label
case001,train,/data/case001.npy,"[1.25,0.72,0.72]","[0,240,40,440,20,480]","The patient is 68 years old. Former smoker...","Is there any significant cardiovascular abnormality?",1
```

Column requirements:

- `ct_path`: path to a `.npy` or `.npz` CT volume. The array must be 3D in `[slices, height, width]` order and should already be converted to Hounsfield units.
- `pixel_size`: voxel spacing in millimeters as `[slice_spacing, row_spacing, col_spacing]`. You may instead provide `pixel_size_z,pixel_size_y,pixel_size_x`.
- `coords`: crop box in original CT index coordinates as `[z0,z1,y0,y1,x0,x1]`. If omitted, the script uses the full volume. For best results, use a lung, heart, or task-relevant ROI matching the target task.
- `clinical_txt`: free-text clinical summary. Include demographics, smoking history, disease history, family cancer history, and task-specific clinical variables when available.
- `question`: natural-language task prompt. You can omit this column if you pass `--question`.
- `label`: integer class id for classification, starting at `0`.
- `split`: usually `train`, `val`, or `test`. The script trains on `train` and validates on `val/valid/validation`.

For six-year risk/survival fine-tuning, use six binary labels and an optional mask:

```csv
case_id,split,ct_path,pixel_size,coords,clinical_txt,question,label,label_mask
case001,train,/data/case001.npy,"[1.25,0.72,0.72]","[0,240,40,440,20,480]","...","Predict the event risk over six years.","[0,0,1,1,1,1]","[1,1,1,1,1,1]"
```

You can also store those as separate columns and pass:

```bash
--label-columns y1,y2,y3,y4,y5,y6 --mask-columns m1,m2,m3,m4,m5,m6
```

## Image Requirements

The released tokenizer supports these crop sizes:

- `128,192,224` for the released heart/CVD config
- `128,448,320` for the released cancer-risk config
- `16,448,320` and `128,320,448` for other pretrained scales present in the model

The script crops your original CT using `coords`, resizes to `--crop-size`, clips HU values to `--hu-range`, normalizes to `[-1, 1]`, and embeds physical patch size from `pixel_size`. Do not feed screenshots, PNG slices, scout views, or non-HU arrays unless you intentionally retrain for that input distribution.

## Commands

Download the official demo assets and released weights if `demo_data/` is missing:

```bash
python finetune_m3fm.py \
  --manifest examples/heart_demo_manifest.csv \
  --assets-dir /scratch/yc130/M3FM \
  --download-demo-data \
  --dry-run
```

Fine-tune the released CVD/heart head:

```bash
python finetune_m3fm.py \
  --manifest /path/to/heart_manifest.csv \
  --assets-dir /scratch/yc130/M3FM \
  --config-file config_files/config_m3mf_heart.py \
  --weights /scratch/yc130/M3FM/demo_data/model_heart.pth \
  --task-name heart \
  --task-type classification \
  --num-classes 2 \
  --epochs 20 \
  --batch-size 1 \
  --lr 1e-5 \
  --trainable all \
  --amp \
  --output-dir /scratch/yc130/M3FM/runs/heart_finetune
```

Initialize a new binary task head from the released backbone:

```bash
python finetune_m3fm.py \
  --manifest /path/to/internal_manifest.csv \
  --assets-dir /scratch/yc130/M3FM \
  --config-file config_files/config_m3mf_heart.py \
  --weights /scratch/yc130/M3FM/demo_data/model_heart.pth \
  --task-name pneumonitis \
  --task-type classification \
  --question "Will this patient develop immunotherapy-induced pneumonitis?" \
  --num-classes 2 \
  --trainable all \
  --output-dir /scratch/yc130/M3FM/runs/pneumonitis
```

Fine-tune a custom six-year risk task:

```bash
python finetune_m3fm.py \
  --manifest /path/to/risk_manifest.csv \
  --assets-dir /scratch/yc130/M3FM \
  --config-file config_files/config_m3mf_cancer_risk.py \
  --weights /scratch/yc130/M3FM/demo_data/model_cancer_risk.pth \
  --task-name internal_risk \
  --task-type survival \
  --question "Predict the event risk over six years." \
  --label-columns y1,y2,y3,y4,y5,y6 \
  --mask-columns m1,m2,m3,m4,m5,m6 \
  --output-dir /scratch/yc130/M3FM/runs/internal_risk
```

For small internal datasets, start with `--trainable head_task` or `--trainable head`; then compare against `--trainable all`. Full fine-tuning of `m3fm_large` should be run on a CUDA GPU with batch size `1` and gradient accumulation if needed.

## NLST/Public Testing

The two files in `examples/` are one-case manifests matching the official NLST demo examples from the M3FM release:

- `examples/heart_demo_manifest.csv`
- `examples/cancer_risk_demo_manifest.csv`

Available local demo cases:

| Manifest | Task | Samples | CT file | Original CT shape | Label |
| --- | --- | ---: | --- | --- | --- |
| `examples/heart_demo_manifest.csv` | Cardiovascular abnormality classification | 1 | `demo_data/ct_npy/heart.npy` | `[154,512,512]` | class `1` |
| `examples/cancer_risk_demo_manifest.csv` | Six-year lung cancer risk | 1 | `demo_data/ct_npy/cancer_risk.npy` | `[145,512,512]` | six binary follow-up labels |

They are only smoke tests for formatting and code paths, not meaningful model validation or real fine-tuning. For a real NLST experiment, use an approved NLST data copy, convert each LDCT series to HU-valued `[slices,height,width]` NumPy arrays, provide voxel spacing and ROI boxes, and derive labels from the NLST clinical/follow-up tables.

Recommended public-data path:

- First use the official M3FM demo bundle for a smoke test. This verifies tokenizer files, weights, CT preprocessing, and label formatting.
- For a public full experiment, use NLST low-dose CTs from TCIA or IDC plus NLST clinical/follow-up tables from CDAS. The open TCIA/IDC imaging is enough to test image ingestion, but complete follow-up labels require a CDAS project approval.
- Do not download the complete NLST CT image collection onto `/scratch/yc130/M3FM`; it is over 10 TB. A more practical public experiment is the CDAS Lung Cancer Selection, about 870 GB before conversion, or a smaller custom TCIA/IDC subset.
- Avoid keeping both raw DICOM and converted `.npy` copies for large subsets unless scratch space is sufficient. Convert in batches and delete intermediates after verifying each manifest row.

## TCIA Download Without Sudo

The repository includes `scripts/download_tcia_manifest.py`, which reads a `.tcia` manifest and downloads each series with TCIA's public NBIA REST `getImage` endpoint. It does not require NBIA Data Retriever or sudo.

Example for NSCLC-Radiomics:

```bash
python scripts/download_tcia_manifest.py \
  --manifest /scratch/yc130/M3FM/NSCLC-Radiomics-Version-4-Oct-2020-NBIA-manifest.tcia \
  --out-dir /scratch/yc130/M3FM/raw/nsclc-radiomics \
  --workers 4 \
  --new-file-names
```

Monitor an active background download with:

```bash
tail -f /scratch/yc130/M3FM/logs/nsclc_radiomics_download.log
find /scratch/yc130/M3FM/raw/nsclc-radiomics/zips -maxdepth 1 -name '*.zip' | wc -l
du -sh /scratch/yc130/M3FM/raw/nsclc-radiomics
```
