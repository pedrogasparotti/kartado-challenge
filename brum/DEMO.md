# Brumadinho Pipeline — Demo Guide

End-to-end walkthrough: run the YOLO building-detection pipeline and explore results in MLflow.

---

## Prerequisites

| Requirement | Version |
|-------------|---------|
| Python | 3.10+ |
| pip | 23+ |
| Git | any |

All other dependencies (PyTorch, Ultralytics, MLflow, GeoPandas, …) are installed in Step 1.

---

## 1 — Install dependencies

```bash
cd brum/
pip install -r requirements.txt
```

This installs all pinned packages including `mlflow==2.13.2` and `ultralytics==8.4.46`.

---

## 2 — Verify the test suite passes

```bash
pytest tests/ -v
```

Expected output (20 tests, all green):

```
tests/test_geo.py::test_extract_red_pixels_finds_known_red     PASSED
tests/test_geo.py::test_close_pixel_polygon_convex_hull        PASSED
tests/test_geo.py::test_geo_to_pixel_roundtrip                 PASSED
...
tests/test_postprocess.py::test_classify_buildings_all_inside  PASSED
...
20 passed in ~2s
```

---

## 3 — Run the full pipeline

```bash
python scripts/run_pipeline.py
```

The pipeline runs three stages automatically:

### Stage 1 — Ingest (Bronze)

Copies the 6 satellite PNGs and KML boundary file from `data/raw/` to `data/bronze/`, computing MD5 checksums for each.

```
====================================================
  STAGE 1 — INGEST (Bronze)
====================================================
[ingest] Copied 7 files to bronze
         img0   md5=3f4a…  png  2075x750
         img1   md5=9c1b…  png  2075x750
         ...
[ingest] KML parsed: 3 geometries
```

### Stage 2 — Load YOLO model

Loads `data/raw/geo_builds.pt` — a custom YOLO segmentation model trained on aerial building imagery.

```
====================================================
  STAGE 2 — LOAD YOLO MODEL
====================================================
[model] Loading .../data/raw/geo_builds.pt
[model] Loaded in 1.2s
```

### Stage 3 — Inference

Runs YOLO segmentation on each image, builds a pixel-space impact zone mask from the red boundary pixels using flood-fill, then classifies each detected building as **inside** or **outside** the impact zone.

```
====================================================
  STAGE 3 — INFERENCE (YOLO)
====================================================
Processing img0.png … 312 buildings (87 impact / 225 safe)
Processing img1.png … 289 buildings (201 impact / 88 safe)
...
```

Annotated PNGs are written to `results/`:
- Green overlay = building **outside** the impact zone (safe)
- Red overlay = building **inside** the mudflow impact zone

### Summary table

```
Image       Total  Impact    Safe
---------------------------------
img0.png      312      87     225
img1.png      289     201      88
img2.png      301     238      63
img3.png      318     214     104
img4.png      295      97     198
img5.png      307     243      64
---------------------------------
TOTAL        1822    1080     742
```

### MLflow logging

At the end of the run, all params, metrics, and artifacts are logged automatically:

```
[mlflow] Run logged → file:///…/brum/mlruns
[mlflow] Run ID     → a3f2c91d4e7b…

To explore results:  mlflow ui  →  http://127.0.0.1:5000
```

---

## 4 — Explore results in MLflow

```bash
mlflow ui
```

Open **http://127.0.0.1:5000** in your browser.

### Experiment: `brumadinho-yolo`

Click the experiment in the left sidebar, then open the **full-pipeline** run.

---

### Parameters tab

9 config values logged from `conf/config.yaml`:

| Parameter | Value |
|-----------|-------|
| `yolo_confidence_threshold` | 0.25 |
| `yolo_model` | `data/raw/geo_builds.pt` |
| `red_r_min` | 150 |
| `red_g_max` | 80 |
| `red_b_max` | 80 |
| `kml_lon_min` | -44.175 |
| `kml_lon_max` | -44.095 |
| `kml_lat_min` | -20.195 |
| `kml_lat_max` | -20.140 |

---

### Metrics tab

22 metrics total — per image and aggregates:

**Per-image** (× 6 images):

| Metric | Example (img0) |
|--------|---------------|
| `img0_total` | 312 |
| `img0_impact` | 87 |
| `img0_safe` | 225 |

**Aggregates:**

| Metric | Description |
|--------|-------------|
| `total_buildings` | Sum across all 6 images |
| `total_impact` | Buildings inside the impact zone |
| `total_safe` | Buildings outside the impact zone |
| `images_processed` | 6 |
| `bronze_files_ingested` | 7 (6 PNGs + 1 KML) |

---

### Artifacts tab

```
annotated_images/
    img0_annotated.png
    img1_annotated.png
    img2_annotated.png
    img3_annotated.png
    img4_annotated.png
    img5_annotated.png
yolo_model/
    MLmodel
    python_model.pkl
    artifacts/
        yolo_weights   ← geo_builds.pt copied here
```

Click any PNG to preview the annotated image directly in the browser.

---

### Models tab — `geo-builds-yolo`

The YOLO model is registered as an MLflow pyfunc model under **Models → geo-builds-yolo → Version 1**.

You can load it from any Python session:

```python
import mlflow.pyfunc
import pandas as pd

model = mlflow.pyfunc.load_model("models:/geo-builds-yolo/1")

result = model.predict(pd.DataFrame([{
    "image_path": "data/bronze/img0.png",
    "conf": 0.25,
}]))
print(result)
```

---

## Project structure (reference)

```
brum/
├── conf/config.yaml            ← thresholds, paths, KML bbox
├── data/
│   ├── raw/                    ← original PNGs, KML, geo_builds.pt
│   ├── bronze/                 ← MD5-verified copies (created at runtime)
│   ├── silver/footprints/      ← MS Building Footprints cache (optional pipeline)
│   └── gold/annotated/         ← alternative output dir
├── results/                    ← annotated PNGs (YOLO pipeline output)
├── scripts/
│   ├── run_pipeline.py         ← main entrypoint (this is what you run)
│   ├── pipeline_IA.py          ← YOLO inference + flood-fill zone mask
│   └── run_footprint_inference.py  ← alternative: catalog-projection pipeline
├── src/
│   ├── data/ingest.py          ← Bronze: MD5 copy + KML parsing
│   ├── data/geo.py             ← red pixel extraction, affine mapping, footprints
│   ├── inference/postprocess.py ← building classification (centroid + overlap)
│   └── viz/overlay.py          ← annotated image rendering
├── tests/                      ← unit tests (pytest)
├── mlruns/                     ← MLflow tracking (created at runtime)
├── presentation.html           ← auto-updated HTML gallery
└── requirements.txt
```

---

## Alternate pipeline — MS Building Footprints

A second, fully deterministic approach is available that requires no neural model at runtime. It downloads the Microsoft Global ML Building Footprints catalog for the Brumadinho AOI and projects them into pixel space using the red boundary pixels as control points.

```bash
python scripts/run_footprint_inference.py
```

> First run downloads ~30 MB from Azure (cached to `data/silver/footprints/211022203.geojsonl`). Subsequent runs use the cache.

This pipeline counts **pre-disaster buildings from the 2020–2021 catalog** rather than detecting them visually, giving higher absolute counts (~2300 per image) that reflect catalog coverage rather than image-visible structures.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `ModuleNotFoundError: mlflow` | Run `pip install -r requirements.txt` from `brum/` |
| `FileNotFoundError: geo_builds.pt` | Ensure `brum/data/raw/geo_builds.pt` exists (tracked in git — run `git lfs pull` if missing) |
| `mlflow ui` port already in use | `mlflow ui --port 5001` |
| YOLO prints `No objects detected` | Lower confidence: set `yolo_confidence_threshold: 0.10` in `conf/config.yaml` |
| Bronze dir permission error | Run from inside `brum/` — the script resolves all paths relative to the script location |
