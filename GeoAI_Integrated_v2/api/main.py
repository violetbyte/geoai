"""
GeoAI FastAPI integration layer.

Frontend (GeoAI HTML)  ->  this API  ->  Python environmental-monitoring backend (src/)

The backend in src/ is used as-is. This file only:
  * receives band uploads over HTTP (size limits, GeoTIFF content checks),
  * converts integer DN bands (0-10000) to 0-1 reflectance, because src/ does not scale
    and the saved K4 normalisation is in reflectance units (the CRS is left unchanged:
    since the Dec 2026 backend update, src/ computes areas for UTM and lat/long alike),
  * stores scenes with create_upload_scene() and runs process_upload_batch() in a
    background worker, reporting the pipeline's [n/11] stage as progress,
  * turns run outputs (JSON reports + GeoTIFFs) into JSON summaries and PNG map layers.

Run from the project root (the folder containing src/):
    uvicorn api.main:app --reload --port 8000
Then open http://localhost:8000
"""

from __future__ import annotations

import io
import json
import re
import shutil
import sys
import tempfile
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
from rasterio.enums import Resampling
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from scipy.ndimage import label

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.acquisition.upload_handler import (  # noqa: E402
    UPLOAD_ROOT,
    create_upload_batch,
    create_upload_scene,
)
from src.acquisition.upload_pipeline import (  # noqa: E402
    process_upload_batch,
    validate_upload_batch,
)

# ---------------------------------------------------------------- config
RUNS_ROOT = PROJECT_ROOT / "outputs" / "runs"
STATE_ROOT = PROJECT_ROOT / "data" / "api_state"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
MAX_BAND_MB = 600                      # per-band upload limit
MAX_PREVIEW_PX = 1100                  # longest side of rendered PNG layers
BANDS = ("B02", "B03", "B04", "B08")
SAFE = re.compile(r"^[A-Za-z0-9_\-]+$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Thresholds mirrored from the backend so map layers match the reported numbers.
VEG_CLASSES = [(-1.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 1.01)]   # vegetation_analysis.THRESHOLDS
HABITAT_NDVI = 0.2                                                  # habitat_analysis.VEGETATION_THRESHOLD
CHANGE_T = 0.15                                                     # change_detection.NDVI/NDWI_CHANGE_THRESHOLD
WATER_NDWI = 0.0                                                    # water_analysis.WATER_NDWI_THRESHOLD

# K4 spectral groups, described from the saved model's centroids
# (de-normalised with normalization_report.json). They are spectral groups,
# not validated land-cover classes.
K4_GROUPS = [
    {"id": 1, "name": "Group 1 · moderate vegetation signature", "short": "Moderate veg.", "color": "#9bc45a",
     "centroid": {"NDVI": 0.45, "NDWI": -0.45}},
    {"id": 2, "name": "Group 2 · bright, low-NDVI (built-up / bare-like)", "short": "Bright / bare", "color": "#b08968",
     "centroid": {"NDVI": 0.15, "NDWI": -0.22}},
    {"id": 3, "name": "Group 3 · dense vegetation signature", "short": "Dense veg.", "color": "#1f7a4d",
     "centroid": {"NDVI": 0.68, "NDWI": -0.62}},
    {"id": 4, "name": "Group 4 · water-like signature", "short": "Water-like", "color": "#3a8fc2",
     "centroid": {"NDVI": -0.37, "NDWI": 0.48}},
]

STATE_ROOT.mkdir(parents=True, exist_ok=True)
RUNS_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="GeoAI API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten for deployment
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------- helpers

def safe_id(value: str, what: str = "id") -> str:
    if not value or not SAFE.match(value):
        raise HTTPException(400, f"Invalid {what}.")
    return value


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def batch_state_path(batch_id: str) -> Path:
    return STATE_ROOT / f"{safe_id(batch_id, 'batch id')}.json"


def load_batch(batch_id: str) -> dict:
    state = read_json(batch_state_path(batch_id))
    if not state:
        raise HTTPException(404, "Batch not found.")
    return state


def clean_scene_name(key: str) -> str:
    return re.sub(r"_?upload_\d{8}_\d{6}_[0-9a-f]{8}$", "", key) or key


def run_dir(run_id: str) -> Path:
    d = RUNS_ROOT / safe_id(run_id, "run id")
    if not d.is_dir():
        raise HTTPException(404, "Run not found.")
    return d


# ---------------------------------------------------------------- upload handling

async def save_upload(up: UploadFile, dest: Path) -> None:
    limit = MAX_BAND_MB * 1024 * 1024
    size = 0
    with open(dest, "wb") as fh:
        while chunk := await up.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"{up.filename}: larger than {MAX_BAND_MB} MB.")
            fh.write(chunk)
    if size == 0:
        raise HTTPException(400, f"{up.filename}: empty file.")


def check_and_prepare(src_path: Path, out_path: Path) -> dict:
    """Verify the file is a single-band georeferenced raster and write it as float32
    with NaN nodata, in its ORIGINAL CRS. Scales 0-10000 DN to 0-1 reflectance when the
    band median is above 2 (src/ does no reflectance scaling yet)."""
    try:
        src = rasterio.open(src_path)
    except Exception:
        raise HTTPException(400, "File is not a readable GeoTIFF.")
    with src:
        if src.count != 1:
            raise HTTPException(400, f"Expected a single-band raster, got {src.count} bands.")
        if src.crs is None:
            raise HTTPException(400, "Raster has no coordinate reference system.")
        data = src.read(1, masked=True).astype("float32")
        nodata_mask = np.ma.getmaskarray(data)
        arr = data.filled(np.nan)
        finite = arr[np.isfinite(arr)]
        scaled = False
        if finite.size and np.nanpercentile(finite, 50) > 2.0:   # DN / L2A integer scaling
            arr = arr / 10000.0
            scaled = True
        arr[nodata_mask] = np.nan
        profile = dict(driver="GTiff", count=1, dtype="float32", nodata=np.nan, compress="deflate",
                       crs=src.crs, transform=src.transform, width=src.width, height=src.height)
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(arr, 1)
        return {"crs": str(src.crs), "scaled_from_dn": scaled, "width": src.width, "height": src.height}


# ---------------------------------------------------------------- jobs

EXECUTOR = ThreadPoolExecutor(max_workers=1)   # the pipeline is not safe to run concurrently
JOBS_LOCK = threading.Lock()
STAGE_RE = re.compile(r"\[(\d+)/(\d+)\]\s*(.+)")


class StageTee(io.TextIOBase):
    """Captures the pipeline's print() output and turns '[n/11] NAME' into progress."""

    def __init__(self, batch_id: str, real):
        self.batch_id, self.real, self.buf = batch_id, real, ""

    def write(self, s):
        try:
            self.real.write(s)
        except Exception:
            pass
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            m = STAGE_RE.search(line)
            if m:
                update_job(self.batch_id, stage=int(m.group(1)), stages=int(m.group(2)),
                           stage_name=m.group(3).strip().title())
        return len(s)

    def flush(self):
        try:
            self.real.flush()
        except Exception:
            pass


def update_job(batch_id: str, **kw) -> dict:
    with JOBS_LOCK:
        state = read_json(batch_state_path(batch_id), {})
        job = state.setdefault("job", {})
        job.update(kw)
        job["updated_at"] = datetime.now().isoformat()
        write_json(batch_state_path(batch_id), state)
        return job


def run_job(batch_id: str) -> None:
    state = read_json(batch_state_path(batch_id))
    dates = {s["scene_key"]: s["date"] for s in state["scenes"] if s.get("date")}
    update_job(batch_id, status="RUNNING", stage=0, stages=11, stage_name="Validating upload")
    try:
        with redirect_stdout(StageTee(batch_id, sys.__stdout__)):
            result = process_upload_batch(state["batch_directory"], acquisition_dates=dates)
        pipeline = result.get("pipeline") or {}
        failed_scenes = []
        if result["status"] == "VALIDATION_FAILED":
            for s in (result.get("validation") or {}).get("scenes", []):
                if not s.get("valid"):
                    failed_scenes.append({"scene": clean_scene_name(s.get("scene", "")), "errors": s.get("errors", [])})
        update_job(batch_id, status=result["status"], run_id=pipeline.get("run_id"),
                   error=result.get("error"), validation_errors=failed_scenes,
                   stage=11 if pipeline else 0, stage_name="Done" if pipeline else "Stopped")
    except Exception as exc:  # pragma: no cover
        traceback.print_exc()
        update_job(batch_id, status="FAILED", error=f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------- run summaries

def scene_raster_paths(rd: Path, scene: str) -> dict:
    p = rd / "processed"
    return {
        **{b: p / "aligned" / scene / f"{b}.tif" for b in BANDS},
        "NDVI": p / "quality_controlled_indices" / scene / "NDVI.tif",
        "NDWI": p / "quality_controlled_indices" / scene / "NDWI.tif",
        "K4": rd / "predictions" / f"{scene}_features_K4_prediction.tif",
        "MASK": p / "quality_masks" / scene / "common_valid_mask.tif",
    }


def read_small(path: Path, max_px: int = MAX_PREVIEW_PX, categorical=False) -> np.ndarray:
    with rasterio.open(path) as src:
        k = max(1, int(np.ceil(max(src.width, src.height) / max_px)))
        shape = (max(1, src.height // k), max(1, src.width // k))
        a = src.read(1, out_shape=shape,
                     resampling=Resampling.nearest if categorical else Resampling.average,
                     masked=True)
        return np.ma.filled(a.astype("float32"), np.nan)


def raster_meta(path: Path) -> dict:
    from rasterio.warp import transform_bounds
    with rasterio.open(path) as s:
        b = s.bounds
        lb = transform_bounds(s.crs, "EPSG:4326", *b) if s.crs and s.crs.to_epsg() != 4326 else tuple(b)
        lat = (lb[1] + lb[3]) / 2
        px, py = abs(s.transform.a), abs(s.transform.e)
        if s.crs and s.crs.is_geographic:
            px, py = px * 111320 * np.cos(np.radians(lat)), py * 111320
        return {"crs": str(s.crs), "width": s.width, "height": s.height,
                "pixel_size_m": [round(float(px), 2), round(float(py), 2)],
                "bounds_lonlat": [round(v, 5) for v in lb],
                "center": [round(lat, 4), round((lb[0] + lb[2]) / 2, 4)]}


def patch_histogram(ndvi: np.ndarray, px_ha: float) -> dict:
    veg = np.isfinite(ndvi) & (ndvi >= HABITAT_NDVI)
    lab, n = label(veg, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:] * px_ha
    edges = [1, 10, 100]
    counts = [int((sizes < 1).sum()), int(((sizes >= 1) & (sizes < 10)).sum()),
              int(((sizes >= 10) & (sizes < 100)).sum()), int((sizes >= 100).sum())]
    return {"labels": ["<1 ha", "1–10 ha", "10–100 ha", ">100 ha"], "counts": counts, "edges_ha": edges}


def hotspots(change_tif: Path, px_ha: float, rows=5, cols=6) -> list:
    d = read_small(change_tif, 600)
    loss = np.isfinite(d) & (d <= -CHANGE_T)
    gain = np.isfinite(d) & (d >= CHANGE_T)
    h, w = d.shape
    # pixel area at preview scale: scale original px area by the decimation factor
    with rasterio.open(change_tif) as s:
        factor = (s.width * s.height) / float(w * h)
    out = []
    for r in range(rows):
        for c in range(cols):
            sl = (slice(r * h // rows, (r + 1) * h // rows), slice(c * w // cols, (c + 1) * w // cols))
            out.append({"row": r + 1, "col": c + 1,
                        "loss_ha": round(float(loss[sl].sum()) * factor * px_ha, 2),
                        "gain_ha": round(float(gain[sl].sum()) * factor * px_ha, 2)})
    out.sort(key=lambda x: -x["loss_ha"])
    return out[:5]


def build_summary(run_id: str) -> dict:
    rd = run_dir(run_id)
    cache = rd / "api_cache" / "summary.json"
    final = rd / "reports" / "final_environmental_report.json"
    if cache.exists() and final.exists() and cache.stat().st_mtime >= final.stat().st_mtime:
        return read_json(cache)
    rep = read_json(final)
    pipe = read_json(rd / "reports" / "pipeline_execution_summary.json", {})
    if not rep:
        raise HTTPException(409, "This run has no final report (it may have failed).")

    scenes = []
    for key, s in (rep.get("scene_summaries") or {}).items():
        paths = scene_raster_paths(rd, key)
        # generate_final_report merges per-scene entries from the K4 *training* baseline
        # reports (scene_001..006) into every run; keep only scenes processed in this run.
        if not paths["B04"].exists():
            continue
        veg = s.get("vegetation") or {}
        hab = s.get("habitat_single_scene") or {}
        px_ha = (hab.get("valid_area_ha") or 0) / veg["valid_pixels"] if veg.get("valid_pixels") else None
        k4 = None
        if paths["K4"].exists():
            with rasterio.open(paths["K4"]) as src:
                a = src.read(1)
            cnt = np.bincount(a.ravel(), minlength=5)[1:5]
            tot = int(cnt.sum()) or 1
            k4 = {"counts": [int(c) for c in cnt], "percent": [round(100 * c / tot, 2) for c in cnt],
                  "area_ha": [round(c * px_ha, 2) for c in cnt] if px_ha else None}
        meta = raster_meta(paths["B04"]) if paths["B04"].exists() else None
        patches = None
        if paths["NDVI"].exists() and px_ha:
            with rasterio.open(paths["NDVI"]) as src:
                nd = src.read(1, masked=True).filled(np.nan)
            patches = patch_histogram(nd, px_ha)
        scenes.append({
            "key": key, "name": clean_scene_name(key), "date": hab.get("date"),
            "meta": meta, "pixel_area_ha": px_ha,
            "vegetation": veg, "water": s.get("water"), "habitat": hab or None,
            "k4": k4, "patch_histogram": patches,
            "layers": ["rgb", "nir", "ndvi", "ndwi", "k4", "vegetation", "habitat", "patches", "water"],
        })
    scenes.sort(key=lambda x: (x["date"] or "9999", x["name"]))

    pairs = []
    for pkey, p in ((rep.get("temporal_analysis") or {}).get("pairs") or {}).items():
        sp = p.get("spectral_index_change") or {}
        area = p.get("change_area") or {}
        ch = rd / "change_detection" / "rasters" / pkey / "NDVI_change.tif"
        px_ha = (area.get("valid_comparison_area_ha") or 0) / sp["valid_pixels"] if sp.get("valid_pixels") else None
        pairs.append({
            "key": pkey,
            "earlier": sp.get("earlier_scene"), "later": sp.get("later_scene"),
            "earlier_date": sp.get("earlier_date"), "later_date": sp.get("later_date"),
            "days_between": sp.get("days_between"),
            "spectral": sp, "area": area, "habitat": p.get("habitat_indicators"),
            "hotspots": hotspots(ch, px_ha) if ch.exists() and px_ha else [],
        })
    pairs.sort(key=lambda x: (x["earlier_date"] or "", x["later_date"] or ""))

    summary = {
        "run_id": run_id,
        "status": (rep.get("pipeline") or {}).get("status") or pipe.get("status"),
        "generated_at": rep.get("generated_at"),
        "scene_count": len(scenes),
        "scenes": scenes,
        "pairs": pairs,
        "k4_groups": K4_GROUPS,
        "thresholds": {"vegetation_classes_ndvi": VEG_CLASSES, "habitat_ndvi": HABITAT_NDVI,
                       "change": CHANGE_T, "water_ndwi": WATER_NDWI},
        "limitations": rep.get("environmental_limitations") or [],
        "interpretation": rep.get("overall_interpretation"),
        "stages": {k: v.get("status") for k, v in (pipe.get("stages") or {}).items()},
    }
    write_json(cache, summary)
    return summary


# ---------------------------------------------------------------- PNG rendering

def stretch(a: np.ndarray) -> np.ndarray:
    f = a[np.isfinite(a)]
    if not f.size:
        return np.zeros_like(a)
    lo, hi = np.percentile(f, [2, 98])
    return np.clip((a - lo) / ((hi - lo) or 1), 0, 1)


def ramp(v: np.ndarray, stops) -> np.ndarray:
    """Interpolate colours. stops: [(value, (r,g,b)), ...]"""
    xs = [s[0] for s in stops]
    out = np.zeros(v.shape + (3,), dtype="float32")
    vv = np.nan_to_num(v, nan=xs[0])
    for i in range(3):
        out[..., i] = np.interp(vv, xs, [s[1][i] for s in stops])
    return out


def hex2rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def to_png(rgb: np.ndarray, valid: np.ndarray) -> bytes:
    rgba = np.zeros(rgb.shape[:2] + (4,), dtype="uint8")
    rgba[..., :3] = np.clip(rgb, 0, 255).astype("uint8")
    rgba[..., 3] = np.where(valid, 255, 0)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=True)
    return buf.getvalue()


def rgb_base(paths: dict, dim=1.0) -> np.ndarray:
    r, g, b = (stretch(read_small(paths[x])) for x in ("B04", "B03", "B02"))
    return np.dstack([r, g, b]) * 255 * dim


def render_scene_layer(rd: Path, scene: str, layer: str) -> bytes:
    p = scene_raster_paths(rd, scene)
    if not p["B04"].exists():
        raise HTTPException(404, "Scene not found in this run.")
    if layer == "rgb":
        img = rgb_base(p)
        return to_png(img, np.isfinite(read_small(p["B04"])))
    if layer == "nir":   # false colour B08-B04-B03
        r, g, b = (stretch(read_small(p[x])) for x in ("B08", "B04", "B03"))
        return to_png(np.dstack([r, g, b]) * 255, np.isfinite(read_small(p["B08"])))
    if layer in ("ndvi", "vegetation", "habitat", "patches"):
        nd = read_small(p["NDVI"])
        valid = np.isfinite(nd)
        if layer == "ndvi":
            img = ramp(nd, [(-0.4, (40, 90, 160)), (0.0, (200, 190, 160)), (0.2, (225, 200, 110)),
                            (0.4, (150, 200, 90)), (0.6, (50, 150, 70)), (0.9, (10, 80, 40))])
        elif layer == "vegetation":
            cols = [(176, 137, 104), (215, 205, 110), (125, 180, 80), (31, 122, 77)]
            img = np.zeros(nd.shape + (3,), "float32")
            for (lo, hi), c in zip(VEG_CLASSES, cols):
                img[(nd >= lo) & (nd < hi)] = c
        elif layer == "habitat":
            img = rgb_base(p, 0.28)
            img[nd >= HABITAT_NDVI] = (46, 170, 100)
        else:  # patches coloured by size, using this preview's own grid
            veg = valid & (nd >= HABITAT_NDVI)
            lab, n = label(veg, structure=np.ones((3, 3)))
            with rasterio.open(p["NDVI"]) as s:
                factor = (s.width * s.height) / float(nd.size)
            summ = next((x for x in build_summary(rd.name)["scenes"] if x["key"] == scene), None)
            px_ha = (summ or {}).get("pixel_area_ha") or 0.01
            size_ha = np.bincount(lab.ravel()) * factor * px_ha
            s_map = size_ha[lab]
            img = np.zeros(nd.shape + (3,), "float32") + (18, 26, 22)
            img[veg & (s_map < 10)] = (249, 115, 22)
            img[veg & (s_map >= 10) & (s_map < 100)] = (250, 204, 21)
            img[veg & (s_map >= 100)] = (46, 170, 100)
        return to_png(img, valid)
    if layer in ("ndwi", "water"):
        nw = read_small(p["NDWI"])
        valid = np.isfinite(nw)
        if layer == "ndwi":
            img = ramp(nw, [(-0.8, (120, 90, 50)), (-0.3, (210, 200, 170)), (0.0, (170, 210, 230)),
                            (0.4, (40, 120, 200)), (0.8, (10, 40, 120))])
        else:
            img = rgb_base(p, 0.3)
            img[nw > WATER_NDWI] = (58, 143, 194)
        return to_png(img, valid)
    if layer == "k4":
        k = read_small(p["K4"], categorical=True)
        img = np.zeros(k.shape + (3,), "float32")
        for g in K4_GROUPS:
            img[k == g["id"]] = hex2rgb(g["color"])
        return to_png(img, k > 0)
    raise HTTPException(400, f"Unknown layer '{layer}'.")


def render_pair_layer(rd: Path, pair: str, layer: str) -> bytes:
    base = rd / "change_detection" / "rasters" / pair
    if not base.is_dir():
        raise HTTPException(404, "Pair not found in this run.")
    if layer in ("ndvi_change", "ndwi_change"):
        d = read_small(base / ("NDVI_change.tif" if layer == "ndvi_change" else "NDWI_change.tif"))
        img = ramp(d, [(-0.5, (185, 28, 28)), (-CHANGE_T, (239, 120, 100)), (0, (235, 235, 230)),
                       (CHANGE_T, (120, 200, 130)), (0.5, (21, 128, 61))])
        return to_png(img, np.isfinite(d))
    if layer == "veg_change":
        d = read_small(base / "NDVI_change.tif")
        later = pair.split("_to_")[-1]
        p = scene_raster_paths(rd, later)
        g = read_small(p["B04"])
        if g.shape == d.shape:
            gray = stretch(g) * 255 * 0.45 + 40
        else:
            gray = np.full(d.shape, 90.0)
        img = np.dstack([gray, gray, gray])
        img[d <= -CHANGE_T] = (239, 68, 68)
        img[d >= CHANGE_T] = (34, 197, 94)
        return to_png(img, np.isfinite(d))
    raise HTTPException(400, f"Unknown layer '{layer}'.")


def cached_png(rd: Path, name: str, fn) -> Response:
    f = rd / "api_cache" / f"{name}.png"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(fn())
    return Response(f.read_bytes(), media_type="image/png",
                    headers={"Cache-Control": "public, max-age=86400"})


# ---------------------------------------------------------------- routes

@app.get("/health")
def health():
    from src.pipeline import MODEL_PATH, NORMALIZATION_PATH
    return {"status": "ok", "model_present": MODEL_PATH.exists(),
            "normalization_present": NORMALIZATION_PATH.exists(), "time": datetime.now().isoformat()}


@app.post("/api/v1/batches")
def new_batch(name: Optional[str] = Form(None)):
    b = create_upload_batch(name)
    state = {"batch_id": b["batch_id"], "batch_directory": b["batch_directory"],
             "created_at": b["created_at"], "scenes": [], "job": {"status": "NOT_STARTED"}}
    write_json(batch_state_path(b["batch_id"]), state)
    return {k: v for k, v in state.items() if k != "batch_directory"}


@app.get("/api/v1/batches/{batch_id}")
def get_batch(batch_id: str):
    s = load_batch(batch_id)
    return {k: v for k, v in s.items() if k != "batch_directory"}


@app.post("/api/v1/imagery")
async def upload_scene(
    batch_id: str = Form(...),
    scene_name: str = Form("scene"),
    acquisition_date: Optional[str] = Form(None),
    B02: UploadFile = File(...), B03: UploadFile = File(...),
    B04: UploadFile = File(...), B08: UploadFile = File(...),
):
    state = load_batch(batch_id)
    if state.get("job", {}).get("status") not in (None, "NOT_STARTED"):
        raise HTTPException(409, "This batch has already been processed; create a new batch.")
    if acquisition_date and not DATE_RE.match(acquisition_date):
        raise HTTPException(400, "acquisition_date must be YYYY-MM-DD.")
    files = {"B02": B02, "B03": B03, "B04": B04, "B08": B08}
    tmp = Path(tempfile.mkdtemp(prefix="geoai_up_"))
    try:
        prepared, notes = {}, {}
        for band, up in files.items():
            if Path(up.filename or "").suffix.lower() not in (".tif", ".tiff"):
                raise HTTPException(400, f"{band}: only .tif / .tiff files are accepted.")
            raw = tmp / f"raw_{band}.tif"
            await save_upload(up, raw)
            out = tmp / f"{band}.tif"
            notes[band] = check_and_prepare(raw, out)
            prepared[band] = str(out)
        stored = create_upload_scene(prepared, scene_name=scene_name, batch_dir=state["batch_directory"])
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, f"{type(exc).__name__}: {exc}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    entry = {"scene_key": stored["scene_key"], "name": clean_scene_name(stored["scene_key"]),
             "date": acquisition_date, "uploaded_at": stored["uploaded_at"], "processing_notes": notes}
    with JOBS_LOCK:
        state = load_batch(batch_id)
        state["scenes"].append(entry)
        write_json(batch_state_path(batch_id), state)
    return entry


@app.post("/api/v1/batches/{batch_id}/validate")
def validate(batch_id: str):
    s = load_batch(batch_id)
    v = validate_upload_batch(s["batch_directory"])
    return {"status": v["status"], "scene_count": v["scene_count"],
            "scenes": [{"scene": clean_scene_name(x.get("scene", "")), "status": x.get("status"),
                        "errors": x.get("errors", []), "warnings": x.get("warnings", [])} for x in v["scenes"]],
            "errors": v["errors"]}


@app.post("/api/v1/inference/{batch_id}")
def run_inference(batch_id: str):
    s = load_batch(batch_id)
    if not s["scenes"]:
        raise HTTPException(400, "Upload at least one scene first.")
    if s.get("job", {}).get("status") in ("QUEUED", "RUNNING"):
        return s["job"]
    job = update_job(batch_id, status="QUEUED", stage=0, stages=11, stage_name="Queued",
                     started_at=datetime.now().isoformat(), run_id=None, error=None)
    EXECUTOR.submit(run_job, batch_id)
    return job


@app.get("/api/v1/jobs/{batch_id}")
def job_status(batch_id: str):
    return load_batch(batch_id).get("job", {})


@app.get("/api/v1/runs")
def list_runs():
    out = []
    for d in sorted(RUNS_ROOT.glob("run_*"), reverse=True):
        p = read_json(d / "reports" / "pipeline_execution_summary.json")
        if not p:
            continue
        rep = read_json(d / "reports" / "final_environmental_report.json", {}) or {}
        dates = sorted(x.get("habitat_single_scene", {}).get("date") or ""
                       for x in (rep.get("scene_summaries") or {}).values())
        out.append({"run_id": d.name, "status": p.get("status"), "scene_count": p.get("scene_count"),
                    "dates": [x for x in dates if x], "created": d.name[4:19]})
    return out


@app.get("/api/v1/runs/{run_id}")
def run_summary(run_id: str):
    return build_summary(run_id)


@app.get("/api/v1/runs/{run_id}/scenes/{scene}/layers/{layer}.png")
def scene_layer(run_id: str, scene: str, layer: str):
    rd = run_dir(run_id)
    safe_id(scene, "scene"); safe_id(layer, "layer")
    return cached_png(rd, f"scene_{scene}_{layer}", lambda: render_scene_layer(rd, scene, layer))


@app.get("/api/v1/runs/{run_id}/pairs/{pair}/layers/{layer}.png")
def pair_layer(run_id: str, pair: str, layer: str):
    rd = run_dir(run_id)
    safe_id(pair, "pair"); safe_id(layer, "layer")
    return cached_png(rd, f"pair_{pair}_{layer}", lambda: render_pair_layer(rd, pair, layer))


REPORT_FILES = {
    "final.json": ("reports/final_environmental_report.json", "application/json"),
    "final.txt": ("reports/final_environmental_report.txt", "text/plain"),
    "pipeline.json": ("reports/pipeline_execution_summary.json", "application/json"),
    "vegetation.csv": ("vegetation_analysis/vegetation_analysis_summary.csv", "text/csv"),
    "water.csv": ("water_analysis/water_analysis_summary.csv", "text/csv"),
    "change.csv": ("change_area/change_area_summary.csv", "text/csv"),
    "habitat.csv": ("habitat_analysis/habitat_single_scene_summary.csv", "text/csv"),
}


@app.get("/api/v1/runs/{run_id}/reports/{name}")
def download_report(run_id: str, name: str):
    rd = run_dir(run_id)
    if name not in REPORT_FILES:
        raise HTTPException(404, "Unknown report.")
    rel, mt = REPORT_FILES[name]
    f = rd / rel
    if not f.exists():
        raise HTTPException(404, "Report not generated for this run.")
    return FileResponse(f, media_type=mt, filename=f"{run_id}_{name}")


@app.get("/api/v1/runs/{run_id}/layers/{scene_or_pair}/{layer}/download")
def download_layer(run_id: str, scene_or_pair: str, layer: str):
    """PNG download of a map layer (Export Map buttons)."""
    rd = run_dir(run_id)
    safe_id(scene_or_pair); safe_id(layer)
    if "_to_" in scene_or_pair:
        resp = pair_layer(run_id, scene_or_pair, layer)
    else:
        resp = scene_layer(run_id, scene_or_pair, layer)
    resp.headers["Content-Disposition"] = f'attachment; filename="{run_id}_{scene_or_pair}_{layer}.png"'
    return resp


# Serve the frontend from the same origin: http://localhost:8000/
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
