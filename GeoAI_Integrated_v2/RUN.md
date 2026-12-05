# GeoAI — integrated system (v2, backend update of 5 Dec 2026)

Frontend (frontend/index.html) -> FastAPI (api/main.py) -> Python backend (src/, unchanged from the teammate's update)

## 1. Install (once)
    python -m venv venv
    .\venv\Scripts\Activate.ps1          (Windows)   |   source venv/bin/activate   (Mac/Linux)
    pip install -r requirements.txt

## 2. Start
From this folder (the one containing src/ and api/):
    uvicorn api.main:app --port 8000
Open http://localhost:8000 . The header badge turns green ("LIVE ...") once a run exists.
Without the backend running, the site still opens and shows sample (procedural) data.

## 3. Analyse scenes
Satellite Explorer (or Land Cover Classification) -> "Choose the 4 band files of one scene"
  * select B02, B03, B04, B08 GeoTIFFs (band detected from the file name; fix in the dropdown if needed)
  * scene name + acquisition date -> "+ Add scene"
  * repeat for another date of the SAME area (2+ dated scenes enable deforestation / change / habitat comparison)
  * "Run analysis" -> 11-stage progress -> all pages switch to your results

sample_data/ holds two small SYNTHETIC test scenes (UTM, integer DN) to try the flow. Not real imagery.

## Backend tests
    python -m pytest tests          (31 tests)

## What the API layer still does (src/ does not, yet)
  * DN 0-10000 -> 0-1 reflectance when a band's median > 2 (no BOA offset handling)
  * Rewrites nodata as NaN float32 (CRS is NOT changed any more: src/ now handles UTM itself)
  * One pipeline run at a time; progress parsed from the pipeline's "[n/11]" prints
  * Hides scene_001..006 training scenes that generate_final_report merges into every run
  * Derived values: K4 group %, patch-size histogram, 5x6 loss hotspots, PNG map layers

## Notes
  * .tif/.tiff only (convert Copernicus .jp2 first). No cloud masking: use cloud-free scenes.
  * K4 = 4 unsupervised spectral groups, not validated land-cover classes.
  * "Urban Green Spaces" = NDVI green cover for the whole scene (no urban module in src/).
