\# Sentinel-2 Environmental Monitoring Backend

\## Python Backend Integration Guide



\### 1. Purpose



This project provides an independent Python processing backend for Sentinel-2 environmental monitoring.



It accepts uploaded satellite scenes, validates their raster files, executes environmental analysis, and generates reports.



\*\*Integration architecture:\*\*



Frontend → FastAPI (integration layer) → Python Environmental Monitoring Backend



The Python backend does not implement FastAPI endpoints or frontend functionality.



\### 2. Required input files



Each uploaded scene must contain these four Sentinel-2 bands:



| Band | Description |

|---|---|

| B02 | Blue |

| B03 | Green |

| B04 | Red |

| B08 | Near Infrared |



Supported formats: `.tif` and `.tiff`.



Each scene must be stored in its own directory.



Example:



```text

data/

└── uploads/

&#x20;   └── batch\_001/

&#x20;       ├── scene\_001/

&#x20;       │   ├── B02.tif

&#x20;       │   ├── B03.tif

&#x20;       │   ├── B04.tif

&#x20;       │   └── B08.tif

&#x20;       └── scene\_002/

&#x20;           ├── B02.tif

&#x20;           ├── B03.tif

&#x20;           ├── B04.tif

&#x20;           └── B08.tif

```



\### 3. Main integration functions



\#### Create an upload batch



```python

from src.acquisition.upload\_handler import create\_upload\_batch



batch = create\_upload\_batch()



batch\_dir = batch\["batch\_directory"]

```



The function creates a unique upload directory and returns its location.



Important: `create\_upload\_batch()` returns a dictionary. Pass `batch\["batch\_directory"]` to the next function, not the entire dictionary.



\#### Upload a scene



```python

from src.acquisition.upload\_handler import create\_upload\_scene



upload = create\_upload\_scene(

&#x20;   band\_files={

&#x20;       "B02": "path/to/B02.tif",

&#x20;       "B03": "path/to/B03.tif",

&#x20;       "B04": "path/to/B04.tif",

&#x20;       "B08": "path/to/B08.tif",

&#x20;   },

&#x20;   scene\_name="scene\_001",

&#x20;   batch\_dir=batch\_dir,

)

```



The function copies the four band files into a scene directory inside the batch.



It returns upload information, including the scene key and scene directory.



Repeat this operation for each uploaded scene.



\#### Validate the batch



```python

from src.acquisition.upload\_pipeline import validate\_upload\_batch



validation = validate\_upload\_batch(batch\_dir)



print(validation\["status"])

```



Possible outcomes:



\- `PASS`: all scenes passed validation.

\- `FAIL`: at least one scene failed validation.



The validation checks required bands, raster integrity, and common geographic coverage.



\#### Execute the environmental monitoring pipeline



```python

from src.acquisition.upload\_pipeline import process\_upload\_batch



result = process\_upload\_batch(

&#x20;   batch\_dir=batch\_dir,

&#x20;   acquisition\_dates=acquisition\_dates,

)



print(result\["status"])

```



The processing function validates the batch before executing the existing environmental monitoring pipeline.



If validation fails, processing does not start.



\### 4. Acquisition dates



For multi-temporal analysis, provide acquisition dates as a dictionary.



Use the corresponding scene keys returned by the upload handler.



Example:



```python

acquisition\_dates = {

&#x20;   "scene\_001": "2025-11-15",

&#x20;   "scene\_002": "2026-11-20",

}

```



Use the actual scene keys returned by the upload handler rather than assuming they match the example names.



If dates are unavailable, pass an empty dictionary:



```python

acquisition\_dates = {}

```



Temporal comparisons require suitable scenes with matching geographic coverage and acquisition dates.



\### 5. Processing stages



The environmental monitoring pipeline includes:



1\. Raw input validation

2\. Band alignment

3\. Quality-mask generation

4\. Spectral-index calculation

5\. Index quality control

6\. Feature preparation

7\. Existing K4 model prediction

8\. Vegetation analysis

9\. Water analysis

10\. Change detection, change-area analysis, and habitat analysis

11\. Final environmental report generation



Some temporal stages may be skipped when there are insufficient scenes or acquisition dates.



\### 6. Generated outputs



Each execution creates a unique run directory under:



```text

outputs/runs/

```



The run contains processing outputs and reports, including:



\- Raw input validation report

\- Aligned satellite bands

\- Quality masks

\- NDVI and NDWI outputs

\- Feature data

\- K4 prediction outputs

\- Vegetation analysis reports

\- Water analysis reports

\- Change detection reports

\- Change-area summaries

\- Habitat analysis reports

\- Final environmental report in JSON and TXT

\- Pipeline execution summary



The returned pipeline result includes the run ID, processing status, scene count, prediction count, report paths, and output directory.



\### 7. Pipeline status



The processing function can return:



| Status | Meaning |

|---|---|

| COMPLETED | Processing completed successfully |

| PARTIAL | Processing completed with partial results |

| FAILED | Processing failed |

| VALIDATION\_FAILED | Uploaded data did not pass validation |



The detailed validation and pipeline results are available in the returned dictionary.



\### 8. Model and scientific limitations



\- The existing K4 MiniBatchKMeans model is reused. It is not retrained during an upload.

\- K4 outputs represent spectral clusters, not independently verified land-cover classes.

\- Vegetation and water outputs are index-based analytical estimates.

\- Habitat metrics are structural proxies, not direct wildlife population measurements.

\- No ground-truth labels are currently available for supervised accuracy evaluation.

\- Cloud and shadow screening is not currently implemented.



These limitations should be reflected in the frontend's descriptions of analytical results.



\### 9. Responsibilities of the API integration layer



The API developer is responsible for:



\- Receiving files from the frontend.

\- Saving uploaded files temporarily or forwarding their paths.

\- Calling the upload handler.

\- Managing upload batches and scene metadata.

\- Calling `process\_upload\_batch()`.

\- Returning processing status and report locations to the frontend.

\- Handling user authentication, upload limits, and request errors.

\- Preventing unauthorized access to local files and output directories.



The current upload handler operates on local filesystem paths. It is not itself a public network upload endpoint. The API layer must implement appropriate file-size limits, access controls, file-content checks, and storage management before accepting external uploads.



\### 10. Main entry points



| Function | Module | Responsibility |

|---|---|---|

| `create\_upload\_batch()` | `src.acquisition.upload\_handler` | Create upload batch |

| `create\_upload\_scene()` | `src.acquisition.upload\_handler` | Store uploaded scene |

| `validate\_uploaded\_scene()` | `src.acquisition.input\_validator` | Validate individual scene |

| `validate\_upload\_batch()` | `src.acquisition.upload\_pipeline` | Validate complete batch |

| `process\_upload\_batch()` | `src.acquisition.upload\_pipeline` | Validate and execute processing |

| `execute\_pipeline()` | `src.pipeline` | Run environmental monitoring pipeline |



\*\*The Python environmental monitoring backend is designed to operate independently of the frontend and API framework.\*\*

