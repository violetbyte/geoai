\# Sentinel-2 Environmental Monitoring System



\## 1. Project Overview



This project is a Python-based environmental monitoring backend using Sentinel-2 satellite imagery.



It processes satellite scenes to generate vegetation, water, land-cover spectral clustering, temporal change, and habitat-structure analyses.



The backend is designed to be integrated with an external API and frontend.



\## 2. Input Requirements



Each satellite scene must contain four GeoTIFF bands:



\- B02 — Blue

\- B03 — Green

\- B04 — Red

\- B08 — Near Infrared



Supported file extensions: `.tif` and `.tiff`.



Each scene must be stored in a separate directory.



\## 3. Installation



Use Python 3.11 or a compatible version supported by the listed dependencies.



Create a virtual environment:



```bash

python -m venv venv

```



Activate it on Windows:



```powershell

.\\venv\\Scripts\\Activate.ps1

```



Install dependencies:



```bash

pip install -r requirements.txt

```



\## 4. Project Structure



```text

EVS/

├── configs/

├── data/

│   ├── raw/

│   ├── uploads/

│   └── processed/

├── outputs/

│   └── classification/

│       ├── normalization\_report.json

│       └── final\_k4/

│           └── models/

│               └── k4\_final\_model.joblib

├── src/

│   ├── acquisition/

│   ├── analysis/

│   ├── classification/

│   ├── indices/

│   ├── prediction/

│   ├── preprocessing/

│   ├── reporting/

│   ├── utils/

│   └── pipeline.py

├── requirements.txt

└── README.md

```



The project also contains other supporting modules and output directories.



\## 5. Running the Existing Pipeline



From the project root:



```bash

python -m src.pipeline

```



The pipeline processes the configured raw dataset and generates a unique run directory under `outputs/runs/`.



\## 6. Uploaded Data Processing



The upload workflow provides the following functions:



```python

from src.acquisition.upload\_handler import (

&#x20;   create\_upload\_batch,

&#x20;   create\_upload\_scene,

)



from src.acquisition.upload\_pipeline import (

&#x20;   validate\_upload\_batch,

&#x20;   process\_upload\_batch,

)

```



\### Create a batch



```python

batch = create\_upload\_batch()

batch\_dir = batch\["batch\_directory"]

```



\### Upload a scene



```python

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



Repeat for additional scenes.



\### Validate the batch



```python

validation = validate\_upload\_batch(batch\_dir)

print(validation\["status"])

```



Processing should proceed only if validation returns `PASS`.



\### Process the batch



```python

result = process\_upload\_batch(

&#x20;   batch\_dir=batch\_dir,

&#x20;   acquisition\_dates={},

)



print(result\["status"])

print(result\["pipeline"])

```



For temporal analysis, provide actual acquisition dates using the scene keys returned by the upload handler.



\## 7. Main Processing Stages



1\. Raw input validation

2\. Band alignment

3\. Quality-mask generation

4\. Spectral-index calculation

5\. Index quality control

6\. Feature preparation

7\. K4 prediction

8\. Vegetation analysis

9\. Water analysis

10\. Change detection and change-area analysis

11\. Habitat analysis

12\. Final report generation



\## 8. Model Assets



The project requires these existing assets:



\- `outputs/classification/final\_k4/models/k4\_final\_model.joblib`

\- `outputs/classification/normalization\_report.json`



The existing K4 model is reused during prediction. It is not retrained during normal pipeline execution.



Preserve their relative directory paths.



\## 9. Generated Outputs



Each processing run creates a separate directory under:



```text

outputs/runs/

```



Outputs include intermediate raster products, prediction results, analysis reports, and final JSON and TXT reports.



\## 10. Integration Architecture



The intended architecture is:



Frontend → API layer (FastAPI or another framework) → Python processing backend.



The API/frontend implementation is outside the scope of this Python backend.



The API developer is responsible for receiving external files, applying upload security and size limits, managing requests, calling the Python functions, and returning results to the frontend.



The upload handler currently accepts local filesystem paths; it is not a public HTTP upload endpoint.



\## 11. Scientific Limitations



\- K4 represents unsupervised spectral clusters, not verified land-cover classes.

\- Vegetation and water results are index-based estimates.

\- Habitat measurements are structural proxies.

\- Ground-truth labels are not available for supervised accuracy evaluation.

\- Cloud and shadow screening is not currently implemented.



Interpret analytical outputs with these limitations in mind.



\## 12. Main Integration Functions



| Function | Module |

|---|---|

| `create\_upload\_batch` | `src.acquisition.upload\_handler` |

| `create\_upload\_scene` | `src.acquisition.upload\_handler` |

| `validate\_uploaded\_scene` | `src.acquisition.input\_validator` |

| `validate\_upload\_batch` | `src.acquisition.upload\_pipeline` |

| `process\_upload\_batch` | `src.acquisition.upload\_pipeline` |

| `execute\_pipeline` | `src.pipeline` |



