# radiomic-dss
This is a repo for proof of concept dss using radiomic images

## Stacked radiomics research inference from PNG

In the patient assessment screen, select 1–10 axial PNG slices from the
same examination and upload them together. Use 8-bit CT slices already
windowed for the pancreas (center 40 HU, width 400 HU). Each PNG must be
single-frame, at most 16 MiB, and at most 16 megapixels.

The frontend submits multipart data to `POST /radiomics/stacked/assessment`.
For a direct API request, use the same fields and an existing FHIR patient ID.

```bash
curl -f http://localhost:8000/radiomics/stacked/assessment   -F 'patient_id=123'   -F 'image_files=@axial-21.png'   -F 'image_files=@axial-22.png'
```

The backend resizes the slices to 224 × 224. The PyRadiomics service
extracts 93 voxel-based Original feature maps over the complete slice and
normalizes each map using the 1st and 99th percentiles of its nonzero values. The backend
scores the maps in batches and stores the uncalibrated mean research score,
per-slice scores, and model version in FHIR. The frontend displays the saved
assessment.

Rebuild both backend services after updating the code. The scoring backend
uses Python 3.12, TensorFlow CPU 2.19.0, Keras 3.10.0, and NumPy 1.26.4.
`PYRADIO_STACKED_URL` optionally overrides the internal extraction URL and
`PYRADIO_STACKED_TIMEOUT` sets the extraction timeout per slice in seconds
(default 300). `PYRADIO_STACKED_WORKERS` controls how many slices are
extracted at once per PyRadiomics container (default 2). The backend keeps
the upload order when scoring and saving assessments.

The PNG extraction uses the project's bin width of 25, a one-pixel voxel
radius, and a masked kernel in two dimensions. The historical extraction
YAML and paired reference inputs are needed to establish preprocessing and
score parity with the study.
