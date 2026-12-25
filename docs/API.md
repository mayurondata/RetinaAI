# RetinaAI local research API

The Streamlit dashboard and the API call the same RetinaAI engine independently. The API returns JSON measurements. Use Streamlit for the masks, overlays and downloadable image comparisons. The API omits the experimental classification flag.

## Run locally

Use the project root and the existing virtual environment with the application requirements installed. Only use authorized, de-identified demo or research images.

```powershell
python -m pip install -r requirements-api.txt
python -m pip check
python -m uvicorn retina_api:app --host 127.0.0.1 --port 8000
```

Visit http://127.0.0.1:8000/docs for Swagger UI. Select POST /predict, click Try it out, choose a JPEG or PNG, confirm authorized use, select the exact model name and execute. Stop with Ctrl+C.

| Method | Route | Result |
|---|---|---|
| GET | /health | Process liveness only |
| GET | /models | Registry names, parameter counts and checkpoint presence |
| POST | /predict | One measurement object, MobileNetV2 U-Net by default |
| POST | /compare | Ordered list for two to four distinct models |

Send multipart form fields named file, authorized (true), and either model for /predict or repeated models fields for /compare. Example in a second PowerShell terminal, from the project root, using an authorized local demo:

```powershell
curl.exe -F "file=@assets/demo_fundus.png;type=image/png" -F "authorized=true" -F "models=Vanilla U-Net" -F "models=Attention U-Net" http://127.0.0.1:8000/compare
```

Results include model, status, vertical_cdr, horizontal_cdr, area_ratio, processing_time_ms, warnings and research_only. A needs_review status returns null measurements. Processing time comes from the engine and excludes HTTP transport. Invalid requests can return 403, 413, 415 or 422. A missing or rejected checkpoint returns 503. An unexpected prediction failure returns 500. Comparison fails as a whole on an engine error.

## Verification

Run these commands separately in the project root.

```powershell
python -m unittest discover -s api_checks -v
python -m pytest -q
python check_api_local.py
```

The independent API checks use controlled substitutes and run separately in GitHub Actions. The original pytest suite retains its own dependencies. The local check uses all four checkpoints and the authorized demo image. It compares 12 measurements delivered through the in-process HTTP interface with direct CPU predictions at absolute tolerance 0.000001. This checks consistency only. It cannot establish segmentation quality.

## Operating limits

Keep the service bound to loopback. The authorization checkbox records a user assertion only. There is no authentication, TLS, rate limiting or production ingress protection. The 15 MiB file check occurs after multipart parsing, which can spool temporary files to disk. The API does not deliberately persist images or results. FastAPI's default interactive documentation may request external UI assets. Do not expose this research service publicly or process identifiable patient data. Restart after changing checkpoints. The cache holds up to two analyzers per process and inference is serialized.

## Release checklist

- Confirm the six technical guides, audit script and new API files are tracked.
- Review staged changes and exclude research exports, checkpoints, the demo image and secrets.
- Record the local pytest pass and skip counts, all ten API checks and the four-model parity result.
- Smoke-test Streamlit in single and comparison modes. Verify that downloads reflect the latest model selection.
- Verify the original CI and the new API workflow for the exact pushed commit before tagging a release.
- State that trained weights and demo data require separate authorized access. Keep the historical Drishti-GS results distinct from new inference checks.
