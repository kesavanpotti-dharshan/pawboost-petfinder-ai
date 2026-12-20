# Web app

PawBoost's photo checker: a static page that scores a pet photo **in the visitor's browser** with
`models/pawpularity.onnx` (EfficientNet-B0 + Ridge, 16 MB) via [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/).
No server, no upload, so hosting is free and photos stay private.

What it does:
1. Resizes the photo to 224×224 (no crop, same as training) and scores it from 1 to 100.
2. Compares the score with real PetFinder listings: 44.1 is the 75th percentile of first-photo scores (notebook 04).
3. Scores four edited versions (closer crop, square crop, brighter, more contrast) and shows which ones the model prefers.
4. Runs quick pixel checks for darkness, blur and low resolution.

## Run locally

From the repository root:

```bash
python -m http.server 8000
```

Then open <http://localhost:8000/web/>. The page finds the model in `../models/` when run this way.

## Deploy

`.github/workflows/pages.yml` publishes `web/` plus the model to GitHub Pages on every push to `main`
that touches the site or the model. One-time setup: repository **Settings → Pages → Source: GitHub Actions**.
