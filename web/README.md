# Web app

PawBoost's photo checker: a static page that scores a pet photo **in the visitor's browser** with
`models/pawpularity.onnx` (EfficientNet-B0 + Ridge, 16 MB) via [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/).
No server, no upload, so hosting is free and photos stay private.

What it does:
1. Resizes the photo to 224×224 (no crop, same as training) and scores it from 1 to 100.
2. Compares the score with real PetFinder listings: 44.1 is the 75th percentile of first-photo scores (notebook 04).
3. Scores four edited versions (closer crop, square crop, brighter, more contrast) and shows which ones the model prefers.
4. Runs quick pixel checks for darkness, blur and low resolution.

## Sponsor cards (`sponsor.html`)

A second page turns a pet into a fundraising card:

- **Rescuers** fill in a name, species, age, short story and the pet's needs (example costs in RM). The
  "Make a sponsor card with this photo" button on the photo checker hands the photo and its appeal score over.
- **Supporters** pick RM 10/25/50/100 or a whole amount from 1 to 500 and complete a **simulated** checkout.
  The card's progress bar moves toward the goal.
- There is no backend in this demo: cards and pledges live in the browser's `localStorage`, photos are shrunk
  to 640 px first, and all user text is rendered with `textContent` (never as HTML).
- A simple abuse guard allows at most 5 sponsorships per minute per browser. Real bot filtering is on the roadmap.
- No payment fields exist anywhere on the page, and no money moves.

## Look and feel

- `img/` holds original SVG artwork made for this project (paw logo, favicon, dog, cat and puppy), so there
  are no image licences to track. Demo pets use the illustrations in place of photos, because the competition's
  PetFinder photos can't be republished.
- Small touches: walking paws while the model loads or scores, "Pawsome!" for top-scoring photos, and a shower
  of paw prints when a card becomes fully funded. Animations are switched off for visitors who set
  "reduce motion" in their system settings.

## Run locally

From the repository root:

```bash
python -m http.server 8000
```

Then open <http://localhost:8000/web/>. The page finds the model in `../models/` when run this way.

## Deploy

`.github/workflows/pages.yml` publishes `web/` plus the model to GitHub Pages on every push to `main`
that touches the site or the model. One-time setup: repository **Settings → Pages → Source: GitHub Actions**.
