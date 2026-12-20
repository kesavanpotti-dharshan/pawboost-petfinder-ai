# 🐾 PawBoost

**Browser-based ML that boosts rescue pet listings and turns them into sponsorships.**

Built for the Kaggle [PetFinder.my – AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) hackathon by team **NeuralForge**.

> Status: 🚧 early development (data exploration and baselines). Deadline: Feb 28, 2027.

---

## The problem

Shelters and individual rescuers in Malaysia list thousands of dogs and cats on PetFinder.my, but a plain "Donate Now" button rarely gets people to give. Rescuers also have no time, and no budget, for expensive AI tools.

## What PawBoost does

1. **Listing booster.** A rescuer uploads a pet's photo and description. Models trained on 25k past PetFinder.my listings predict how much attention the listing will get and how fast the pet is likely to be adopted, then suggest concrete fixes: add photos, a better crop, a stronger opening line.
2. **Sponsor-a-pet cards.** Each improved listing becomes a shareable card with a (simulated) checkout, so supporters can fund food and vet care for a specific animal.
3. **Near-zero running cost.** The image model is distilled and exported to ONNX and runs **in the visitor's browser**. The site is static, so hosting costs about $0 per 1,000 users.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (Kaggle notebooks)"]
        D[(PetFinder.my starter data<br/>Adoption + Pawpularity)] --> T[Train and validate<br/>LightGBM + vision model]
        T --> X[Distil and export<br/>ONNX models]
    end
    subgraph Browser["In the browser (static site)"]
        U[Rescuer uploads<br/>photo + description] --> M[onnxruntime-web<br/>inference]
        X --> M
        M --> S[Score + suggestions]
        S --> C[Sponsor-a-pet card<br/>simulated checkout]
    end
```

## Live demo

**Photo checker:** <https://kesavanpotti-dharshan.github.io/pawboost-petfinder-ai/> scores a pet photo in your browser (nothing is uploaded) and tests which simple edits would make it more appealing. Source in [`web/`](web/).

**Sponsor cards:** <https://kesavanpotti-dharshan.github.io/pawboost-petfinder-ai/sponsor.html> lets a rescuer turn a checked photo into a card listing what the pet needs (vaccines, vet check, food) with a funding goal, and lets supporters pledge through a **simulated** checkout. No money is taken and no payment details are asked for.

## Operating cost

About **$0 per 1,000 users**: the site is static and the model runs in the visitor's browser, so 1,000 visitors use about 3.3 GB of free hosting (GitHub Pages' free tier covers about 30,000 a month). The main cost is card fees on donations (Stripe Malaysia, 3% + RM 1). At an assumed 2% of supporters giving RM 25, 1,000 visitors raise RM 400, of which RM 372 reaches rescuers. Full model, assumptions and sensitivity table: [`docs/cost_model.md`](docs/cost_model.md).

## Results

Cross-validated scores (5 folds; adoption models grouped by rescuer so no rescuer appears in both train and validation).

| Task | Model | Metric | Score |
|---|---|---|---|
| Adoption speed | Majority class | QWK ↑ | 0.000 |
| Adoption speed | LightGBM, tabular, rounded | QWK ↑ | 0.282 |
| Adoption speed | + tuned class cut-offs (cross-fitted) | QWK ↑ | 0.380 |
| Adoption speed | + Google sentiment and photo metadata | QWK ↑ | 0.388 |
| Adoption speed | + description text (TF-IDF + SVD) | QWK ↑ | 0.392 |
| Adoption speed | + photo scores from our Pawpularity model | QWK ↑ | **0.413** |
| Pawpularity | Predict the mean | RMSE ↓ | 20.592 |
| Pawpularity | Ridge on photo flags | RMSE ↓ | 20.595 |
| Pawpularity | Frozen MobileNetV3-L embeddings + Ridge (17 MB) | RMSE ↓ | 18.655 |
| Pawpularity | Frozen EfficientNet-B0 embeddings + Ridge (16 MB, **shipped to browser**) | RMSE ↓ | 18.557 |
| Pawpularity | Frozen ConvNeXt-Nano embeddings + Ridge (60 MB) | RMSE ↓ | 18.369 |
| Pawpularity | Frozen ConvNeXt-Tiny embeddings + Ridge (111 MB) | RMSE ↓ | 18.221 |
| Pawpularity | Frozen CLIP ViT-B/16 embeddings + Ridge (343 MB) | RMSE ↓ | **17.819** |

**What this tells us:** tabular listing features carry real signal for adoption speed (QWK 0.28 vs 0 on rescuers the model has never seen), and tuning the class cut-offs is the single biggest gain (+0.10). Sentiment, photo metadata and text add a smaller +0.01 together (see `02_adoption_model`). The 12 hand-labelled photo flags carry none for Pawpularity (Ridge is no better than predicting the mean), so photo advice has to come from a real image model.

Frozen pretrained image models fix that (see `03_photo_model`): every backbone beats the mean by 1.9 to 2.8 RMSE. CLIP scores best (17.82) but is 343 MB, too big to download in a browser. EfficientNet-B0 is the best model under the 25 MB browser budget (18.56, about 73% of CLIP's gain at under 5% of its size), so it is exported to ONNX as `models/pawpularity.onnx` and runs on the visitor's device at zero server cost.

Feeding that photo score back into the adoption model (see `04_photo_score_adoption`) lifts QWK from 0.392 to **0.413** (+0.021), more than sentiment, Google photo metadata and text added together, and it beats the previous model in **all 5 rescuer-grouped folds** (+0.005 to +0.031). Listings whose first photo scores higher are adopted faster (Spearman ρ = −0.21 between first-photo score and adoption-speed class). In a what-if, raising a weaker first photo to the 75th-percentile score moves the predicted speed class faster for 41% of those listings; that is a model estimate, not a causal effect, because rescuers who take better photos may also do other things that speed up adoption.

## Repository layout

```
├── notebooks/          # Exploration and modelling, numbered in order
├── src/pawboost/       # Reusable code: data loading, features, metrics
├── tests/              # Pytest suite (runs on synthetic data, no download needed)
├── web/                # Static web app (coming in weeks 6-8)
├── models/             # Exported ONNX models (large checkpoints are git-ignored)
└── data/               # Kaggle data, git-ignored (not redistributable)
```

## Quickstart

Requires macOS or Linux, [uv](https://docs.astral.sh/uv/) and a Kaggle account that has joined the competition.

```bash
git clone https://github.com/kesavanpotti-dharshan/pawboost-petfinder-ai.git
cd pawboost-petfinder-ai
uv sync                                   # Python 3.11 + all dependencies
uv run kaggle competitions download -c petfinder-ai-fur-good -p data/
unzip -q data/petfinder-ai-fur-good.zip -d data/ && rm data/*.zip
uv run pytest                             # quick check
uv run jupyter lab notebooks/
```

macOS: LightGBM needs OpenMP, so run `brew install libomp` first.

**Photo model on a free GPU:** `notebooks/03_photo_model.ipynb` is built to run on Kaggle. Create a notebook in the competition, turn on *GPU T4* and *Internet* in the settings panel, upload the notebook (File → Import Notebook) and run all. It clones this repo for its helper code, and the exported `pawpularity.onnx` appears under *Output*.

No data yet? `uv run python -m pawboost.synthetic /tmp/fake-data` writes a tiny synthetic copy with the same schema; point notebooks at it with `PAWBOOST_DATA_DIR=/tmp/fake-data`.

## Roadmap

- [x] Environment, data download, repo structure
- [x] Weeks 1-2: data exploration and baselines (`01_data_exploration`)
- [x] Adoption model with tuned cut-offs, sentiment, metadata and text features (`02_adoption_model`)
- [x] Photo model and ONNX export (`03_photo_model`)
- [x] Photo score as an adoption feature (`04_photo_score_adoption`)
- [x] One end-to-end Kaggle notebook for judges (`05_kaggle_end_to_end`): photo model, adoption ablation A to E, what-if and cost model
- [x] Web app v1: in-browser photo checker on GitHub Pages (`web/`)
- [x] Web app: sponsor cards with simulated checkout (`web/sponsor.html`)
- [ ] Bot and abuse filtering beyond the demo rate limit
- [x] Cost model: hosting + inference per 1,000 users vs funds raised ([`docs/cost_model.md`](docs/cost_model.md))
- [ ] Testing and polish
- [ ] Week 10: demo video and Kaggle writeup

## Data

Uses the PetFinder.my [Adoption Prediction](https://www.kaggle.com/competitions/petfinder-adoption-prediction) and [Pawpularity](https://www.kaggle.com/competitions/petfinder-pawpularity-score) datasets provided as starter data for the hackathon. Under the competition rules the data is not redistributed here, and nothing in this project scrapes or queries the live PetFinder.my site.

## License

Code: [MIT](LICENSE).
