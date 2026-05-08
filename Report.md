# ML Challenge 2025: Smart Product Pricing --- Final Report

**Team Name:** Code Bite
**Team Members:** 
1)Prakarti Prabhakar(Team Lead)
2)Lakshendra Sejawani
3)Ritul Mishra
4)Vaishnavi Lahane
**Submission Date:** 13/10/2025

------------------------------------------------------------------------

## 1. Executive Summary

We built a hybrid, multimodal pricing model that combines text (product
catalog content) and visual signals (image embeddings) to predict
product prices. Key innovations: (1) multimodal fusion of TF‑IDF text
features + PCA‑reduced ResNet‑50 image embeddings, (2) carefully
engineered lightweight handcrafted text features, and (3) an optimized
LightGBM regression pipeline with Optuna hyperparameter tuning applied
to a log‑transformed target (log1p).

------------------------------------------------------------------------

## 2. Methodology Overview

### 2.1 Problem Analysis

The task was modeled as a regression problem predicting product price
from product textual descriptions and images. From EDA we observed that
raw catalog text contains useful tokens for price signals (brand/spec
hints), while image embeddings capture visual cues (product type,
quality, accessories). Prices are skewed, so we used a log1p transform
on the target to stabilize variance.

**Key Observations:** - Text is noisy with missing values --- we fillna
and use TF‑IDF. - Images often available; using pretrained ResNet‑50
features provides strong visual priors without training a vision model
end‑to‑end. - Price distribution is long‑tailed → use log1p target and
evaluate with SMAPE and RMSE in log space as well as back‑transformed
SMAPE.

### 2.2 Solution Strategy

**Approach Type:** Hybrid / Multimodal

**Core Innovation:** A compact multimodal representation created by
concatenating TF‑IDF (sparse, 5k dims) with 512‑dim PCA on 2048‑dim
ResNet‑50 embeddings and a small set of handcrafted text features. That
combined representation is fed to a LightGBM regressor whose
hyperparameters are tuned with Optuna.

------------------------------------------------------------------------

## 3. Model Architecture

### 3.1 Architecture Overview

Text pipeline (TF‑IDF 5k dims) + Image pipeline (ResNet‑50 → 2048‑d
embeddings → PCA → 512‑d) → concat with handcrafted text features
(word_count, char_count, avg_word_len) → LightGBM regressor (trained on
log1p(price)).

### 3.2 Model Components

**Text Processing Pipeline:** - Preprocessing steps: fill missing
catalog_content with empty string; basic whitespace tokenization via
`TfidfVectorizer`. - Model type: TF‑IDF vectorizer (scikit‑learn
`TfidfVectorizer`). - Key parameters: `max_features=5000`.

**Image Processing Pipeline:** - Preprocessing steps: download images
from `image_link`, safe fallback to blank images for failed downloads,
resize to 224×224, normalize with ImageNet mean/std. - Model type:
pretrained ResNet‑50 (Torchvision), truncated to remove final FC layer
(produces 2048‑d pooled features). - Key parameters: embeddings saved as
`train_image_feats.npy` / `test_image_feats.npy` (shape in our run:
75,000 × 2048), PCA reduced to `n_components=512`.

**Handcrafted Features:** - `word_count`, `char_count`, `avg_word_len`
computed from `catalog_content`.

**Regressor:** - LightGBM (`LGBMRegressor`) trained on concatenated
features. Target is `y = log1p(price)`. - Hyperparameter tuning done
with Optuna (10 trials in the current notebook). Early stopping used on
a validation split.

------------------------------------------------------------------------

## 4. Implementation & How to Run

### Files in repository (important):

-   `main.ipynb` --- training pipeline: TF‑IDF, PCA on precomputed image
    embeddings, LightGBM training, Optuna tuning, prediction,
    visualizations. Produces `submission_improved.csv`.
-   `download.ipynb` --- downloads images, extracts 2048‑d ResNet‑50
    pooled features, saves `train_image_feats.npy` and
    `test_image_feats.npy`.
-   `dataset/train.csv`, `dataset/test.csv` --- input CSVs.
-   Saved artifacts (after run): `train_image_feats.npy`,
    `test_image_feats.npy`, `test_out.csv`,
    `feature_importance.png`, `pca_explained_variance.png`,
    `handcrafted_feature_correlation.png`.

### Run order (recommended):

1.  Execute `download.ipynb` (or `python download.ipynb`) to create
    `train_image_feats.npy` and `test_image_feats.npy`. This uses a
    pretrained ResNet‑50 and stores 2048‑d pooled features per image.
2.  Execute `main.ipynb` to train the model, tune with Optuna, and
    create `test_out.csv`.

**Notes / runtime settings:** - PCA: `n_components=512` on 2048‑dim
image features. - TF‑IDF: `max_features=5000`. - LightGBM:
`n_estimators=2000` with early stopping; Optuna currently set to
`n_trials=10` (adjust higher for better tuning).

------------------------------------------------------------------------

## 5. Model Performance

### 5.1 Validation Results (from `main.ipynb` run)

-   **Validation RMSE (log-space):** 0.3334
-   **Validation R² (log-space):** 0.8774
-   **Validation SMAPE (original price scale):** 27.22%



------------------------------------------------------------------------

## 6. Conclusion

Our hybrid approach successfully fuses sparse textual features and dense
visual embeddings, giving a robust model for price prediction under
limited labeled signal. Using pretrained vision features + PCA keeps the
model compute‑efficient while retaining visual information. Log target
transformation stabilizes training and makes metrics like SMAPE more
meaningful on the original price scale.

------------------------------------------------------------------------

## Appendix

### A. Code artefacts

-   `main.ipynb` (training + tuning + evaluation)
-   `download.ipynb` (image download + ResNet‑50 feature extraction)
-   `dataset/train.csv`, `dataset/test.csv`
-   `train_image_feats.npy`, `test_image_feats.npy` (produced by
    `download.ipynb`)
-   `test_out.csv` (predictions)
-   Visuals: `feature_importance.png`, `pca_explained_variance.png`,
    `handcrafted_feature_correlation.png`
-   Drive link: https://drive.google.com/drive/folders/1AFwr_io-n4_oBLE6m1p_slRjW2nbgMH7?usp=sharing
### B. Additional Results & Suggestions

-   Increase Optuna trials (50--200) for better hyperparameter
    exploration.
-   Consider adding categorical handling (brand, category) if present in
    CSVs --- encode as target‑aware features.
-   Try gradient boosting on dense-only (PCA + handcrafted)
    vs. sparse+dense hybrid to verify importance of TF‑IDF.
-   Optionally fine‑tune a small vision head on top of frozen ResNet
    features for domain adaptation.

------------------------------------------------------------------------
