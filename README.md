# Kaggle_Competition-house-price-prediction-lightgbm
# Ames House Price Prediction (LightGBM & Random Forest)

End-to-end regression workflow on the Kaggle **House Prices - Advanced Regression Techniques** (Ames Housing) dataset, progressing from exploratory analysis and Random Forest baselines to a 5-fold cross-validated LightGBM model.

## What’s Inside
- `notebooks/Kaggle_Comp.ipynb` — Correlation heatmap, Random Forest baseline, `GridSearchCV` tuned Random Forest, and 5-fold CV LightGBM with feature engineering (`submission.csv` export).
- `reports/12321902_Kanish_AI_Report.pdf` — Academic report summarizing the methodology and findings.

## Approach & Feature Engineering
- **Target transform:** Applied `np.log1p` to `SalePrice` to reduce right skew, and inverted predictions with `np.expm1` for submission.
- **Missing values:** Categorical columns imputed with `'Missing'`; numerical columns imputed with median values.
- **Engineered features:** `TotalSF` (`TotalBsmtSF + 1stFlrSF + 2ndFlrSF`), `YrBltAndRemod` (`YearBuilt + YearRemodAdd`), and `TotalPorchSF` (sum of porch and deck areas).
- **Encoding:** One-hot encoding via `pd.get_dummies` across combined train/test features.
- **Models & validation:**
  - Random Forest baseline (80/20 split): RMSE `0.1445`
  - Random Forest (`GridSearchCV`, 3-fold): Validation RMSE `0.1450`
  - LightGBM (5-fold `KFold`, `learning_rate=0.01`, `num_leaves=31`, early stopping `100` rounds): Out-of-Fold RMSE `0.1295`

## Results & Metric Notes
Different stages/artifacts in this project record slightly different RMSE figures—keep them labeled as such:
- **Notebook 5-fold OOF RMSE:** `0.1295`
- **Report conclusion OOF RMSE:** `0.1203`
- **Kaggle leaderboard reference:** Best recorded entry `0.12762` (rank 1017 / 6055)

## How to Run
1. Download `train.csv` and `test.csv` from the Kaggle competition page.
2. Install dependencies: `pip install -r requirements.txt`
3. Open `notebooks/Kaggle_Comp.ipynb` in Jupyter or Google Colab and run the cells.
