# Kaggle_Competition-house-price-prediction-lightgbm
Ames Housing dataset (79 explanatory variables, SalePrice target with np.log1p transform)

Feature engineering (TotalSF, YrBltAndRemod, TotalPorchSF) + median/categorical imputation + one-hot encoding

5-fold CV with LightGBM (learning_rate=0.01, num_leaves=31, early stopping)
