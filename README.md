# UK Regional House Price Forecasting with Machine Learning

Comparative evaluation of supervised machine learning models (OLS Linear Regression, Random Forest Regressor, and Gradient Boosting Regressor) against a naive persistence baseline across 10 UK national, regional, and city housing markets.

## Overview
- **Dataset:** HM Land Registry / ONS UK House Price Index (`UK-HPI-full-file-2026-08.csv`, 152,325 rows, Jan 2004 – Aug 2026)
- **Formulation:** Predicts monthly percentage price changes (`lag_1`, `lag_2`, `lag_3`, `lag_12`, and `month`) and reconstructs pound sterling (£) prices to avoid tree-model extrapolation bounds.
- **Validation:** Strict chronological train / validation / test split (held-out 24-month test window: Sep 2024 – Aug 2026) with grid-search hyperparameter tuning on validation data only.
- **Key Result:** Linear Regression achieved the lowest overall mean RMSE ratio (`0.924`, beating baseline in 8/10 regions), while tuned Random Forest (`0.929`, 7/10) and tuned Gradient Boosting (`0.942`, 5/10) excelled in specific regional volatility regimes.

## Tech Stack
Python, Pandas, NumPy, scikit-learn, Matplotlib, Jupyter / Google Colab
