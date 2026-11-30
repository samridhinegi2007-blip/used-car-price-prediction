# Used Car Price Prediction

Used Car Price Prediction using Machine Learning Regression Algorithms.

## Overview
This project predicts the selling price of used cars using three regression models and compares their performance using R² score.

## Dataset
- File: `used_car.csv` (2,806 records, 15 columns)
- Features include brand, model, transmission, make year, fuel type, engine capacity (CC), km driven, ownership, insurance status and spare key.
- Target variable: `price`

## Data Preprocessing
- Removed duplicate records
- Removed one extreme price outlier (a data entry error of about 188 crore)
- Removed `overall_cost`, `reg_number` and `title` columns (`overall_cost` is directly derived from price, so keeping it would cause data leakage)
- Missing values: median for numerical columns, most frequent for categorical columns
- One-hot encoding for categorical columns
- Train-test split: 80% / 20% (random_state = 42)

## Models Used
1. Linear Regression
2. Decision Tree Regressor (max_depth = 12)
3. Random Forest Regressor (30 trees)

## Results

| Model | R² Score |
|---|---|
| Linear Regression | 0.833 |
| Decision Tree Regressor | 0.872 |
| **Random Forest Regressor** | **0.906** |

**Best model: Random Forest Regressor (R² ≈ 0.91)**

## Project Structure
- `Used_car_prediction.py` : main code
- `used_car.csv` : dataset
- `graphs/` : EDA and model comparison plots
- `outputs/` : saved best model, predictions, model comparison results
- `Used_Car_Price_Prediction_Final_Report.docx` : final project report
## How to Run
pip install pandas numpy scikit-learn matplotlib seaborn joblib
python Used_car_prediction.py
## How to Run
pip install pandas numpy scikit-learn matplotlib seaborn joblib
python Used_car_prediction.py
