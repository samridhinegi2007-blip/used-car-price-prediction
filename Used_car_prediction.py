# ============================================================
# USED CAR PRICE PREDICTION USING MACHINE LEARNING
# APPLIED MACHINE LEARNING CAPSTONE PROJECT
# UNIVERSITY OF PETROLEUM AND ENERGY STUDIES (UPES)
#
# Team Members:
# 1. Samriddhi Negi
# 2. Riddhi Saxena
#
# Project Type: Regression
# ============================================================


# ==================== 1. IMPORT LIBRARIES ====================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")

import os

os.makedirs("graphs", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 65)
print("       USED CAR PRICE PREDICTION PROJECT")
print("       APPLIED MACHINE LEARNING - UPES")
print("=" * 65)


# ==================== 2. CREATE FOLDERS ====================

os.makedirs("graphs", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

print("\nProject folders created successfully!")


# ==================== 3. LOAD DATASET ====================

# Put your Kaggle CSV file inside the dataset folder.
# Change the filename according to your downloaded CSV.

csv_path = "used_car.csv" if os.path.exists("used_car.csv") else "dataset/used_car.csv"

df = pd.read_csv(csv_path)

print("\nDataset loaded successfully!")


# ==================== 4. DATASET UNDERSTANDING ====================

print("\n========== DATASET INFORMATION ==========")

print("\nFirst five records:")
print(df.head())

print("\nLast five records:")
print(df.tail())

print("\nNumber of rows and columns:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nStatistical summary:")
print(df.describe(include="all"))

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())


# ==================== 5. DATA CLEANING ====================

print("\n========== DATA CLEANING ==========")

# Remove duplicate records.

df = df.drop_duplicates()

# Remove completely empty columns.

df = df.dropna(axis=1, how="all")

# Remove leading and trailing spaces from column names.

df.columns = df.columns.str.strip()

print("Duplicate records removed.")
print("Empty columns removed.")

print("\nUpdated dataset shape:")
print(df.shape)


# ==================== 6. SELECT TARGET VARIABLE ====================

# IMPORTANT:
# Replace this with the actual price column name
# present in your Kaggle dataset.

TARGET_COLUMN = "price"

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        "Price column not found. Check the dataset column names "
        "and update TARGET_COLUMN."
    )

# Convert target price into numeric values.

df[TARGET_COLUMN] = pd.to_numeric(
    df[TARGET_COLUMN], errors="coerce"
)

# Remove rows where price is missing.

df = df.dropna(subset=[TARGET_COLUMN])

# Remove extreme price outlier (data entry error, about 188 crore).

df = df[df[TARGET_COLUMN] < 5e7]

print("\nTarget variable selected:", TARGET_COLUMN)


# ==================== 7. FEATURE SELECTION ====================

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

# Remove obvious ID columns.

id_columns = [
    col for col in X.columns
    if col.lower().strip() in [
        "id", "car_id", "vehicle_id",
        "listing_id", "unnamed: 0"
    ]
]

X = X.drop(columns=id_columns, errors="ignore")

# Remove overall_cost (derived from price, causes data leakage)
# and reg_number / title (identifier-like text columns).

X = X.drop(
    columns=["overall_cost", "reg_number", "title"],
    errors="ignore"
)

# Remove unsupported data types.

X = X.select_dtypes(
    include=["number", "object", "category", "bool"]
)

print("\nInput features:")
print(X.columns.tolist())

print("\nTarget variable:")
print(TARGET_COLUMN)


# ==================== 8. EXPLORATORY DATA ANALYSIS ====================

print("\n========== EXPLORATORY DATA ANALYSIS ==========")


# GRAPH 1: PRICE DISTRIBUTION

plt.figure(figsize=(10, 6))

sns.histplot(
    y,
    kde=False
)

plt.title(
    "Distribution of Used Car Prices",
    fontsize=16
)

plt.xlabel("Car Price")
plt.ylabel("Number of Cars")

plt.tight_layout()

plt.savefig(
    "graphs/price_distribution.png",
    dpi=300
)

plt.close()


# GRAPH 2: CORRELATION HEATMAP

numeric_data = df.select_dtypes(include=["number"])

if numeric_data.shape[1] >= 2:

    plt.figure(figsize=(12, 8))

    sns.heatmap(
        numeric_data.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Feature Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        "graphs/correlation_heatmap.png",
        dpi=300
    )

    plt.close()


# GRAPH 3: PRICE VS NUMERICAL FEATURES

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

for feature in numeric_features[:3]:

    if X[feature].nunique() > 1:

        plt.figure(figsize=(9, 5))

        sns.scatterplot(
            x=df[feature],
            y=y
        )

        plt.title(
            f"Relationship Between {feature} and Car Price"
        )

        plt.xlabel(feature)
        plt.ylabel("Car Price")

        plt.tight_layout()

        plt.savefig(
            f"graphs/{feature}_price.png",
            dpi=300
        )

        plt.close()


# GRAPH 4: CATEGORICAL FEATURE ANALYSIS

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

for feature in categorical_features[:2]:

    if X[feature].nunique() <= 15:

        plt.figure(figsize=(10, 5))

        sns.boxplot(
            x=df[feature],
            y=y
        )

        plt.title(f"Car Price by {feature}")

        plt.xticks(rotation=30)

        plt.tight_layout()

        plt.savefig(
            f"graphs/{feature}_boxplot.png",
            dpi=300
        )

        plt.close()


# ==================== 9. HANDLE MISSING VALUES ====================

print("\n========== MISSING VALUE HANDLING ==========")

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("Numerical features:", numeric_features)

print("Categorical features:", categorical_features)


# ==================== 10. TRAIN TEST SPLIT ====================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining data:", X_train.shape)

print("Testing data:", X_test.shape)


# ==================== 11. DATA PREPROCESSING ====================

# Numerical data preprocessing.

numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    )
])


# Categorical data preprocessing.

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(handle_unknown="ignore")
    )
])


# Combine preprocessing.

preprocessor = ColumnTransformer([
    (
        "numerical",
        numeric_pipeline,
        numeric_features
    ),
    (
        "categorical",
        categorical_pipeline,
        categorical_features
    )
])


# ==================== 12. CREATE ML MODELS ====================

models = {

    "Linear Regression": LinearRegression(),

    "Decision Tree Regressor": DecisionTreeRegressor(
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    ),

    "Random Forest Regressor": RandomForestRegressor(
        n_estimators=30,
        random_state=42,
        n_jobs=-1
    )

}

print("\nThree machine learning models created.")


# ==================== 13. MODEL TRAINING ====================

results = []

trained_models = {}

model_predictions = {}

print("\n========== MODEL TRAINING ==========")

for name, model in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(
        X_train,
        y_train
    )

    predictions = pipeline.predict(X_test)

    trained_models[name] = pipeline

    model_predictions[name] = predictions

    print(name, "trained successfully!")


# ==================== 14. MODEL EVALUATION ====================

print("\n========== MODEL EVALUATION ==========")

for name, predictions in model_predictions.items():

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        predictions
    )

    results.append({

        "Model": name,

        "MAE": mae,

        "MSE": mse,

        "RMSE": rmse,

        "R2 Score": r2

    })

    print("\nModel:", name)

    print("MAE:", round(mae, 2))

    print("MSE:", round(mse, 2))

    print("RMSE:", round(rmse, 2))

    print("R2 Score:", round(r2, 4))


# ==================== 15. MODEL COMPARISON ====================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE",
    ascending=True
)

print("\n========== FINAL MODEL COMPARISON ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)


# ==================== 16. MODEL COMPARISON GRAPH ====================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="RMSE"
)

plt.title(
    "Comparison of Machine Learning Models",
    fontsize=16
)

plt.xlabel("Models")
plt.ylabel("RMSE (Lower is Better)")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    "graphs/model_comparison.png",
    dpi=300
)

plt.close()


# ==================== 17. R2 SCORE COMPARISON ====================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="R2 Score"
)

plt.title("R2 Score Comparison")

plt.xlabel("Machine Learning Models")
plt.ylabel("R2 Score")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    "graphs/r2_comparison.png",
    dpi=300
)

plt.close()


# ==================== 18. SELECT BEST MODEL ====================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

best_predictions = model_predictions[best_model_name]

print("\n========== BEST MODEL ==========")

print("Selected Model:", best_model_name)


# ==================== 19. ACTUAL VS PREDICTED GRAPH ====================

plt.figure(figsize=(8, 6))

sns.scatterplot(
    x=y_test,
    y=best_predictions
)

minimum = min(
    y_test.min(),
    best_predictions.min()
)

maximum = max(
    y_test.max(),
    best_predictions.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title("Actual vs Predicted Car Prices")

plt.xlabel("Actual Price")

plt.ylabel("Predicted Price")

plt.tight_layout()

plt.savefig(
    "graphs/actual_vs_predicted.png",
    dpi=300
)

plt.close()


# ==================== 20. FEATURE IMPORTANCE ====================

if best_model_name in [
    "Decision Tree Regressor",
    "Random Forest Regressor"
]:

    model = best_model.named_steps["model"]

    fitted_preprocessor = best_model.named_steps[
        "preprocessor"
    ]

    feature_names = (
        fitted_preprocessor.get_feature_names_out()
    )

    importance = model.feature_importances_

    importance_df = pd.DataFrame({

        "Feature": feature_names,

        "Importance": importance

    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    importance_df = importance_df.head(15)

    print("\nImportant Features:")

    print(importance_df)

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature"
    )

    plt.title("Top Features Affecting Car Prices")

    plt.tight_layout()

    plt.savefig(
        "graphs/feature_importance.png",
        dpi=300
    )

    plt.close()


# ==================== 21. SAVE BEST MODEL ====================

joblib.dump(
    best_model,
    "outputs/best_car_price_model.pkl"
)

print("\nBest model saved successfully!")


# ==================== 22. SAMPLE PRICE PREDICTION ====================

print("\n========== SAMPLE CAR PRICE PREDICTION ==========")

# Select one real car from test data.

sample_car = X_test.iloc[[0]]

predicted_price = best_model.predict(
    sample_car
)

print("\nCar Details:")

print(sample_car.to_string(index=False))

print(
    "\nPredicted Car Price:",
    round(predicted_price[0], 2)
)

print(
    "\nActual Car Price:",
    round(y_test.iloc[0], 2)
)


# ==================== 23. SAVE PREDICTION RESULTS ====================

prediction_results = pd.DataFrame({

    "Actual Price": y_test.values,

    "Predicted Price": best_predictions

})

prediction_results.to_csv(
    "outputs/prediction_results.csv",
    index=False
)


# ==================== 24. SAVE PROJECT INFORMATION ====================

project_information = {

    "Project": "Used Car Price Prediction",

    "Project Type": "Regression",

    "Best Model": best_model_name,

    "Target Variable": TARGET_COLUMN,

    "Features": X.columns.tolist()

}

joblib.dump(
    project_information,
    "outputs/project_information.pkl"
)


# ==================== 25. FINAL PROJECT OUTPUT ====================

print("\n")
print("=" * 65)

print("       PROJECT COMPLETED SUCCESSFULLY!")

print("=" * 65)

print("\nProject: Used Car Price Prediction")

print("Models Used:")

print("1. Linear Regression")

print("2. Decision Tree Regressor")

print("3. Random Forest Regressor")

print("\nBest Model:", best_model_name)

print("\nGenerated Files:")

print("1. Model Comparison")

print("2. Prediction Results")

print("3. Best Trained Model")

print("4. EDA Graphs")

print("5. Feature Importance Graph")

print("\nThank You!")

print("=" * 65)