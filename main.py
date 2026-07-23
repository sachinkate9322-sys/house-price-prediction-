import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_attributes, cat_attributes):
    # Numerical Pipeline
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy="median")),
        ('std_scaler', StandardScaler())
    ])

    # Categorical Pipeline
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy="most_frequent")),
        ('one_hot_encoder', OneHotEncoder())
    ])

    # Full Pipeline
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attributes),
        ("cat", cat_pipeline, cat_attributes)
    ])

    return full_pipeline

if not os.path.exists(MODEL_FILE):
    # ---------------------------------------------------
    # 1. Load Dataset
    # ---------------------------------------------------

    housing = pd.read_csv("housing.csv")

    # ---------------------------------------------------
    # 2. Create Income Categories for Stratified Sampling
    # ---------------------------------------------------

    housing["income_cat"] = pd.cut(
        housing["median_income"],
        bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
        labels=[1, 2, 3, 4, 5]
    )

    # ---------------------------------------------------
    # 3. Stratified Train-Test Split
    # ---------------------------------------------------

    split = StratifiedShuffleSplit(
        n_splits=1, 
        test_size=0.2,
        random_state=42
    )

    for train_index, test_index in split.split(housing, housing["income_cat"]):
      housing.loc[test_index].drop("income_cat", axis=1).to_csv("input.csv", index=False)
    housing = housing.loc[train_index].drop("income_cat", axis=1)

# ---------------------------------------------------
# 8. Separate Features and Target Variable
# Purpose: Split the dataset into input features (X)
# and target variable (y) for model training.
# ---------------------------------------------------

    housing_labels = housing["median_house_value"].copy()
    housing_features = housing.drop("median_house_value", axis=1)
    
# ---------------------------------------------------
# 9. Identify Numerical and Categorical Features
# Purpose: Select numerical and categorical columns
# for preprocessing.
# ---------------------------------------------------

    num_attributes = housing_features.drop("ocean_proximity", axis=1).columns.tolist()
    cat_attributes = ["ocean_proximity"]
    
# ---------------------------------------------------
# 10. Build Data Preprocessing Pipeline
# Purpose: Create a preprocessing pipeline for
# numerical scaling and categorical encoding.
# ---------------------------------------------------

    pipeline = build_pipeline(num_attributes, cat_attributes)
    pipeline = build_pipeline(num_attributes, cat_attributes)
    housing_prepared = pipeline.fit_transform(housing_features)
    
# ---------------------------------------------------
# 12. Apply Machine Learning Algorithm
# Algorithm: Random Forest Regressor
# Purpose: Train the model using preprocessed data.
# ---------------------------------------------------

    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, housing_labels)
    
# ---------------------------------------------------
# 13. Save Trained Model and Pipeline
# Purpose: Store the trained model and preprocessing
# pipeline for future predictions.
# ---------------------------------------------------

    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print("Model and pipeline saved successfully Or Trained.")

# ---------------------------------------------------
# 14. Load Saved Model and Pipeline
# Purpose: Load the previously trained model and
# preprocessing pipeline.
# ---------------------------------------------------

else:
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)
    print("Model and pipeline loaded successfully.")
    
# ---------------------------------------------------
# 15. Load Input Data for Prediction
# Purpose: Read unseen data for inference.
# ---------------------------------------------------

    input_data = pd.read_csv("input.csv")
    transformed_data = pipeline.transform(input_data)
    
# 16. Predict House Prices   

    predictions = model.predict(transformed_data)
    
# ---------------------------------------------------
# 18. Save Prediction Results
# Purpose: Add predicted house prices to the
# dataset and export the results.
# ---------------------------------------------------

    input_data["median_house_value"] = predictions
    input_data.to_csv("output.csv", index=False)
    print("Inference is completed , results saved to output.csv file.")