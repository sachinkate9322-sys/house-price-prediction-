# 🏠 California Housing Price Prediction

A Machine Learning project that predicts **California house prices** using the **California Housing Dataset**. The project uses a complete preprocessing pipeline and a **Random Forest Regressor** to train and make predictions on unseen data.

---

## 📌 Project Overview

This project demonstrates a complete end-to-end Machine Learning workflow:

- Load and analyze the dataset
- Perform stratified train-test splitting
- Handle missing values
- Scale numerical features
- Encode categorical features
- Train a Random Forest Regression model
- Save the trained model and preprocessing pipeline
- Load the saved model for future predictions
- Generate predictions on unseen data

---

## 📂 Project Structure

```
├── housing.csv          # Original dataset
├── input.csv            # Test dataset for prediction
├── output.csv           # Prediction results
├── model.pkl            # Trained Random Forest model
├── pipeline.pkl         # Data preprocessing pipeline
├── train.py             # Training and inference script
└── README.md
```

---

## 🚀 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

---

## ⚙️ Machine Learning Workflow

### 1. Load Dataset

Reads the California Housing dataset using Pandas.

```python
housing = pd.read_csv("housing.csv")
```

---

### 2. Stratified Sampling

Creates income categories and performs Stratified Shuffle Split to ensure balanced train-test distribution.

- Creates `income_cat`
- Uses `StratifiedShuffleSplit`
- Saves test data as `input.csv`

---

### 3. Data Preprocessing

A preprocessing pipeline is created using **ColumnTransformer**.

#### Numerical Features

- Median Imputation
- Standard Scaling

#### Categorical Features

- Most Frequent Imputation
- One-Hot Encoding

Pipeline Components:

- SimpleImputer
- StandardScaler
- OneHotEncoder
- ColumnTransformer

---

### 4. Model Training

The project uses

**Random Forest Regressor**

```python
RandomForestRegressor(random_state=42)
```

The model is trained using the transformed dataset.

---

### 5. Save Model

After training, both the model and preprocessing pipeline are saved using Joblib.

```python
model.pkl
pipeline.pkl
```

This avoids retraining every time.

---

### 6. Model Loading

If the model already exists, the project loads

- model.pkl
- pipeline.pkl

instead of training again.

---

### 7. Prediction

The saved pipeline transforms new input data before prediction.

```python
pipeline.transform(input_data)
```

The trained model predicts the house prices.

---

### 8. Output Generation

Predicted house prices are added to the dataset and exported as

```
output.csv
```

---

## 📊 Features Used

### Numerical Features

- longitude
- latitude
- housing_median_age
- total_rooms
- total_bedrooms
- population
- households
- median_income

### Categorical Feature

- ocean_proximity

### Target Variable

- median_house_value

---

## ▶️ How to Run

### Install Dependencies

```bash
pip install pandas numpy scikit-learn joblib
```

### Run the Project

```bash
python train.py
```

If no trained model exists:

- Model will be trained.
- model.pkl and pipeline.pkl will be created.

If model already exists:

- Saved model will be loaded.
- Predictions will be generated.
- output.csv will be created.

---

## 📁 Output Files

| File | Description |
|------|-------------|
| model.pkl | Trained Random Forest Model |
| pipeline.pkl | Data Preprocessing Pipeline |
| input.csv | Test Dataset |
| output.csv | Predicted House Prices |

---

## 🎯 Learning Outcomes

This project demonstrates:

- Data preprocessing using pipelines
- Feature engineering
- Stratified sampling
- Handling missing values
- Feature scaling
- Categorical encoding
- Model training
- Model persistence using Joblib
- Prediction on unseen data
- End-to-end Machine Learning workflow

---

## 👨‍💻 Author

**Sachin Kate**

IT Engineering Student (2027)

Interested in:

- Data Science
- Machine Learning
- Deep Learning
- Python Development

---

⭐ If you found this project useful, don't forget to **Star** the repository.