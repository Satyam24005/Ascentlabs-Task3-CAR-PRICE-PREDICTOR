# Car Price Predictor 🚗

## Project Overview

Car Price Predictor is a Machine Learning project developed to predict the selling price of used cars based on various features. It uses a Random Forest Regression algorithm to estimate car prices by analyzing historical car data.

## Objectives

- Analyze used car datasets.
- Understand the relationship between car features and selling prices.
- Perform data cleaning and preprocessing.
- Train a Machine Learning regression model.
- Evaluate model performance using regression metrics.
- Predict used car selling prices.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Dataset Features

The dataset contains the following columns:

| Feature | Description |
|---|---|
| Car_Name | Name of the car |
| Year | Manufacturing year |
| Selling_Price | Actual selling price |
| Present_Price | Current showroom price |
| Kms_Driven | Total kilometres driven |
| Fuel_Type | Petrol, Diesel or CNG |
| Seller_Type | Dealer or Individual |
| Transmission | Manual or Automatic |
| Owner | Number of previous owners |

## Machine Learning Algorithm

**Random Forest Regressor**

The model learns patterns from historical car data and predicts the selling price based on the provided features.

## Project Workflow

1. Import required libraries.
2. Load the car dataset.
3. Perform data exploration.
4. Clean and preprocess the dataset.
5. Visualize car price distributions.
6. Separate input features and target variable.
7. Split data into training and testing sets.
8. Train the Random Forest Regression model.
9. Predict car selling prices.
10. Evaluate model performance.
11. Save the trained model using Joblib.

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

## Installation

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

## How to Run

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate to the project folder:

```bash
cd Car-Price-Predictor
```

3. Run the Python file:

```bash
python Task3.py
```

## Output

- Car price distribution visualization.
- Car manufacturing year vs selling price visualization.
- Actual vs predicted car price comparison.
- Model evaluation results.
- Saved trained model (`car_price_model.pkl`).

## Learning Outcomes

- Understanding Regression in Machine Learning.
- Learning data preprocessing and feature handling.
- Exploring relationships between car features and prices.
- Training and evaluating Random Forest Regression models.
- Understanding numerical prediction using Machine Learning.

## Author

**Satyam Mishra**

