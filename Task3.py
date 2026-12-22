
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("used_cars.csv")

print("First Five Records")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

df = df.drop_duplicates()
df = df.dropna(subset=["price_inr"])
df = df[df["price_inr"] > 0]

df = df.drop(columns=["car_id"])

print("\nStatistical Summary")
print(df.describe())

plt.figure(figsize=(8, 5))
sns.histplot(df["price_inr"], kde=True)
plt.title("Used Car Price Distribution")
plt.xlabel("Car Price (INR)")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="year", y="price_inr")
plt.title("Car Price by Manufacturing Year")
plt.xlabel("Manufacturing Year")
plt.ylabel("Car Price (INR)")
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="fuel", y="price_inr")
plt.title("Car Price by Fuel Type")
plt.xlabel("Fuel Type")
plt.ylabel("Car Price (INR)")
plt.xticks(rotation=30)
plt.show()

X = df.drop("price_inr", axis=1)
y = df["price_inr"]

numeric_cols = X.select_dtypes(include=np.number).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_cols),
    ("categorical", categorical_transformer, categorical_cols)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Pipeline([
    ("preprocessing", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.xlabel("Actual Car Price (INR)")
plt.ylabel("Predicted Car Price (INR)")
plt.title("Actual vs Predicted Car Prices")
plt.show()

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nSample Predictions")
print(results.head(10))

joblib.dump(model, "car_price_model.pkl")

print("\nModel saved successfully!")
print("\nProject Completed Successfully!")
