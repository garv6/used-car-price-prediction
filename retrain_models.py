"""
Script to retrain models using the current scikit-learn version
This will fix the InconsistentVersionWarning errors
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

print("Loading and preparing data...")
# Load the data
my_data = pd.read_csv("cars.csv")
my_data.dropna(inplace=True)

# Drop unnecessary columns
my_data = my_data.drop(['Car_ID', "Model"], axis=1)

# Create and fit label encoders
print("Encoding categorical variables...")
Lbl_brand = LabelEncoder()
Lbl_fuel = LabelEncoder()
Lbl_transmission = LabelEncoder()
Lbl_owner = LabelEncoder()

my_data['Brand'] = Lbl_brand.fit_transform(my_data['Brand'])
my_data["Fuel_Type"] = Lbl_fuel.fit_transform(my_data["Fuel_Type"])
my_data['Transmission'] = Lbl_transmission.fit_transform(my_data['Transmission'])
my_data["Owner_Type"] = Lbl_owner.fit_transform(my_data["Owner_Type"])

# Prepare features and target
X = my_data.drop(["Price"], axis=1)
y = my_data["Price"]
y = pd.DataFrame(y)

# Create and fit scalers
print("Scaling features and target...")
scalerX = StandardScaler(copy=True, with_mean=True, with_std=True)
X_scaled = scalerX.fit_transform(X)

scalery = StandardScaler(copy=True, with_mean=True, with_std=True)
y_scaled = scalery.fit_transform(y)
y_scaled = y_scaled.ravel()

# Split the data
print("Splitting data into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.33, random_state=42, shuffle=True)

# Train the model
print("Training RandomForestRegressor model...")
reg_model = RandomForestRegressor(n_estimators=150, random_state=33)
reg_model.fit(X_train, y_train)

# Save the models and encoders with current scikit-learn version
print("Saving models and encoders...")
joblib.dump(reg_model, 'Rf.joblib')
joblib.dump(scalerX, 'scalerX.joblib')
joblib.dump(scalery, 'scalery.joblib')
joblib.dump(Lbl_brand, 'Lbl_brand.joblib')
joblib.dump(Lbl_fuel, 'Lbl_fuel.joblib')
joblib.dump(Lbl_transmission, 'Lbl_tran.joblib')
joblib.dump(Lbl_owner, 'Lbl_owner.joblib')

print("Done! All models have been recreated with the current scikit-learn version.")
