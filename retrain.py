import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from kaggle.api.kaggle_api_extended import KaggleApi
import os

print("Downloading dataset...")
os.environ['KAGGLE_CONFIG_DIR'] = os.path.expanduser('~/.kaggle')
api = KaggleApi()
api.authenticate()
api.dataset_download_files(
    'camnugent/california-housing-prices',
    path='./housing_data',
    unzip=True
)

print("Loading data...")
df = pd.read_csv('housing_data/housing.csv')

# Clean
df['total_bedrooms'].fillna(df['total_bedrooms'].median(), inplace=True)
df = df[df['median_house_value'] < 500001]
df = df[df['total_rooms'] < 10000]

# Feature engineering
df['rooms_per_household'] = df['total_rooms'] / df['households']
df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']
df['population_per_household'] = df['population'] / df['households']

# Encode
df = pd.get_dummies(df, columns=['ocean_proximity'])

# Features
X = df.drop(['median_house_value', 'total_rooms',
             'total_bedrooms', 'population', 'households'], axis=1)
y = df['median_house_value']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train
print("Training model...")
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_scaled, y_train)

# Save
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('features.pkl', 'wb') as f:
    pickle.dump(X.columns.tolist(), f)

print("✅ Model saved! Run python app.py to start the server.")