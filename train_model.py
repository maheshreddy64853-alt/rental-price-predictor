import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# 1. Load data
df3 = pd.read_csv('Bommanahalli.csv')
df7 = pd.read_csv('Mahadevapura.csv')
df9 = pd.read_csv('Krishnarajapura.csv')
df10 = pd.read_csv('Brookefield (1).csv')

df = pd.concat([df3, df7, df9, df10], ignore_index=True)

# 2. Preprocess
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.fillna(df.mean(numeric_only=True), inplace=True)
df['BHK'] = df['type'].str.extract(r'(\d+)').astype(int)

# 3. Features and target
X = df[['property_size', 'bathroom', 'BHK']]
y = pd.to_numeric(df['rent'], errors='coerce')

# 4. Clean NaNs/Infs
X = X.values.astype(float)
y = np.array(y, dtype=float)
mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
X = X[mask]
y = y[mask]

# 5. Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Save Model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
    
print("Model trained and saved to model.pkl successfully.")
