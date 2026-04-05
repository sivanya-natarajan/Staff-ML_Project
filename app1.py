import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_excel("teacher_health_dataset_50.xlsx")

# Fill missing values
df = df.ffill()

# Encode categorical columns
label_encoders = {}
for col in df.columns:
    if df[col].dtype == 'object':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

# Target column
target_column = df.columns[-1]

X = df.drop(target_column, axis=1)
y = df[target_column]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

print("✅ Model trained successfully")

# User input
print("\nEnter teacher details:\n")

inputs = []
for col in X.columns:
    if col in label_encoders:
        print(f"{col} options:", list(label_encoders[col].classes_))
        val = input(f"Enter {col}: ")
        val = label_encoders[col].transform([val])[0]
    else:
        val = float(input(f"{col}: "))
    inputs.append(val)

inputs = np.array(inputs).reshape(1, -1)

# Prediction
prediction = model.predict(inputs)[0]

# Convert output back
if target_column in label_encoders:
    prediction = label_encoders[target_column].inverse_transform([prediction])[0]

print("\n🎯 Predicted Health Risk:", prediction)