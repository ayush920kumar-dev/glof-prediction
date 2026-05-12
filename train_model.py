import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# Load the cleaned dataset
# Make sure 'cleaned_glof_data.csv' is in the same folder
df = pd.read_csv('cleaned_glof_data.csv')

# Encode Categorical Data
le_lake = LabelEncoder()
df['Lake_type_n'] = le_lake.fit_transform(df['Lake_type'])
le_country = LabelEncoder()
df['Country_n'] = le_country.fit_transform(df['Country'])

# Select Features
X = df[['Lat_lake', 'Lon_lake', 'Elev_lake', 'Lake_type_n', 'Country_n', 'Region_HiMAP']]
y = df['High_Impact']

# Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# SAVE the outputs
joblib.dump(model, 'glof_model.pkl')
joblib.dump(le_lake, 'le_lake.pkl')
joblib.dump(le_country, 'le_country.pkl')

print("Success: Model and Encoders saved as .pkl files!")