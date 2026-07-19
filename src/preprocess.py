import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_and_clean(path):
    df = pd.read_csv(path)

    # Fix TotalCharges (blank strings -> NaN -> numeric)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())


    # Drop ID column - not predictive
    df.drop('customerID', axis=1, inplace=True)

    # Target to binary
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    return df

def encode_features(df):
    df_encoded = df.copy()
    cat_cols = df_encoded.select_dtypes(include='object').columns

    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])
        encoders[col] = le

    return df_encoded, encoders