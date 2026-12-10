import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42

df = pd.read_csv(r"data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Valeurs manquantes dans la colonne 'TotalCharges'
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

# Drop customerID, n'apporte pas d'infos
df = df.drop('customerID', axis=1)

# Encodage des colonnes catégorielles
cat_cols = df.select_dtypes(include=['object', 'str']).columns
for col in cat_cols:
    df[col] = LabelEncoder().fit_transform(df[col])

X = df.drop('Churn', axis=1)
y = df['Churn']

# Séparation des données 50/20/30
X_train, X_temp, y_train, y_temp = train_test_split(X, y, 
                                                    test_size=0.5, 
                                                    random_state=RANDOM_SEED,
                                                    stratify=y)

X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp,
                                                test_size=0.6,
                                                random_state=RANDOM_SEED,
                                                stratify=y_temp)

# Normalisation des données
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

np.savez('data/split_data.npz', X_train=X_train, y_train=y_train,
         X_val=X_val, y_val=y_val,
         X_test=X_test, y_test=y_test)