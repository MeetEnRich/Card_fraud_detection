import pandas as pd
from river import anomaly, preprocessing
import pickle
import os

print("Loading dataset...")
df = pd.read_csv('data/creditcard.csv')

print("Initializing model...")
scaler = preprocessing.MinMaxScaler()
hst = anomaly.HalfSpaceTrees(
    n_trees=25,
    height=15,
    window_size=250,
    seed=42
)

feature_cols = [col for col in df.columns if col not in ['Class']]

print("Pre-training on the first 50,000 transactions...")
# Train on the first 50k to give it a baseline
for i, row in df.iloc[:50000].iterrows():
    x = row[feature_cols].to_dict()
    scaler.learn_one(x)
    x_scaled = scaler.transform_one(x)
    # Score first, then learn (Prequential)
    _ = hst.score_one(x_scaled)
    hst.learn_one(x_scaled)
    
    if i % 10000 == 0 and i > 0:
        print(f"Processed {i} transactions...")

print("Saving models to outputs/ ...")
with open('outputs/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
    
with open('outputs/hst_model.pkl', 'wb') as f:
    pickle.dump(hst, f)

print("Models saved successfully!")
