import joblib
from xgboost import XGBRegressor
from pathlib import Path
from preprocessing import  add_lag_24, cyclical_features
import pandas as pd

DATA_PATH = Path("data/ads.csv")
MODELS_DIR = Path("models")


def main():

    artifact = joblib.load(MODELS_DIR / "xgb_ads_model.pkl")

    # load data

    df = pd.read_csv(DATA_PATH)
    pipe = artifact['model']
    df['hour'] = pd.to_datetime(df['Time']).dt.hour
    X = df[['hour', 'Ads']]
    y = df['Ads']

    pipe.fit(X, y)
    artifact['model'] = pipe
    artifact['version'] += 1
    joblib.dump(artifact, MODELS_DIR / "xgb_ads_model.pkl")

if __name__ == "__main__":
    main()