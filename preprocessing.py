import numpy as np 

def cyclical_features(hr):
    return np.c_[np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)]


def add_lag_24(df):
    df = df.copy()
    df['Ads_lag_24'] = df['Ads'].shift(24)
    df.drop('Ads', axis=1, inplace=True)
    return df