import streamlit as st
from plotly import graph_objs as go
st.title("Ads Prediction App")
from preprocessing import add_lag_24, cyclical_features
import numpy as np
import pandas as pd
import joblib

horizon = st.text_input("Enter hoirzont in hours", value="24", key="horizon")
try:
    horizon = int(horizon)
except:
    st.error("Please enter a valid integer for horizon.")
    st.stop()

DATA_PATH = "data/ads.csv"
MODELS_DIR = "models"
artifact = joblib.load(f"{MODELS_DIR}/xgb_ads_model.pkl")
pipe = artifact['model']
df = pd.read_csv(DATA_PATH)
df['Time'] = pd.to_datetime(df['Time'])
df = pd.concat([df,
           pd.DataFrame({'Time': df['Time'].max() + pd.to_timedelta(np.arange(0, horizon+1), unit='h')})])
df['hour'] = pd.to_datetime(df['Time']).dt.hour

X = df[['hour', 'Ads']]
y = df['Ads']
preds = pipe.predict(X)
df['Predictions'] = preds
fig = go.Figure()
fig.add_trace(go.Scatter(x=df['Time'], y=df['Ads'], mode='lines+markers', name='Actual Ads',
                         line=dict(color='red')))
fig.add_trace(go.Scatter(x=df['Time'], y=df['Predictions'], mode='lines+markers', name='Predicted Ads'))
fig.update_layout(title='Ads Prediction', xaxis_title='Time', yaxis_title='Number of Ads',
                  width = 1200)
st.plotly_chart(fig, width='stretch')

