
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path
st.set_page_config(page_title="Hotel Booking Cancellation Prediction", layout="wide")
st.title("Hotel Booking Cancellation Prediction Dashboard")
st.caption("Naive Bayes model: predict whether a booking will be stayed/check-out or canceled.")
DATA_PATH = Path("hotel_bookings_cleaned.csv")
MODEL_PATH = Path("naive_bayes_model.joblib")
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)
label_map = {0:"Stayed", 1:"Canceled"}
col1, col2, col3, col4 = st.columns(4)
col1.metric("Rows", f"{len(df):,}")
col2.metric("Cancellation rate", f"{df['is_canceled'].mean():.1%}")
col3.metric("Average lead time", f"{df['lead_time'].mean():.1f} days")
col4.metric("Average ADR", f"{df['adr'].mean():.2f}")
st.sidebar.header("Filters")
hotels = st.sidebar.multiselect("Hotel", sorted(df['hotel'].unique()), default=sorted(df['hotel'].unique()))
segments = st.sidebar.multiselect("Market segment", sorted(df['market_segment'].unique()), default=sorted(df['market_segment'].unique()))
view = df[df['hotel'].isin(hotels) & df['market_segment'].isin(segments)]
st.subheader("EDA")
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(px.histogram(view, x='lead_time', color=view['is_canceled'].map(label_map), nbins=50, title='Lead Time by Outcome'), use_container_width=True)
with c2:
    monthly = view.groupby('arrival_date_month')['is_canceled'].mean().reset_index()
    st.plotly_chart(px.bar(monthly, x='arrival_date_month', y='is_canceled', title='Monthly Cancellation Rate'), use_container_width=True)
st.plotly_chart(px.bar(view.groupby('deposit_type')['is_canceled'].mean().reset_index(), x='deposit_type', y='is_canceled', title='Cancellation Rate by Deposit Type'), use_container_width=True)
st.subheader("Single Prediction")
with st.form("predict_form"):
    hotel = st.selectbox("Hotel", sorted(df['hotel'].unique()))
    lead_time = st.number_input("Lead time", 0, 800, 90)
    month = st.selectbox("Arrival month", sorted(df['arrival_date_month'].unique()))
    market_segment = st.selectbox("Market segment", sorted(df['market_segment'].unique()))
    distribution_channel = st.selectbox("Distribution channel", sorted(df['distribution_channel'].unique()))
    deposit_type = st.selectbox("Deposit type", sorted(df['deposit_type'].unique()))
    customer_type = st.selectbox("Customer type", sorted(df['customer_type'].unique()))
    adr = st.number_input("ADR", 0.0, 1000.0, 100.0)
    adults = st.number_input("Adults", 1, 10, 2)
    children = st.number_input("Children", 0, 10, 0)
    babies = st.number_input("Babies", 0, 10, 0)
    special = st.number_input("Special requests", 0, 5, 0)
    submitted = st.form_submit_button("Predict")
if submitted:
    base = df.drop(columns=['is_canceled','reservation_status','reservation_status_date','arrival_date','adr_original'], errors='ignore').iloc[[0]].copy()
    base.loc[:, :] = base.iloc[0]
    base['hotel']=hotel; base['lead_time']=lead_time; base['arrival_date_month']=month
    base['market_segment']=market_segment; base['distribution_channel']=distribution_channel
    base['deposit_type']=deposit_type; base['customer_type']=customer_type; base['adr']=adr
    base['adults']=adults; base['children']=children; base['babies']=babies
    base['total_guests']=adults+children+babies; base['total_of_special_requests']=special
    base['total_nights']=int(base['stays_in_weekend_nights'].iloc[0]+base['stays_in_week_nights'].iloc[0])
    pred = model.predict(base)[0]
    prob = model.predict_proba(base)[0,1]
    st.success(f"Prediction: {label_map[int(pred)]}; cancellation probability = {prob:.1%}")
st.subheader("Data Preview")
st.dataframe(view.head(300), use_container_width=True)
