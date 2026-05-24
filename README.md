# Hotel Booking Cancellation Prediction Project

Target: predict whether a booking is stayed/check-out (0) or canceled (1).  
Model: Gaussian Naive Bayes with preprocessing pipeline.

## Local run
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Then open: http://localhost:8501

## Deployment
Upload these files to GitHub and deploy to Streamlit Community Cloud. Entry file: `streamlit_app.py`.

## Key metrics
- Accuracy: 0.4646
- Precision for canceled: 0.4079
- Recall for canceled: 0.9836
- F1 for canceled: 0.5767
- ROC-AUC: 0.5731

## Data cleaning
- Missing children filled with 0.
- Missing country filled with Unknown.
- Missing agent/company filled with 0, interpreted as no recorded agent/company.
- Rows with zero total guests removed: 180.
- ADR <= 0 or ADR > 1000 replaced by hotel-room-month median: 1812 values.
- Leakage columns removed for modeling: reservation_status and reservation_status_date.
