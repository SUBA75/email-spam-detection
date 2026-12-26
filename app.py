import joblib
import streamlit as st

model = joblib.load("spam_model.joblib")
st.title("Email Spam Detector")
text = st.text_area("Paste an email")
if st.button("Check") and text.strip():
    prob = model.predict_proba([text])[0][1]
    if prob >= 0.5:
        st.error(f"Spam (probability {prob:.0%})")
    else:
        st.success(f"Not spam (spam probability {prob:.0%})")
