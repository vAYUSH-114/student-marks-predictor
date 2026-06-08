import streamlit as st
import numpy as np
import joblib
import warnings
import pandas as pd
warnings.filterwarnings("ignore")



model = joblib.load("student_marks_predictor.pkl")

st.title("Student Marks Predictor")
study_hours = st.slider("Studey housrs per day",0.0,12.0,0.0)
attendence = st.slider("Attendence",0.0,100.0,0.0)
mentel_helath = st.slider("Mentel Helath rating (1-10)",1,10,5)
sleep_hours = st.slider("Sleep hours per day",0.0,12.0,0.0)
part_time_job = st.selectbox("Part-time job",("Yes","No" ))

# ptj_encoded = 1 if part_time_job == "Yes" else 0

if st.button("Predict your marks"):
    input_df = pd.DataFrame([{
        "study_hours_per_day": study_hours,
        "attendance_percentage": attendence,
        "mental_health_rating": mentel_helath,
        "sleep_hours": sleep_hours,
        "part_time_job": part_time_job
    }])

    prediction = model.predict(input_df)[0]
    prediction = min(100, max(0, prediction))

    st.success(f"Predicted score: {prediction:.2f}%")

    # Show emoji + motivational quote based on score
    if prediction >= 85:
        st.write("😃 🎉 Excellent performance!")
        st.info("“Success is the sum of small efforts, repeated day in and day out.”")
    elif prediction >= 70:
        st.write("🙂 👍 Good job!")
        st.info("“Keep pushing forward — consistency beats intensity.”")
    elif prediction >= 50:
        st.write("😐 Keep improving!")
        st.info("“Don’t watch the clock; do what it does. Keep going.”")
    else:
        st.write("😢 Don’t give up!")
        st.info("“Failure is simply the opportunity to begin again, this time more intelligently.”")

    # Optional: progress bar
    st.progress(int(prediction))

