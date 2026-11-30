"""Streamlit application: salary prediction, career analytics, dataset explorer and model metrics."""
from pathlib import Path
import json, joblib, numpy as np, pandas as pd, streamlit as st
from tensorflow import keras
st.set_page_config(page_title="Employee Salary & Career Analytics",page_icon="📊",layout="wide")
st.title("Employee Salary Prediction & Career Analytics")
st.caption("Artificial Neural Network (ANN) | Educational decision-support tool")
DATA=Path("data/final_salary_dataset.csv"); MODEL=Path("models/salary_ann.keras")
PRE=Path("models/preprocessor.joblib")
if not (DATA.exists() and MODEL.exists() and PRE.exists()):
    st.error("Project files are not ready. Follow README.md: prepare data, run EDA, train the ANN, then restart Streamlit.")
    st.stop()
df=pd.read_csv(DATA)
@st.cache_resource
def load_assets(): return keras.models.load_model(MODEL),joblib.load(PRE)
model,pre=load_assets()
page=st.sidebar.radio("Navigate",["Salary Prediction","Career Analytics","Dataset Explorer","Model Performance","About Project"])
if page=="Salary Prediction":
    st.subheader("Predict expected annual salary")
    a,b=st.columns(2)
    with a:
        title=st.selectbox("Job title",sorted(df.job_title.dropna().astype(str).unique()))
        exp=st.slider("Experience (years)",0,40,3)
        education=st.selectbox("Education",sorted(df.education.dropna().astype(str).unique()))
    with b:
        skills=st.text_input("Skills (comma-separated)","Python, SQL, Communication")
        size=st.selectbox("Company size",sorted(df.company_size.dropna().astype(str).unique()))
        emp=st.selectbox("Employment type",sorted(df.employment_type.dropna().astype(str).unique()))
        location=st.selectbox("Location",sorted(df.location.dropna().astype(str).unique()))
    if st.button("Predict Salary",type="primary"):
        row=pd.DataFrame([{"experience_years":exp,"job_title":title,"education":education,"skills":skills,
                           "company_size":size,"employment_type":emp,"location":location}])
        x=pre.transform(row).astype("float32")
        salary=float(model.predict(x,verbose=0).ravel()[0])
        st.metric("Estimated annual salary",f"${salary:,.0f} USD")
        st.info("This is a model estimate, not a guaranteed offer. Accuracy depends on dataset coverage and salary quality.")
elif page=="Career Analytics":
    st.subheader("Career and salary trends")
    c1,c2,c3=st.columns(3)
    c1.metric("Records",f"{len(df):,}"); c2.metric("Median salary",f"${df.salary_usd.median():,.0f}")
    c3.metric("Job titles",df.job_title.nunique())
    st.bar_chart(df.groupby("job_title").salary_usd.median().sort_values(ascending=False).head(15))
    st.line_chart(df.groupby("experience_years").salary_usd.median().sort_index())
    st.caption("Charts describe the loaded dataset; they do not establish causal effects.")
elif page=="Dataset Explorer":
    st.subheader("Explore the cleaned dataset")
    search=st.text_input("Filter job title")
    view=df[df.job_title.str.contains(search,case=False,na=False)] if search else df
    st.write(f"{len(view):,} matching records")
    st.dataframe(view,use_container_width=True)
    st.download_button("Download filtered CSV",view.to_csv(index=False).encode(), "salary_dataset_filtered.csv","text/csv")
elif page=="Model Performance":
    st.subheader("ANN evaluation")
    mpath=Path("outputs/metrics.json")
    if mpath.exists():
        m=json.loads(mpath.read_text())
        c=st.columns(4)
        for col,key in zip(c,["MAE","MSE","RMSE","R2"]): col.metric(key,f"{m[key]:,.3f}")
        st.json(m)
    else: st.warning("Run train.py to create evaluation metrics.")
    for p in [Path("outputs/figures/training_validation_loss.png"),Path("outputs/figures/actual_vs_predicted.png")]:
        if p.exists(): st.image(str(p),caption=p.stem)
elif page=="About Project":
    st.markdown("""
    **Objective:** estimate annual salary from professional attributes using a feed-forward ANN regression model.

    **Workflow:** public job-posting collection → salary dataset integration → cleaning → EDA → feature engineering
    (one-hot encoding and scaling) → train/test split → Keras ANN → evaluation → Streamlit deployment.

    **Important data note:** the bundled starter CSV is synthetic demonstration data. Replace it with a properly
    licensed public salary dataset for meaningful real-world evaluation. Public job posts frequently omit salary,
    so scraped postings are useful for job/skill analytics but may not be sufficient as labelled training rows.
    """)
