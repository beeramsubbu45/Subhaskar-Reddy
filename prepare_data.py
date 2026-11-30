"""Clean and combine a public salary dataset with scraped job metadata."""
from pathlib import Path
import pandas as pd
import numpy as np

DATA=Path("data")
REQUIRED=["job_title","experience_years","education","skills","company_size","employment_type","location","salary_usd"]

def normalize_columns(df):
    aliases={
      "job title":"job_title","title":"job_title","experience":"experience_years","years_experience":"experience_years",
      "education level":"education","company size":"company_size","employment type":"employment_type",
      "salary":"salary_usd","annual_salary":"salary_usd","salary_in_usd":"salary_usd","salary in usd":"salary_usd","skills":"skills",
      "location":"location","job_title":"job_title","experience_years":"experience_years","salary_usd":"salary_usd"
    }
    df=df.copy()
    df.columns=[str(c).strip().lower().replace("_"," ") for c in df.columns]
    df=df.rename(columns={c:aliases.get(c,c.replace(" ","_")) for c in df.columns})
    return df

def main():
    demo=pd.read_csv(DATA/"demo_salary_dataset_SYNTHETIC.csv")
    # Replace/augment using a Kaggle CSV copied to data/kaggle_salary.csv.
    kaggle=DATA/"kaggle_salary.csv"
    if kaggle.exists():
        real=normalize_columns(pd.read_csv(kaggle))
        # Add absent schema columns as missing, preserving the supplied source data.
        for c in REQUIRED:
            if c not in real: real[c]=np.nan
        real=real[REQUIRED]
        df=pd.concat([real,demo],ignore_index=True) if "--include-demo" in __import__("sys").argv else real
        print("Using Kaggle dataset" + (" plus synthetic demo rows." if "--include-demo" in __import__("sys").argv else "."))
    else:
        df=demo.copy()
        print("WARNING: No Kaggle dataset found. Training data is synthetic demonstration data.")
    for c in REQUIRED:
        if c not in df: df[c]=np.nan
    df=df[REQUIRED].copy()
    df["salary_usd"]=pd.to_numeric(df["salary_usd"],errors="coerce")
    df["experience_years"]=pd.to_numeric(df["experience_years"],errors="coerce")
    df=df.drop_duplicates()
    df=df.dropna(subset=["salary_usd","job_title"])
    df=df[(df.salary_usd>0)&(df.salary_usd<2_000_000)]
    for c in ["education","skills","company_size","employment_type","location"]:
        df[c]=df[c].fillna("Unknown").astype(str).str.strip()
    df["job_title"]=df["job_title"].astype(str).str.strip()
    df["experience_years"]=df["experience_years"].fillna(df["experience_years"].median())
    df.to_csv(DATA/"final_salary_dataset.csv",index=False)
    print(f"Saved {len(df)} cleaned rows to data/final_salary_dataset.csv")
if __name__=="__main__": main()
