"""Generate EDA figures and a small text summary from the cleaned dataset."""
from pathlib import Path
import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
D=Path("data/final_salary_dataset.csv"); F=Path("outputs/figures"); F.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(D)
plt.figure(); sns.histplot(df["salary_usd"],kde=True); plt.title("Salary Distribution"); plt.xlabel("Annual salary (USD)")
plt.tight_layout(); plt.savefig(F/"salary_distribution.png",dpi=150); plt.close()
plt.figure(); sns.countplot(data=df,y="job_title",order=df.job_title.value_counts().index[:12]); plt.title("Top Job Titles")
plt.tight_layout(); plt.savefig(F/"job_title_analysis.png",dpi=150); plt.close()
plt.figure(); sns.scatterplot(data=df,x="experience_years",y="salary_usd",hue="education",alpha=.65)
plt.title("Experience vs Salary"); plt.tight_layout(); plt.savefig(F/"experience_vs_salary.png",dpi=150); plt.close()
num=df.select_dtypes("number")
plt.figure(figsize=(7,5)); sns.heatmap(num.corr(),annot=True,cmap="coolwarm",fmt=".2f"); plt.title("Correlation Heatmap")
plt.tight_layout(); plt.savefig(F/"correlation_heatmap.png",dpi=150); plt.close()
print("Rows:",len(df)); print("Median salary USD:",round(df.salary_usd.median(),2))
print("EDA figures saved to outputs/figures/")
