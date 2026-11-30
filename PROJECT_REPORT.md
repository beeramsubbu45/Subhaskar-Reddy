# Project Report: Employee Salary Prediction & Career Analytics Dashboard Using ANN

## 1. Project objective
Develop an end-to-end Artificial Neural Network regression workflow that estimates an employee's expected annual salary from job title, experience, education, skills, company size, employment type and location. The dashboard also presents career and salary analytics.

## 2. Dataset information
The project schema contains job title, experience, education, skills, company size, employment type, location and annual salary. The included starter dataset is synthetic and exists only to validate the code path. For final academic submission, replace it with a licensed public salary dataset (for example, an appropriate Kaggle dataset) and document its URL, access date, licence, row count, currency and pay period.

## 3. Data collection
`scrape_jobs.py` requests public RemoteOK job data and parses public We Work Remotely RSS feeds. It saves job title, tags/skills, location, employment type, company, URL and salary when a salary can be parsed. Many postings do not publish salary; scraped postings are therefore not assumed to be labelled training examples. Add a separate salary dataset as `data/kaggle_salary.csv`.

## 4. Data cleaning and feature engineering
`prepare_data.py` normalizes common column names, converts salary and experience to numeric values, removes duplicate rows, drops records without a usable salary/job title, removes non-positive and implausibly high salary values, fills categorical missing values with Unknown and fills missing experience with the median. `train.py` imputes numeric/categorical fields, standardizes experience and one-hot encodes categorical features. The dataset is split into 80% training and 20% test data.

## 5. Exploratory data analysis
`eda.py` produces salary distribution, job-title frequency, experience-versus-salary and numeric correlation plots. Discuss patterns only after inspecting figures from the actual selected dataset; do not interpret synthetic data as labour-market evidence.

## 6. ANN architecture
The Keras sequential network contains an input layer based on transformed feature count, two Dense hidden layers with ReLU activation and dropout, and one Dense output neuron with linear activation. The linear output is appropriate for a continuous regression target. Adam optimizer minimizes mean squared error; MAE is also monitored.

## 7. Training and optimization
The training script compares three configurations (64 neurons/0.001 learning rate, 128/0.001, 128/0.0005), uses a validation split and early stopping, and restores the best validation weights. The best configuration is saved to `models/salary_ann.keras`; the fitted preprocessing pipeline is saved separately to `models/preprocessor.joblib`.

## 8. Model evaluation and results
After running `python train.py`, copy the actual MAE, MSE, RMSE and R² values from `outputs/metrics.json` into this section. Also record the final dataset row count and whether it is synthetic or real. Do not invent evaluation results. Training and validation loss and actual-versus-predicted plots are saved under `outputs/figures/`.

## 9. Streamlit application
`app.py` provides salary prediction, career analytics, dataset exploration with CSV download, model performance, and project information. The prediction page accepts employee/job attributes and displays the estimated annual salary.

## 10. Challenges
Potential challenges include inconsistent column names, missing salary values, mixed salary currencies/pay periods, sparse categories, job-title variation, website rate limits and overfitting. Address these through documented schema mapping, salary standardization, missing-value handling, cautious scraping and validation monitoring.

## 11. Conclusion
The project demonstrates a complete ANN regression pipeline and an interactive dashboard. Its practical reliability depends on the quality, size, representativeness and currency consistency of the real salary dataset. The synthetic starter data must be replaced before drawing real-world conclusions.
