# Loan_Intelligence_dashboard
🏦 Loan Eligibility Analysis (EDA)

This project analyzes loan application data to understand why some loans get approved while others are rejected. The objective is to clean the data, extract meaningful insights, and prepare an ML-ready dataset. An interactive Streamlit dashboard is built so that even non-technical users can explore the analysis easily.

**What this project covers**

• Dataset health check (rows, features, missing values)

• Univariate analysis for individual feature behavior

• Bivariate analysis to study relationships between features

• Missing value handling

• Outlier detection using IQR and winsorization

• Target analysis to understand approval vs rejection patterns

• Final cleaned dataset ready for machine learning

**Key insights**

• Credit history strongly impacts loan approval

• Income alone is not sufficient for approval

• Loan amount relative to income matters

• Outliers can distort decisions if not treated properly

• Clean data improves fairness and model accuracy

**Tools used**

Python, Pandas, NumPy, Plotly, Streamlit

**Run the project**

pip install -r requirements.txt

streamlit run app.py
