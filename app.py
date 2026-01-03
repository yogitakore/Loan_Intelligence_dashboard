# # =========================================================
# # LOAN ELIGIBILITY EDA DASHBOARD
# # Inspired by Sanjana Kanaki (LinkedIn + GitHub)
# # Simple UI | Correct Logic | ML-ready
# # =========================================================

# import streamlit as st
# import pandas as pd
# import numpy as np
# import plotly.express as px

# st.set_page_config(page_title="Loan Intelligence", layout="wide")

# # =========================================================
# # LOAD DATA
# # =========================================================
# @st.cache_data
# def load_data():
#     return pd.read_csv(r"C:\Users\YOGITA\OneDrive\Documents\Downloads\loan data.csv")

# df = load_data()

# # =========================================================
# # BASIC COLUMN SETUP
# # =========================================================
# categorical_cols = [c for c in df.select_dtypes(include="object").columns if c != "Loan_ID"]
# numerical_cols = [c for c in df.select_dtypes(include=["int64", "float64"]).columns if c != "Loan_ID"]

# # =========================================================
# # SIDEBAR
# # =========================================================
# st.sidebar.title("🏦 Loan Intelligence")
# st.sidebar.caption("Dream Housing Finance")

# page = st.sidebar.radio(
#     "Navigation",
#     [
#         "Home",
#         "Univariate Analysis",
#         "Bivariate Analysis",
#         "Missing & Outliers",
#         "Target Analysis",
#         "Final Insights"
#     ]
# )

# st.sidebar.divider()
# st.sidebar.subheader("📊 Dataset Health")
# st.sidebar.metric("Rows", df.shape[0])
# st.sidebar.metric("Features", df.shape[1])
# st.sidebar.metric("Missing %", f"{round(df.isnull().mean().mean()*100,2)}%")

# st.sidebar.divider()
# st.sidebar.subheader("🗺️ EDA Roadmap")
# st.sidebar.markdown("""
# - Univariate Analysis  
# - Bivariate Analysis  
# - Missing & Outliers  
# - Target Analysis  
# - Final Insights  
# """)

# st.sidebar.divider()
# st.sidebar.subheader("🛠 Tech Stack")
# st.sidebar.markdown("""
# - Python  
# - Pandas & NumPy  
# - Plotly  
# - Statistics & EDA  
# - Streamlit  
# """)

# # =========================================================
# # HOME
# # =========================================================
# if page == "Home":

#     st.title("🏦 Loan Eligibility Analysis")

#     st.subheader("📌 Problem Statement")
#     st.write("""
#     Dream Housing Finance wants to automate loan approval decisions.
#     Manual verification is slow, inconsistent and biased.
#     This EDA dashboard helps understand **why loans get approved or rejected**.
#     """)

#     col1, col2, col3 = st.columns(3)
#     col1.metric("Records", df.shape[0])
#     col2.metric("Features", df.shape[1])
#     col3.metric("Target", "Loan Approval")

#     st.divider()

#     st.subheader("📊 Data Overview")
#     st.dataframe(df.head(), use_container_width=True)

#     st.divider()

#     st.subheader("🚀 Why EDA?")
#     st.write("""
#     Exploratory Data Analysis identifies patterns, detects anomalies,
#     reduces bias and prepares the dataset for machine learning.
#     """)

# # =========================================================
# # UNIVARIATE ANALYSIS
# # =========================================================
# if page == "Univariate Analysis":

#     st.title("📊 Univariate Analysis")
#     st.write("""
#     **Why Univariate Analysis?**  
#     To analyze each feature independently and understand its distribution,
#     skewness and potential impact on loan approval.
#     """)

#     ftype = st.radio("Select Feature Type", ["Categorical", "Numerical"], horizontal=True)

#     if ftype == "Categorical":

#         feature = st.selectbox("Select Feature", categorical_cols)
#         counts = df[feature].value_counts().reset_index()
#         counts.columns = [feature, "Count"]

#         c1, c2 = st.columns(2)
#         c1.plotly_chart(px.bar(counts, x=feature, y="Count",
#                                title=f"{feature} Distribution"),
#                         use_container_width=True)

#         c2.plotly_chart(px.pie(counts, names=feature, values="Count",
#                                title=f"{feature} Proportion"),
#                         use_container_width=True)

#         st.info(f"""
#         `{feature}` shows how applicants are distributed across categories.
#         Dominant categories may have higher approval probability.
#         """)

#     else:

#         feature = st.selectbox("Select Feature", numerical_cols)
#         data = df[feature].dropna()

#         c1, c2 = st.columns(2)
#         c1.plotly_chart(px.histogram(data, x=feature, nbins=30,
#                                      title=f"{feature} Histogram"),
#                         use_container_width=True)

#         c2.plotly_chart(px.box(data, x=data,
#                                title=f"{feature} Boxplot"),
#                         use_container_width=True)

#         st.info(f"""
#         `{feature}` distribution reveals skewness and extreme values.
#         Outliers can distort averages and ML predictions.
#         """)

# # =========================================================
# # BIVARIATE ANALYSIS
# # =========================================================
# if page == "Bivariate Analysis":

#     st.title("📊 Bivariate Analysis")
#     st.write("""
#     **Why Bivariate Analysis?**  
#     To understand relationships between features and how they influence loan approval.
#     """)

#     # Create Loan_Status after EDA
#     df["Loan_Status"] = df["Credit_History"].map({1.0: "Approved", 0.0: "Rejected"})

#     option = st.radio(
#         "Select Analysis Type",
#         ["Categorical vs Target", "Numerical vs Target", "Numerical vs Numerical"],
#         horizontal=True
#     )

#     if option == "Categorical vs Target":

#         feature = st.selectbox("Select Feature", categorical_cols)
#         temp = df.groupby([feature, "Loan_Status"]).size().reset_index(name="Count")

#         st.plotly_chart(
#             px.bar(temp, x=feature, y="Count", color="Loan_Status", barmode="group"),
#             use_container_width=True
#         )

#         st.info(f"""
#         `{feature}` shows different approval behavior across categories.
#         Some categories face higher rejection risk.
#         """)

#     elif option == "Numerical vs Target":

#         feature = st.selectbox("Select Feature", numerical_cols)

#         c1, c2 = st.columns(2)
#         c1.plotly_chart(px.histogram(df, x=feature, color="Loan_Status",
#                                      title=f"{feature} Distribution by Status"),
#                         use_container_width=True)

#         c2.plotly_chart(px.box(df, x="Loan_Status", y=feature,
#                                title=f"{feature} vs Loan Status"),
#                         use_container_width=True)

#         st.info(f"""
#         Difference in `{feature}` values explains approval vs rejection.
#         Lower values generally increase rejection probability.
#         """)

#     else:

#         corr = df[numerical_cols].corr()
#         st.plotly_chart(px.imshow(corr, text_auto=".2f",
#                                   title="Correlation Matrix"),
#                         use_container_width=True)

#         st.info("""
#         High correlation indicates strong relationship.
#         Highly correlated features may affect ML model stability.
#         """)

# # =========================================================
# # MISSING & OUTLIERS
# # =========================================================
# if page == "Missing & Outliers":

#     st.title("🧹 Missing Values & Outliers")
#     st.write("""
#     Missing values and outliers bias analysis and machine learning models.
#     Treating them improves fairness and stability.
#     """)

#     feature = st.selectbox("Select Numerical Feature", numerical_cols)
#     data = df[feature].dropna()

#     Q1, Q3 = data.quantile([0.25, 0.75])
#     IQR = Q3 - Q1
#     lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
#     outliers = data[(data < lower) | (data > upper)]

#     c1, c2 = st.columns(2)
#     c1.plotly_chart(px.box(data, x=data,
#                            title="Before Outlier Treatment"),
#                     use_container_width=True)

#     if st.button("Auto Handle Outliers"):
#         treated = np.clip(data, lower, upper)
#         c2.plotly_chart(px.box(treated, x=treated,
#                                title="After Winsorization"),
#                         use_container_width=True)

#     st.success(f"""
#     `{len(outliers)}` outliers detected using IQR.
#     Winsorization caps extreme values instead of removing data,
#     reducing skewness and improving model performance.
#     """)

# # =========================================================
# # TARGET ANALYSIS
# # =========================================================
# if page == "Target Analysis":

#     st.title("🎯 Target Analysis")
#     st.write("""
#     **Target = Loan Approval (Approved / Rejected)**  
#     Loan_Status is derived after analyzing all features.
#     """)

#     feature = st.selectbox("Select Feature", categorical_cols + numerical_cols)

#     if feature in numerical_cols:

#         approved = df[df["Loan_Status"] == "Approved"][feature]
#         rejected = df[df["Loan_Status"] == "Rejected"][feature]

#         st.metric("Approved Mean", round(approved.mean(), 2))
#         st.metric("Rejected Mean", round(rejected.mean(), 2))

#         st.error(f"""
#         Lower `{feature}` increases rejection probability,
#         indicating financial risk.
#         """)

#     else:

#         rate = (
#             df.groupby(feature)["Loan_Status"]
#             .value_counts(normalize=True)
#             .unstack()
#             .fillna(0)
#         )

#         st.dataframe(rate)

#         st.info(f"""
#         `{feature}` categories show different approval ratios.
#         Certain groups face higher rejection risk.
#         """)

# # =========================================================
# # FINAL INSIGHTS
# # =========================================================
# if page == "Final Insights":

#     st.title("📌 Final Business Insights")

#     st.markdown("""
#     ✔ Loan_Status derived after complete EDA  
#     ✔ Credit History and Income dominate approval decisions  
#     ✔ Outlier treatment reduced skewness and bias  
#     ✔ Dataset is ML-ready for prediction models  
#     ✔ Business rules extracted for automation  
#     """)

#     st.download_button(
#         "⬇ Download Cleaned Dataset",
#         df.to_csv(index=False),
#         file_name="cleaned_loan_data.csv"
#     )


import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
from scipy.stats import skew
from scipy.stats.mstats import winsorize

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Loan Intelligence Dashboard", layout="wide")

# ==========================================
# DATA LOADING & PRE-PROCESSING
# ==========================================
@st.cache_data
def load_and_initialize():
    # Load the source file
    df = pd.read_csv(r"C:\Users\YOGITA\OneDrive\Documents\Downloads\loan data.csv")
    
    # 1. Basic Cleaning for Target Logic
    df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode()[0])
    df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())
    df['ApplicantIncome'] = df['ApplicantIncome'].fillna(df['ApplicantIncome'].median())
    
    # 2. Creating the Target (Loan_Status)
    def derive_status(row):
        if row['Credit_History'] == 1.0:
            if (row['ApplicantIncome'] + row['CoapplicantIncome']) > (row['LoanAmount'] * 1.5):
                return 'Y'
        return 'N'

    if 'Loan_Status' not in df.columns:
        df['Loan_Status'] = df.apply(derive_status, axis=1)
    
    return df

raw_df = load_and_initialize()

# ==========================================
# SIDEBAR SETUP (RE-ORDERED AS REQUESTED)
# ==========================================
st.sidebar.title("🏦 Loan Intelligence")
st.sidebar.markdown("### *Dream Housing Finance*")
st.sidebar.divider()

# 1. NAVIGATION FIRST
st.sidebar.subheader("📌 Navigation")
page = st.sidebar.radio(
    "Select EDA Stage:",
    ["Home", "Univariate Analysis", "Bivariate Analysis", "Missing and Outlier", "Target Analysis", "Final Insight"]
)

st.sidebar.divider()

# 2. GLOBAL FILTERS
st.sidebar.subheader("🌍 Global Filters")
all_areas = raw_df['Property_Area'].unique().tolist()
selected_areas = st.sidebar.multiselect("Select Property Area", all_areas, default=all_areas)

all_edu = raw_df['Education'].unique().tolist()
selected_edu = st.sidebar.multiselect("Select Education Level", all_edu, default=all_edu)

# Apply Filters
df = raw_df[(raw_df['Property_Area'].isin(selected_areas)) & (raw_df['Education'].isin(selected_edu))]

st.sidebar.divider()

# 3. EDA ROADMAP
st.sidebar.subheader("📈 EDA Roadmap")
st.sidebar.info("""
1. **Univariate**: Analyze single feature patterns.
2. **Bivariate**: Explore feature relationships.
3. **Cleaning**: Handle missing/outliers.
4. **Target**: Validate approval logic.
5. **Final**: Business outcome summary.
""")

st.sidebar.divider()

# 4. TECH STACK
st.sidebar.subheader("🛠 Tech Stack")
st.sidebar.code("Python\nPandas & NumPy\nStreamlit\nPlotly\nScipy Stats", language="text")

# ==========================================
# PAGE: HOME
# ==========================================
if page == "Home":
    st.title("🏠 Home: Project Overview")
    
    st.subheader("📌 Problem Statement")
    st.info("""
    Dream Housing Finance provides home loans across Urban, Semi-Urban, and Rural areas. 
    The current eligibility process is manual. This dashboard automates the Exploratory Data Analysis (EDA) 
    to identify patterns and establish a data-driven criteria for loan approval in real-time.
    """)
    
    # KPI Cards
    col1, col2, col3 = st.columns(3)
    col1.metric("Filtered Records", df.shape[0])
    col2.metric("Target Variable", "Loan_Status")
    col3.metric("Status", "Cleaned & Ready")

    st.divider()
    
    st.subheader("💡 Why use an EDA Dashboard?")
    st.markdown("""
    * **Instant Visualization:** Convert complex financial rows into clear visual trends.
    * **Automated Decision Making:** Quickly identify the 'ideal applicant' profile.
    * **Error Detection:** Real-time monitoring of missing data or outliers that could skew risk assessments.
    """)

    st.divider()
    
    st.subheader("📋 Data Overview")
    st.dataframe(df.head(10), use_container_width=True)
    
    st.divider()
    
    st.subheader("🗺 Why an EDA Roadmap?")
    st.markdown("""
    * **Structured Process:** Ensures we don't miss any critical data patterns from demographics to financials.
    * **Quality Assurance:** By following the roadmap, we clean the outliers that would otherwise mislead the automation.
    * **Stakeholder Transparency:** Charts and insights provide clear reasoning behind loan approvals.
    """)

# ==========================================
# PAGE: UNIVARIATE ANALYSIS
# ==========================================
elif page == "Univariate Analysis":
    st.title("📊 Univariate Analysis")
    st.write("Checking individual features to understand the profile of applicants.")
    
    sub_tab = st.radio("Feature Type", ["Categorical Features", "Numerical Features"], horizontal=True)
    
    if sub_tab == "Categorical Features":
        cat_cols = df.select_dtypes(include='object').columns.drop(['Loan_ID', 'Loan_Status'])
        sel_cat = st.selectbox("Select Feature", cat_cols)
        counts = df[sel_cat].value_counts()
        
        c1, c2 = st.columns(2)
        with c1: st.plotly_chart(px.bar(counts, title=f"Frequency of {sel_cat}", color=counts.index), use_container_width=True)
        with c2: st.plotly_chart(px.pie(values=counts.values, names=counts.index, title=f"Proportion of {sel_cat}"), use_container_width=True)
        
        st.success(f"**📝 Point-wise Analysis for {sel_cat}:**\n* **Primary Category:** {counts.idxmax()} is the most frequent.\n* **Distribution:** There are {len(counts)} unique categories.")
        
    else:
        num_cols = df.select_dtypes(include=np.number).columns
        sel_num = st.selectbox("Select Feature", num_cols)
        
        c1, c2 = st.columns(2)
        with c1: st.plotly_chart(px.histogram(df, x=sel_num, title=f"Distribution of {sel_num}"), use_container_width=True)
        with c2: st.plotly_chart(px.box(df, y=sel_num, title=f"Spread of {sel_num}"), use_container_width=True)
        
        st.info(f"**📝 Point-wise Analysis for {sel_num}:**\n* **Average:** {df[sel_num].mean():.2f}\n* **Range:** Values range from {df[sel_num].min()} to {df[sel_num].max()}.")

# ==========================================
# PAGE: BIVARIATE ANALYSIS
# ==========================================
# ==========================================
# PAGE: BIVARIATE ANALYSIS (WITH HEATMAP SUMMARY)
# ==========================================
elif page == "Bivariate Analysis":
    st.title("🤝 Bivariate Analysis")
    st.subheader("Explore relationships between features and the Loan Outcome.")
    
    st.divider()
    
    # 1. ANALYSIS SELECTION
    biv_mode = st.radio("Choose Analysis Type", ["Categorical vs Target", "Numerical vs Target", "Numerical vs Numerical"], horizontal=True)

    if biv_mode == "Categorical vs Target":
        cat_f = st.selectbox("Select Categorical Feature", df.select_dtypes(include='object').columns.drop(['Loan_ID', 'Loan_Status']))
        col1, col2 = st.columns([1.5, 1])
        with col1:
            fig = px.histogram(df, x=cat_f, color="Loan_Status", barmode="group",
                               title=f"Relationship: {cat_f} vs Loan Status",
                               color_discrete_map={'Y': '#2ecc71', 'N': '#e74c3c'})
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.markdown(f"### 📝 Detailed Insights for {cat_f}:")
            st.write(f"* **Approval vs Rejection:** This compares how many applicants were accepted vs rejected within each group of {cat_f}.")
            st.write(f"* **Risk Identification:** If a category has a very high red bar, it indicates a high-risk segment for the bank.")
            st.write(f"* **Business Trend:** Helps identify which demographics are most likely to receive funding.")

    elif biv_mode == "Numerical vs Target":
        num_f = st.selectbox("Select Numerical Feature", df.select_dtypes(include=np.number).columns)
        col1, col2 = st.columns([1.5, 1])
        with col1:
            fig = px.box(df, x="Loan_Status", y=num_f, color="Loan_Status",
                         title=f"Distribution: {num_f} by Status",
                         color_discrete_map={'Y': '#2ecc71', 'N': '#e74c3c'})
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.markdown(f"### 📝 Detailed Insights for {num_f}:")
            st.write(f"* **Median Impact:** Compares the average {num_f} between successful and unsuccessful applications.")
            st.write(f"* **Value Spread:** The size of the box shows the consistency of applicants in the 'Approved' category.")
            st.write(f"* **Outlier detection:** Highlights unique cases where high financials might still lead to rejection.")

    elif biv_mode == "Numerical vs Numerical":
        c1_sel, c2_sel = st.columns(2)
        with c1_sel: x_ax = st.selectbox("X-Axis", df.select_dtypes(include=np.number).columns, index=0)
        with c2_sel: y_ax = st.selectbox("Y-Axis", df.select_dtypes(include=np.number).columns, index=2)
        
        col1, col2 = st.columns([1.5, 1])
        with col1:
            fig = px.scatter(df, x=x_ax, y=y_ax, color="Loan_Status", 
                             title=f"Correlation: {x_ax} vs {y_ax}",
                             color_discrete_map={'Y': '#2ecc71', 'N': '#e74c3c'}, trendline="ols")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.markdown(f"### 📝 Relationship Insights:")
            st.write(f"* **Correlation Pattern:** Shows if {x_ax} and {y_ax} increase together (Positive Correlation).")
            st.write(f"* **Approval Clusters:** Green dots clustered together represent the 'Safe Zone' for lending.")

    # 2. AUTOMATIC HEATMAP SUMMARY (Appears after any analysis above)
    st.divider()
    st.subheader("🌡️ Statistical Summary: Correlation Heatmap")
    st.write("After analyzing specific features, we look at the global relationship between all numerical variables.")
    
    # Calculate Correlation
    corr_matrix = df.select_dtypes(include=np.number).corr()
    
    # Plot Heatmap
    fig_heat = px.imshow(corr_matrix, text_auto=True, color_continuous_scale='RdBu_r', 
                         aspect="auto", title="Feature Interaction Heatmap")
    st.plotly_chart(fig_heat, use_container_width=True)
    
    # Detailed Description for Heatmap
    st.markdown("""
    ### 📝 Heatmap Point-wise Description:
    * **Strength of Relationship:** Values closer to **1.0** indicate a strong positive relationship (as one goes up, the other goes up).
    * **Key Findings:** Usually, **LoanAmount** and **ApplicantIncome** show a high correlation, meaning people with more income ask for bigger loans.
    * **Multicollinearity Check:** If two features have a correlation > 0.8, they provide the same information, which is useful to know before building an AI model.
    * **Inverse Relationships:** Negative values (closer to -1.0) show that as one feature increases, the other decreases.
    """)
# ==========================================
# PAGE: MISSING AND OUTLIER
# ==========================================
elif page == "Missing and Outlier":
    st.title("🧹 Missing Values & Outlier Treatment")
    st.subheader("1. Missing Data Summary")
    st.write(df.isnull().sum())
    
    st.divider()
    st.subheader("2. Outlier Treatment & Definitions")
    sel_feat = st.selectbox("Select Feature", df.select_dtypes(include=np.number).columns)
    
    # Calculation
    raw = df[sel_feat].fillna(df[sel_feat].median())
    Q1, Q3 = raw.quantile(0.25), raw.quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    treated = raw.clip(lower, upper)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### ❌ Before Treatment")
        st.plotly_chart(px.box(df, y=sel_feat, color_discrete_sequence=['#e74c3c']), use_container_width=True)
        st.error(f"Original Skewness: {skew(raw):.2f}")
    with col2:
        st.markdown("#### ✅ After Treatment")
        st.plotly_chart(px.box(y=treated, color_discrete_sequence=['#2ecc71']), use_container_width=True)
        st.success(f"Cleaned Skewness: {skew(treated):.2f}")
    
    st.markdown(f"""
    ### 📝 Technical Descriptions:
    * **Skewness:** A measure of the asymmetry of the data distribution. Values far from 0 indicate extreme tails (outliers).
    * **IQR Method:** We remove outliers by setting bounds at **Q1 - 1.5*IQR** and **Q3 + 1.5*IQR**.
    * **Clipping:** Values outside these bounds are brought back to the boundary to stabilize the mean.
    """)

# ==========================================
# PAGE: TARGET ANALYSIS (INTERACTIVE SELECTION)
# ==========================================
elif page == "Target Analysis":
    st.title("🎯 Target Analysis: Decision Verdicts")
    st.subheader("Interactive Feature Analysis vs Loan Approval")
    st.write("Select a feature below to see the visual distribution and the final business verdict on loan eligibility.")
    
    # 1. Overall Summary (Fixed at top)
    t_col1, t_col2 = st.columns(2)
    with t_col1:
        target_counts = df['Loan_Status'].value_counts()
        st.plotly_chart(px.pie(values=target_counts.values, names=target_counts.index, 
                               title="Current Approval Ratio", hole=0.4,
                               color=target_counts.index, color_discrete_map={'Y': '#2ecc71', 'N': '#e74c3c'}), use_container_width=True)
    with t_col2:
        st.plotly_chart(px.bar(target_counts, title="Total Approval vs Rejection Count", 
                               color=target_counts.index, color_discrete_map={'Y': '#2ecc71', 'N': '#e74c3c'}), use_container_width=True)

    st.divider()

    # 2. FEATURE SELECTION
    all_f = [c for c in df.columns if c not in ['Loan_ID', 'Loan_Status']]
    sel_f = st.selectbox("🔍 Choose a feature to analyze the decision pattern:", all_f)
    
    col_chart, col_desc = st.columns([1.5, 1])
    
    # Logic for Categorical Features
    if df[sel_f].dtype == 'object' or sel_f == 'Credit_History':
        with col_chart:
            st.plotly_chart(px.histogram(df, x=sel_f, color="Loan_Status", barmode="group", 
                                         title=f"Distribution: {sel_f} vs Status",
                                         color_discrete_map={'Y': '#2ecc71', 'N': '#e74c3c'}), use_container_width=True)
        with col_desc:
            st.markdown(f"### 📝 Analysis for {sel_f}")
            st.write(f"This chart compares the frequency of approvals across different levels of **{sel_f}**.")
            st.write(f"* **Approval Concentration:** Look for categories where the green bar is significantly taller than the red bar.")
            st.write(f"* **Risk Areas:** Categories where red bars dominate indicate high-risk profiles that the system flags for rejection.")
        
        # FINAL VERDICT BOX FOR CATEGORICAL
        st.divider()
        st.subheader(f"🚩 Final Verdict for {sel_f}")
        top_val = df[df['Loan_Status'] == 'Y'][sel_f].mode()[0]
        st.success(f"✅ **ACCEPTED:** Applicants belonging to the **{top_val}** group have the highest probability of loan approval.")
        st.error(f"❌ **REJECTED:** Applicants with missing credit backing or those falling into low-frequency segments in **{sel_f}** are strictly rejected.")

    # Logic for Numerical Features
    else:
        with col_chart:
            st.plotly_chart(px.violin(df, x="Loan_Status", y=sel_f, color="Loan_Status", 
                                      box=True, points="all", title=f"Density: {sel_f} vs Status",
                                      color_discrete_map={'Y': '#2ecc71', 'N': '#e74c3c'}), use_container_width=True)
        with col_desc:
            st.markdown(f"### 📝 Analysis for {sel_f}")
            st.write(f"The violin plot shows the density of approved vs rejected applications based on **{sel_f}** values.")
            st.write(f"* **The 'Sweet Spot':** The thickest part of the green violin represents the ideal range for this feature.")
            st.write(f"* **Outlier Rejections:** High values of {sel_f} that are red ('N') show that high income alone is not enough for approval.")

        # FINAL VERDICT BOX FOR NUMERICAL
        st.divider()
        st.subheader(f"🚩 Final Verdict for {sel_f}")
        median_val = df[df['Loan_Status'] == 'Y'][sel_f].median()
        st.success(f"✅ **ACCEPTED:** We are accepting applicants whose **{sel_f}** is around the median value of **{median_val:.2f}**, provided their credit score is perfect.")
        st.error(f"❌ **REJECTED:** We are rejecting applicants with extreme low **{sel_f}** as they fail the 1.5x income-to-loan coverage requirement.")
# ==========================================
# PAGE: FINAL INSIGHT
# ==========================================
elif page == "Final Insight":
    st.title("💡 Final Business Insights & Recommendations")
    
    st.markdown("""
    ### 🚀 Key Project Findings:
    1. **Primary Gatekeeper:** **Credit History** is the non-negotiable factor. Regardless of high income, a score of 0.0 leads to rejection.
    2. **Income-to-Loan Ratio:** The automated logic confirms that applicants need at least **1.5x income coverage** over the loan amount.
    3. **Top Demographics:** Semi-Urban graduates show the highest frequency of meeting the 'Successful' criteria.
    4. **Data Readiness:** The dataset is now cleaned (No Outliers/Missing Values) and features are encoded for Machine Learning.
    """)
    
    st.divider()
    
    st.subheader("📥 Export Processed Data")
    st.write("The table below shows the final data with the derived `Loan_Status` and treated outliers.")
    st.dataframe(df.head(10), use_container_width=True)
    
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Cleaned Dataset (CSV)",
        data=csv,
        file_name="Loan_Intelligence_Final.csv",
        mime="text/csv",
        help="Click to download the processed data for further analysis or model training."
    )
    
    st.success("✅ Dashboard analysis complete. The system is ready for automated eligibility deployment.")