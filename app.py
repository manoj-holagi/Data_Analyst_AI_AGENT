import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from openai import OpenAI
import os

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    layout="wide",
    page_title="DataSense AI · Analytics Dashboard",
    page_icon="📊"
)

st.title("🧠 DataSense AI — Intelligent Analytics Dashboard")

sns.set_style("whitegrid")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# =====================================================
# SESSION MEMORY
# =====================================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# =====================================================
# DATASET CONTEXT BUILDER
# =====================================================
def dataset_context(df):
    return f"""
Dataset Shape: {df.shape}

Columns:
{list(df.columns)}

Sample Data:
{df.head(5).to_string()}

Statistics:
{df.describe().to_string()}
"""

# =====================================================
# CHAT WITH DATA AI
# =====================================================
def ask_ai_about_data(question, df):

    context = dataset_context(df)

    prompt = f"""
You are an expert AI Data Analyst.

Answer the user's question strictly using dataset information.

Dataset Context:
{context}

User Question:
{question}

Rules:
- No Python code
- Business explanation only
- Clear and concise answer
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content


# =====================================================
# COLUMN CLASSIFIER
# =====================================================
def classify_columns(df):

    id_cols, num_cols, cat_cols = [], [], []

    for col in df.columns:
        unique_ratio = df[col].nunique()/len(df)

        if unique_ratio > 0.9:
            id_cols.append(col)

        elif pd.api.types.is_numeric_dtype(df[col]):
            num_cols.append(col)

        else:
            cat_cols.append(col)

    return id_cols, num_cols, cat_cols


# =====================================================
# DATA CLEANING
# =====================================================
def clean_data(df):

    log = []

    dup = df.duplicated().sum()
    df = df.drop_duplicates()
    log.append(f"Removed {dup} duplicate rows")

    df.columns = df.columns.str.strip().str.replace(" ","_")

    for col in df.columns:

        if "date" in col.lower():
            df[col] = pd.to_datetime(df[col], errors="coerce")

        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            if not df[col].mode().empty:
                df[col] = df[col].fillna(df[col].mode()[0])

    return df, log


# =====================================================
# DATA QUALITY
# =====================================================
def data_quality(df):

    return pd.DataFrame({
        "Metric":["Rows","Columns","Missing Values","Duplicates"],
        "Value":[
            df.shape[0],
            df.shape[1],
            df.isnull().sum().sum(),
            df.duplicated().sum()
        ]
    })


# =====================================================
# SMART EDA
# =====================================================
def smart_eda(df):

    id_cols, num_cols, cat_cols = classify_columns(df)

    st.header("📊 Guided Exploratory Data Analysis")

    if id_cols:
        st.warning(f"Ignored Identifier Columns: {', '.join(id_cols)}")

    feature = st.selectbox(
        "Select Feature for Analysis",
        num_cols + cat_cols
    )

    st.divider()

    # ---------------- NUMERIC ----------------
    if feature in num_cols:

        tabA, tabB, tabC = st.tabs([
            "Distribution",
            "Outliers",
            "Statistics"
        ])

        with tabA:
            fig, ax = plt.subplots(figsize=(10,5))
            sns.histplot(df[feature], kde=True, ax=ax)
            ax.set_title(f"{feature} Distribution")
            st.pyplot(fig)
            plt.close()

            st.success(
                f"Mean: {df[feature].mean():.2f} | Median: {df[feature].median():.2f}"
            )

        with tabB:
            fig, ax = plt.subplots(figsize=(10,3))
            sns.boxplot(x=df[feature], ax=ax)
            st.pyplot(fig)
            plt.close()

            q1,q3=df[feature].quantile([0.25,0.75])
            iqr=q3-q1
            outliers=((df[feature]<q1-1.5*iqr)|
                      (df[feature]>q3+1.5*iqr)).sum()

            st.warning(f"Potential Outliers: {outliers}")

        with tabC:
            st.dataframe(df[feature].describe())

    # ---------------- CATEGORICAL ----------------
    else:

        if df[feature].nunique()>20:
            st.info("Too many categories to visualize")
            return

        tabA,tabB=st.tabs([
            "Category Distribution",
            "Composition"
        ])

        top=df[feature].value_counts().head(10)

        with tabA:
            fig,ax=plt.subplots(figsize=(10,5))
            sns.barplot(x=top.values,y=top.index,ax=ax)
            st.pyplot(fig)
            plt.close()

            st.success(f"Dominant Category: {top.index[0]}")

        with tabB:
            fig,ax=plt.subplots(figsize=(6,6))
            ax.pie(top.values,labels=top.index,autopct="%1.1f%%")
            st.pyplot(fig)
            plt.close()


# =====================================================
# AI SUMMARY
# =====================================================
def dataset_summary(df):

    return f"""
Dataset Shape: {df.shape}
Columns: {list(df.columns)}
Missing Values: {df.isnull().sum().to_dict()}
Statistics: {df.describe().to_string()}
"""


def ai_insights(summary):

    prompt=f"""
Act as Senior Business Analyst.

Provide:
• Executive Summary
• Key Patterns
• Risks
• Opportunities
• Recommendations

No code.
Business language only.

Dataset:
{summary}
"""

    res=client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":prompt}],
        temperature=0.3
    )

    return res.choices[0].message.content


# =====================================================
# FILE UPLOAD
# =====================================================
file=st.sidebar.file_uploader(
"Upload CSV / Excel",
type=["csv","xlsx"]
)

if not file:
    st.info("Upload dataset from sidebar to begin analysis.")
    st.stop()

df=pd.read_csv(file) if file.name.endswith("csv") else pd.read_excel(file)

cleaned,log=clean_data(df)

# =====================================================
# KPI ROW
# =====================================================
dq=data_quality(cleaned)

c1,c2,c3,c4=st.columns(4)
c1.metric("Rows",dq.iloc[0,1])
c2.metric("Columns",dq.iloc[1,1])
c3.metric("Missing",dq.iloc[2,1])
c4.metric("Duplicates",dq.iloc[3,1])

# =====================================================
# MAIN TABS
# =====================================================
tab1,tab2,tab3,tab4=st.tabs([
"Data Overview",
"Smart EDA",
"AI Business Insights",
"Chat With Data 🤖"
])

# ---------- OVERVIEW ----------
with tab1:
    st.subheader("Raw Data")
    st.dataframe(df.head(100),use_container_width=True)

    st.subheader("Cleaning Actions")
    for i in log:
        st.write("✅",i)

# ---------- EDA ----------
with tab2:
    smart_eda(cleaned)

# ---------- AI INSIGHTS ----------
with tab3:
    if st.button("Generate Business Insights"):
        with st.spinner("Analyzing with AI..."):
            summary=dataset_summary(cleaned)
            insight=ai_insights(summary)
        st.markdown(insight)

# ---------- CHAT ----------
with tab4:

    st.subheader("🤖 Ask Questions About Your Dataset")

    user_question = st.text_input("Ask anything about your data")

    if st.button("Ask AI") and user_question:
        with st.spinner("AI analysing dataset..."):
            answer = ask_ai_about_data(user_question, cleaned)

        st.session_state.chat_history.append(("You", user_question))
        st.session_state.chat_history.append(("AI", answer))

    st.divider()

    for role, message in st.session_state.chat_history:
        if role == "You":
            st.markdown(f"**🧑 You:** {message}")
        else:
            st.markdown(f"🤖 **AI Analyst:** {message}")