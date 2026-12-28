import streamlit as st  # pyright: ignore[reportMissingImports]
import pandas as pd
import plotly.express as px
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_retail_data.csv"
PREDICTION_PATH = BASE_DIR / "data" / "processed" / "prediction_results.csv"

# Page configuration
st.set_page_config(
    page_title="ShopCast AI",
    page_icon="📊",
    layout="wide"
)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df

df = load_data()

st.title("🛒 ShopCast AI")
st.subheader("E-Commerce Sales Analytics & Demand Forecasting")

# Sidebar
st.sidebar.title("Dashboard Filters")

countries = sorted(df["Country"].dropna().unique())

selected_country = st.sidebar.selectbox(
    "Select Country",
    ["All"] + countries
)

if selected_country != "All":
    df = df[df["Country"] == selected_country]

# KPI metrics
total_revenue = df["Revenue"].sum()
total_orders = df["InvoiceNo"].nunique()
total_products = df["StockCode"].nunique()
total_customers = df["CustomerID"].nunique()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Revenue", f"£{total_revenue:,.2f}")
col2.metric("Total Orders", f"{total_orders:,}")
col3.metric("Products", f"{total_products:,}")
col4.metric("Customers", f"{total_customers:,}")

st.divider()

# Monthly Sales
st.subheader("📈 Monthly Revenue Trend")

df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

monthly_sales = (
    df.groupby("Month")["Revenue"]
    .sum()
    .reset_index()
)

fig = px.line(
    monthly_sales,
    x="Month",
    y="Revenue",
    markers=True,
    title="Monthly Revenue"
)

st.plotly_chart(fig, use_container_width=True)

# Top products
st.subheader("🏆 Top 10 Best-Selling Products")

top_products = (
    df.groupby("StockCode")["Quantity"]
    .sum()
    .nlargest(10)
    .reset_index()
)

fig2 = px.bar(
    top_products,
    x="StockCode",
    y="Quantity",
    title="Top Products by Quantity"
)

st.plotly_chart(fig2, use_container_width=True)

# Country analysis
st.subheader("🌍 Country-wise Revenue")

country_sales = (
    df.groupby("Country")["Revenue"]
    .sum()
    .nlargest(10)
    .reset_index()
)

fig3 = px.bar(
    country_sales,
    x="Country",
    y="Revenue",
    title="Top 10 Countries by Revenue"
)

st.plotly_chart(fig3, use_container_width=True)

# Raw data
with st.expander("View Dataset"):
    st.dataframe(df.head(100))

st.success("ShopCast AI Dashboard Loaded Successfully!")


import joblib  # pyright: ignore[reportMissingImports]


# ==================================
# AI DEMAND FORECASTING
# ==================================

st.divider()

st.header("🤖 AI Demand Forecasting")

st.write(
    "Predict next week's product demand using Machine Learning."
)

# Load trained models
models_path = BASE_DIR / "models"

model_files = {
    "Linear Regression": models_path / "linear_regression.pkl",
    "Random Forest": models_path / "random_forest.pkl",
    "XGBoost": models_path / "xgboost_model.pkl"
}

# Select model
selected_model = st.selectbox(
    "Select Machine Learning Model",
    list(model_files.keys())
)

# Select product
product_list = sorted(df["StockCode"].astype(str).unique())

selected_product = st.selectbox(
    "Select Product ID",
    product_list
)

if st.button("Predict Next Week Demand"):

    try:
        # Load selected model
        model = joblib.load(model_files[selected_model])

        # Find product's weekly sales
        temp = df.copy()

        temp["WeekStart"] = (
            temp["InvoiceDate"]
            .dt.to_period("W")
            .apply(lambda x: x.start_time)
        )

        weekly_sales = (
            temp.groupby(["StockCode", "WeekStart"])["Quantity"]
            .sum()
            .reset_index()
        )

        # Get selected product history
        product_data = weekly_sales[
            weekly_sales["StockCode"].astype(str) == selected_product
        ].sort_values("WeekStart")

        if len(product_data) < 5:
            st.warning("Not enough historical data for this product.")
        else:
            # Fill missing weeks with zero sales
            product_data = product_data.set_index("WeekStart")

            all_weeks = pd.date_range(
                start=product_data.index.min(),
                end=product_data.index.max(),
                freq="7D"
            )

            product_data = product_data.reindex(
                all_weeks,
                fill_value=0
            )

            product_data.index.name = "WeekStart"

            sales = product_data["Quantity"]

            # Create prediction features
            latest_week = sales.index[-1]
            next_week = latest_week + pd.Timedelta(days=7)

            input_data = pd.DataFrame([{
                "StockCode": selected_product,
                "Lag_1": sales.iloc[-1],
                "Lag_2": sales.iloc[-2],
                "Lag_4": sales.iloc[-4],
                "Rolling_Mean_4": sales.iloc[-4:].mean(),
                "Month": next_week.month,
                "Year": next_week.year,
                "Week_Number": next_week.isocalendar().week
            }])

            # Predict
            prediction = model.predict(input_data)[0]

            prediction = max(0, prediction)

            # Display result
            st.success("Prediction generated successfully!")

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Next Week Demand",
                f"{prediction:.0f} units"
            )

            col2.metric(
                "Last Week Actual Demand",
                f"{sales.iloc[-1]:.0f} units"
            )

            st.info(
                f"Forecast Week: {next_week.strftime('%d %B %Y')}"
            )

            # Historical sales chart
            chart_data = sales.tail(12).reset_index()
            chart_data.columns = ["Week", "Sales"]

            fig = px.line(
                chart_data,
                x="Week",
                y="Sales",
                markers=True,
                title="Last 12 Weeks Product Sales"
            )

            st.plotly_chart(fig, use_container_width=True)

    except FileNotFoundError:
        st.error("Model file not found. Check your models folder.")

    except Exception as e:
        st.error(f"Prediction Error: {e}")


# ==================================
# BUSINESS INTELLIGENCE
# ==================================

st.divider()

st.header("💡 Smart Business Recommendations")

# Prepare weekly product sales
business_data = df.copy()

business_data["WeekStart"] = (
    business_data["InvoiceDate"]
    .dt.to_period("W")
    .apply(lambda x: x.start_time)
)

weekly_sales = (
    business_data.groupby(["StockCode", "WeekStart"])["Quantity"]
    .sum()
    .reset_index()
)

# Latest available week
latest_week = weekly_sales["WeekStart"].max()

# Last 4 weeks and previous 4 weeks
recent_start = latest_week - pd.Timedelta(weeks=3)
previous_start = latest_week - pd.Timedelta(weeks=7)

recent_sales = weekly_sales[
    weekly_sales["WeekStart"] >= recent_start
].groupby("StockCode")["Quantity"].sum()

previous_sales = weekly_sales[
    (weekly_sales["WeekStart"] >= previous_start) &
    (weekly_sales["WeekStart"] < recent_start)
].groupby("StockCode")["Quantity"].sum()

comparison = pd.DataFrame({
    "Recent_4_Weeks": recent_sales,
    "Previous_4_Weeks": previous_sales
}).fillna(0)

comparison["Change_Percentage"] = (
    (comparison["Recent_4_Weeks"] -
     comparison["Previous_4_Weeks"]) /
    comparison["Previous_4_Weeks"].replace(0, 1)
) * 100

comparison = comparison.reset_index()

# Best-performing products
st.subheader("🔥 Products with Highest Recent Sales")

top_recent = comparison.nlargest(
    10, "Recent_4_Weeks"
)

st.dataframe(top_recent, use_container_width=True)

# Declining products
st.subheader("📉 Products with Declining Sales")

declining = comparison[
    (comparison["Previous_4_Weeks"] > 0) &
    (comparison["Change_Percentage"] < -10)
].sort_values("Change_Percentage")

st.dataframe(declining.head(10), use_container_width=True)

# Business recommendations
st.subheader("🧠 AI Business Recommendations")

if not top_recent.empty:
    best_product = top_recent.iloc[0]

    st.success(
        f"Product {best_product['StockCode']} "
        "has the highest recent sales. "
        "Consider monitoring its inventory."
    )

if not declining.empty:
    declining_product = declining.iloc[0]

    st.warning(
        f"Product {declining_product['StockCode']} "
        "has declining sales. Review its pricing, "
        "promotion and demand."
    )

if declining.empty:
    st.info("No significant sales decline detected.")