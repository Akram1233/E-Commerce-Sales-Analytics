# 🛒 ShopCast AI
### E-Commerce Sales Analytics & Demand Forecasting System

ShopCast AI is a machine learning-based e-commerce analytics project designed to analyze historical sales, forecast product demand, and generate business insights.

## 🎯 Project Objectives

- Analyze historical e-commerce sales.
- Identify best-selling products.
- Track monthly revenue trends.
- Forecast next-week product demand.
- Identify products with declining sales.
- Generate data-driven business recommendations.

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Streamlit
- Plotly
- Joblib
- Jupyter Notebook

## 📂 Project Structure

```text
ShopCast-AI/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── models/
│
├── dashboard/
│   └── app.py
│
├── src/
├── tests/
├── requirements.txt
├── README.md
└── .gitignore
```

## 📊 Main Features

1. Sales Analytics Dashboard
2. Monthly Revenue Analysis
3. Top-Selling Product Analysis
4. Country-wise Sales Analysis
5. Machine Learning Demand Forecasting
6. Smart Business Recommendations

## 🤖 Machine Learning Models

The project explores:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

Models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score
- Weighted Absolute Percentage Error (WAPE)

## 📁 Dataset

Dataset: UCI Online Retail Dataset.

Source: https://archive.ics.uci.edu/dataset/352/online+retail

The dataset contains historical online retail transactions. It is used for educational and portfolio purposes and is not actual Flipkart sales data.

## 🚀 How to Run

### 1. Clone the repository

```bash
git https://github.com/Akram1233/E-Commerce-Sales-Analytics
```

### 2. Open project folder

```bash
cd ShopCast-AI
```

### 3. Create virtual environment

```bash
python -m venv venv
```

### 4. Activate environment on Windows

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run dashboard

```bash
streamlit run dashboard/app.py
```

## 🔮 Future Improvements

- Real-time sales forecasting.
- Inventory optimization.
- Product-level forecasting improvements.
- SQL database integration.
- Model monitoring and retraining.
- Cloud deployment.

## 👨‍💻 Author

Akram Sheikh

B.Tech Information Technology

Interested in Data Science, Machine Learning and AI.
