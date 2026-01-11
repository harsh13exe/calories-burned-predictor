# 🔥 Calories Burned Predictor (Machine Learning + Streamlit)

An end-to-end Machine Learning application that predicts the number of calories burned during exercise based on user attributes and workout data.  
The project includes data analysis, visualization, model training, evaluation, and an interactive web UI built with Streamlit.

---

## 🚀 Project Overview

This project demonstrates a complete ML workflow:

- Data loading and preprocessing
- Exploratory Data Analysis (EDA)
- Feature engineering
- Regression model training
- Model evaluation
- Interactive prediction UI

The application allows users to input exercise-related details and instantly get predicted calories burned.

---

## ✨ Features

- 📊 Data analysis and visualizations (distributions & correlation heatmap)
- 🔄 Automatic data preprocessing
- 🤖 Machine Learning regression model
  - Uses **XGBoost** if available
  - Falls back to **Gradient Boosting Regressor**
- 📈 Model evaluation (MAE, RMSE, R² score)
- 🖥️ Interactive Streamlit web interface
- ⬇️ Download trained ML model
- 🧮 Real-time single-user calorie prediction

---

## 🧠 Tech Stack

- **Language:** Python
- **Libraries & Tools:**
  - Pandas, NumPy
  - Scikit-learn
  - XGBoost
  - Matplotlib, Seaborn
  - Streamlit
  - Joblib

---

## 📂 Project Structure

calories-burned-predictor/
│── calories_predictor_streamlit.py
│── exercise.csv
│── calories.csv
│── requirements.txt
│── README.md
│── .gitignore

---

## ▶️ How to Run the Project

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/<your-username>/calories-burned-predictor.git
cd calories-burned-predictor

2️⃣ Create Virtual Environment (Recommended)
python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows

3️⃣ Install Dependencies
pip install -r requirements.txt


If xgboost fails to install, remove it from requirements.txt.
The app will automatically use an alternative model.

4️⃣ Run the Streamlit App
streamlit run calories_predictor_streamlit.py

5️⃣ Open in Browser
http://localhost:8501
```
