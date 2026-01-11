"""
Calories Burned Predictor - Streamlit App

How to run:
1. Save this file as `calories_predictor_streamlit.py`.
2. (Optional) Create a `requirements.txt` with the packages listed below and install them:
   pip install -r requirements.txt
   # requirements.txt contents (example):
   # streamlit
   # pandas
   # numpy
   # scikit-learn
   # xgboost  # optional; app will fall back if not installed
   # matplotlib
   # seaborn
   # joblib

3. Run the app with:
   streamlit run calories_predictor_streamlit.py

What this app does:
- Lets you upload `exercise.csv` and `calories.csv` (or reads local files if present).
- Merges the data, performs basic EDA and visualization.
- Preprocesses features, trains a regression model (XGBoost if available, otherwise GradientBoosting).
- Shows evaluation metrics and plots actual vs predicted.
- Allows manual input for single-user prediction and lets you download the trained model.

Notes:
- The script is robust to the presence/absence of xgboost: it will use xgboost when available.
- The app dynamically detects model input features from the merged dataset so you don't have to hardcode columns.

"""

import io
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn import metrics

# try to import XGBoost, otherwise fall back
try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False
    XGBRegressor = None

st.set_page_config(page_title="Calories Burned Predictor", layout="wide")

st.title("🔥 Calories Burned Predictor")
st.markdown(
    "Upload `exercise.csv` and `calories.csv`, then train a model to predict calories burned.\n"
    "If you don't upload, the app will attempt to read `exercise.csv` and `calories.csv` from the current folder."
)

# ---- Helper functions ----
@st.cache_data
def load_csv_from_bytes(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes))

@st.cache_data
def try_load_local(name):
    try:
        return pd.read_csv(name)
    except Exception:
        return None

@st.cache_data
def prepare_data(ex_df, cal_df):
    df = pd.concat([ex_df, cal_df['Calories']], axis=1)
    # Normalize column names (strip)
    df.columns = [c.strip() for c in df.columns]
    # Convert Gender to numeric if present
    if 'Gender' in df.columns:
        df['Gender'] = df['Gender'].astype(str).str.lower().map({'male': 0, 'female': 1}).fillna(df['Gender'])
    return df

@st.cache_data
def get_feature_target(df):
    if 'Calories' not in df.columns:
        raise ValueError('Merged dataframe must contain `Calories` column.')
    X = df.drop(columns=[c for c in df.columns if c.lower() == 'user_id' or c == 'Calories'])
    y = df['Calories']
    return X, y

# ---- UI: File upload ----
col1, col2 = st.columns(2)
with col1:
    uploaded_ex = st.file_uploader("Upload exercise.csv", type=['csv'])
with col2:
    uploaded_cal = st.file_uploader("Upload calories.csv", type=['csv'])

ex_df = None
cal_df = None
if uploaded_ex is not None and uploaded_cal is not None:
    ex_df = load_csv_from_bytes(uploaded_ex.read())
    cal_df = load_csv_from_bytes(uploaded_cal.read())
else:
    # try to read local files
    ex_df = try_load_local('exercise.csv')
    cal_df = try_load_local('calories.csv')

if ex_df is None or cal_df is None:
    st.warning('Please upload both files (exercise.csv and calories.csv) or place them in the app folder.')
    st.stop()

st.success('Files loaded — showing first few rows of each file')

st.subheader('Exercise data sample')
st.dataframe(ex_df.head())
st.subheader('Calories data sample')
st.dataframe(cal_df.head())

# Merge / prepare
with st.spinner('Preparing dataset...'):
    df = prepare_data(ex_df, cal_df)

st.subheader('Merged dataset — preview')
st.dataframe(df.head())

st.markdown(f"**Dataset shape:** {df.shape[0]} rows × {df.shape[1]} columns")

# Data info and missing values
if st.checkbox('Show data info & missing value counts'):
    buf = io.StringIO()
    df.info(buf=buf)
    s = buf.getvalue()
    st.text(s)
    st.write('Missing values per column:')
    st.write(df.isnull().sum())

# EDA plots
if st.checkbox('Show basic visualizations'):
    st.subheader('Distributions')
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if numeric_cols:
        fig, ax = plt.subplots(figsize=(10, 4))
        # Show histograms for numeric columns (first 4)
        n = min(4, len(numeric_cols))
        for i, col in enumerate(numeric_cols[:n]):
            plt.clf()
            sns.histplot(df[col].dropna(), kde=True)
            plt.title(f'Distribution of {col}')
            st.pyplot(plt.gcf())
    st.subheader('Correlation heatmap')
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='Blues', square=True)
    st.pyplot(fig)

# Prepare features and target
try:
    X, y = get_feature_target(df)
except ValueError as e:
    st.error(str(e))
    st.stop()

st.write('Detected feature columns for modelling:')
st.write(list(X.columns))

# Fill missing numeric values (simple) and drop columns with too many missing
if X.isnull().any().any():
    fill_method = st.selectbox('Choose missing-value strategy (numeric cols)', options=['mean', 'median', 'drop rows'])
    if fill_method == 'mean':
        X = X.fillna(X.mean())
    elif fill_method == 'median':
        X = X.fillna(X.median())
    else:
        combined = pd.concat([X, y], axis=1).dropna()
        X = combined[X.columns]
        y = combined[y.name]

# Convert non-numeric columns via one-hot encoding
non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
if non_numeric:
    st.write('One-hot encoding will be applied to:', non_numeric)
    X = pd.get_dummies(X, columns=non_numeric, drop_first=True)

# Train/Test split controls
st.sidebar.header('Training options')
test_size = st.sidebar.slider('Test set size (fraction)', 0.05, 0.5, 0.2, 0.05)
random_state = st.sidebar.number_input('Random state (int)', value=2, step=1)
model_choice = st.sidebar.selectbox('Model', options=('Auto (XGBoost if available, else GradientBoosting)', 'XGBoost (if installed)', 'GradientBoosting'))

# Hyperparameters
st.sidebar.subheader('Hyperparameters')
estimators = st.sidebar.number_input('n_estimators', min_value=10, max_value=2000, value=100, step=10)
learning_rate = st.sidebar.number_input('learning_rate (only for boosting models)', min_value=0.001, max_value=1.0, value=0.1, format='%.3f')
max_depth = st.sidebar.number_input('max_depth (trees)', min_value=1, max_value=20, value=3, step=1)

# Build model
def build_model(choice, n_estimators, lr, max_depth):
    if choice == 'Auto (XGBoost if available, else GradientBoosting)':
        if XGB_AVAILABLE:
            choice = 'XGBoost'
        else:
            choice = 'GradientBoosting'
    if choice == 'XGBoost':
        if not XGB_AVAILABLE:
            st.warning('XGBoost not installed — falling back to GradientBoostingRegressor')
            return GradientBoostingRegressor(n_estimators=n_estimators)
        return XGBRegressor(n_estimators=int(n_estimators), learning_rate=float(lr), max_depth=int(max_depth), verbosity=0)
    else:
        return GradientBoostingRegressor(n_estimators=int(n_estimators), learning_rate=float(lr), max_depth=int(max_depth))

model = build_model(model_choice, estimators, learning_rate, max_depth)

# Train the model when user presses the button
if st.button('Train model'):
    with st.spinner('Training model...'):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=float(test_size), random_state=int(random_state))

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])

        pipeline.fit(X_train, y_train)

        preds = pipeline.predict(X_test)

        mae = metrics.mean_absolute_error(y_test, preds)
        mse = metrics.mean_squared_error(y_test, preds)
        rmse = np.sqrt(mse)
        r2 = metrics.r2_score(y_test, preds)

        st.subheader('Evaluation on test set')
        st.write(f'MAE: {mae:.3f}')
        st.write(f'RMSE: {rmse:.3f}')
        st.write(f'R^2: {r2:.3f}')

        # Plot actual vs predicted
        fig, ax = plt.subplots()
        ax.scatter(y_test, preds, alpha=0.6)
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--')
        ax.set_xlabel('Actual Calories')
        ax.set_ylabel('Predicted Calories')
        ax.set_title('Actual vs Predicted')
        st.pyplot(fig)

        # Save model for download
        buf = io.BytesIO()
        joblib.dump(pipeline, buf)
        buf.seek(0)
        st.download_button('Download trained model (joblib)', data=buf, file_name='calories_model.joblib')

        # Store trained pipeline in session state for prediction
        st.session_state['pipeline'] = pipeline
        st.success('Training complete — model stored in session.')

# Single prediction UI
st.subheader('Predict calories for a single person')

if 'pipeline' in st.session_state:
    pipe = st.session_state['pipeline']

    st.markdown('Fill the fields below to predict calories burned')
    input_dict = {}
    for col in X.columns:
        if np.issubdtype(X[col].dtype, np.number):
            mn = float(X[col].min()) if not np.isinf(X[col].min()) else 0.0
            mx = float(X[col].max()) if not np.isinf(X[col].max()) else mn + 100.0
            input_dict[col] = st.number_input(col, value=float(X[col].median()), min_value=mn, max_value=mx)
        else:
            unique_vals = df[col].dropna().unique().tolist()
            input_dict[col] = st.selectbox(col, options=unique_vals)

    if st.button('Predict'):
        input_df = pd.DataFrame([input_dict])
        # Apply same encoding if needed (we used get_dummies earlier) - ensure columns align
        # Align input_df to X columns
        input_df = pd.get_dummies(input_df)
        for required_col in X.columns:
            if required_col not in input_df.columns:
                input_df[required_col] = 0
        input_df = input_df[X.columns]

        pred_val = pipe.predict(input_df)[0]
        st.metric('Predicted Calories burned', f'{pred_val:.2f} kcal')
else:
    st.info('Train a model first to enable single predictions.')

st.markdown('---')
# st.caption('App generated by ChatGPT — modify hyperparameters or preprocessing as needed for your dataset.')
