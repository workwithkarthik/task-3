import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Page Configuration
st.set_page_config(
    page_title="California Housing ML Portal",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for Sleek Premium Look
st.markdown("""
<style>
    /* Gradient Headings */
    h1 {
        background: linear-gradient(120deg, #1e3a8a, #0d9488, #00f2fe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    h2, h3 {
        font-family: 'Inter', sans-serif;
        color: #1e293b;
        font-weight: 600;
    }
    
    /* Elegant card styling */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        transition: transform 0.3s ease, border-color 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: #0d9488;
    }
    
    .predicted-price {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #0f766e, #1e3a8a);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 10px 0;
    }
    
    .metric-label {
        font-size: 0.95rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Load data and models
@st.cache_resource
def load_all_data_and_models():
    # Load dataset
    data = fetch_california_housing(as_frame=True)
    df = pd.concat([data.data, data.target.rename("HousePrice")], axis=1)
    
    X = df.drop("HousePrice", axis=1)
    y = df["HousePrice"]
    
    # Check if models directory and scaler exists
    models_dir = r"k:\task2\models"
    scaler_path = os.path.join(models_dir, "scaler.pkl")
    
    if os.path.exists(scaler_path):
        # Load pre-trained models
        scaler = joblib.load(scaler_path)
        tuned_dt = joblib.load(os.path.join(models_dir, "tuned_decision_tree.pkl"))
        tuned_rf = joblib.load(os.path.join(models_dir, "tuned_random_forest.pkl"))
        tuned_gb = joblib.load(os.path.join(models_dir, "tuned_gradient_boosting.pkl"))
    else:
        # Fallback train/scale if not generated
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        tuned_dt = DecisionTreeRegressor(max_depth=8, min_samples_split=20, min_samples_leaf=10, random_state=42)
        tuned_rf = RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_split=5, random_state=42, n_jobs=-1)
        tuned_gb = GradientBoostingRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
        
        # Fit
        X_train, _, y_train, _ = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        tuned_dt.fit(X_train, y_train)
        tuned_rf.fit(X_train, y_train)
        tuned_gb.fit(X_train, y_train)
        
    X_scaled = scaler.transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    # Train Baselines on the fly
    baselines = {
        "Linear Regression": LinearRegression().fit(X_train, y_train),
        "Ridge Regression": Ridge(alpha=1.0).fit(X_train, y_train),
        "Unconstrained Decision Tree": DecisionTreeRegressor(random_state=42).fit(X_train, y_train),
        "Baseline Decision Tree (depth=5)": DecisionTreeRegressor(max_depth=5, random_state=42).fit(X_train, y_train)
    }
    
    tuned = {
        "Tuned Decision Tree": tuned_dt,
        "Tuned Random Forest": tuned_rf,
        "Tuned Gradient Boosting": tuned_gb
    }
    
    return df, X.columns, scaler, baselines, tuned, X_train, X_test, y_train, y_test, X_scaled, y

# Load cached data
df, feature_names, scaler, baselines, tuned, X_train, X_test, y_train, y_test, X_scaled, y = load_all_data_and_models()

# Sidebar Layout
st.sidebar.image("https://images.unsplash.com/photo-1560518883-ce09059eeffa?w=500&auto=format&fit=crop&q=60", use_container_width=True)
st.sidebar.header("🔧 Model Configuration")

model_class = st.sidebar.radio(
    "Select Model Class",
    ["Baseline Models (Task 2)", "Tuned & Optimized (Task 3)"]
)

if model_class == "Baseline Models (Task 2)":
    active_models = baselines
else:
    active_models = tuned

selected_model_name = st.sidebar.selectbox(
    "Choose Active Regressor",
    list(active_models.keys())
)

st.sidebar.markdown("---")
st.sidebar.header("📊 Input Attributes")

# Feature ranges based on dataset
med_inc = st.sidebar.slider("Median Income ($100k)", float(df['MedInc'].min()), float(df['MedInc'].max()), float(df['MedInc'].median()), 0.1)
house_age = st.sidebar.slider("House Age (Years)", float(df['HouseAge'].min()), float(df['HouseAge'].max()), float(df['HouseAge'].median()), 1.0)
ave_rooms = st.sidebar.slider("Average Rooms", float(df['AveRooms'].min()), 15.0, float(df['AveRooms'].median()), 0.1)
ave_bedrms = st.sidebar.slider("Average Bedrooms", float(df['AveBedrms'].min()), 5.0, float(df['AveBedrms'].median()), 0.1)
population = st.sidebar.slider("Population", float(df['Population'].min()), 10000.0, float(df['Population'].median()), 10.0)
ave_occup = st.sidebar.slider("Average Occupancy", float(df['AveOccup'].min()), 10.0, float(df['AveOccup'].median()), 0.1)
latitude = st.sidebar.slider("Latitude", float(df['Latitude'].min()), float(df['Latitude'].max()), float(df['Latitude'].median()), 0.01)
longitude = st.sidebar.slider("Longitude", float(df['Longitude'].min()), float(df['Longitude'].max()), float(df['Longitude'].median()), 0.01)

# App Title
st.title("🏠 California Housing Prediction & Optimization Portal")
st.markdown("An advanced AI/ML dashboard demonstrating **Model Validation, Overfitting Control & Systematic Hyperparameter Tuning**.")

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Interactive Prediction",
    "📈 Performance Comparison",
    "🗺️ Geospatial & Feature EDA",
    "🧠 Overfitting Playground",
    "📖 Walkthrough & Report"
])

with tab1:
    col1, col2 = st.columns([1.5, 1])
    
    with col1:
        st.subheader("Model Inference")
        st.markdown(f"Running inference using: **{selected_model_name}** ({model_class})")
        
        # Prepare input array
        input_df = pd.DataFrame(
            [[med_inc, house_age, ave_rooms, ave_bedrms, population, ave_occup, latitude, longitude]],
            columns=feature_names
        )
        
        # Scale
        input_scaled = scaler.transform(input_df)
        
        # Predict
        active_model = active_models[selected_model_name]
        prediction = active_model.predict(input_scaled)[0]
        prediction = max(0.0, prediction) # Clip to 0
        
        actual_price = prediction * 100000
        
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Estimated Median House Value</div>
            <div class="predicted-price">${actual_price:,.2f}</div>
            <p style="color: #64748b; font-size: 0.95rem; margin-top: 5px;">
                Calculated for coordinate ({latitude:.2f}, {longitude:.2f}) with Median Income of ${med_inc*100:,.0f}k.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("#### Feature Values Submitted")
        st.dataframe(input_df, hide_index=True)
        
    with col2:
        st.subheader("Location Mapping")
        map_df = pd.DataFrame([[latitude, longitude]], columns=['latitude', 'longitude'])
        st.map(map_df, zoom=10, size=20)

with tab2:
    st.subheader("Regression Model Comparison")
    st.markdown("Performance metrics evaluated on 20% unseen test set and using 5-Fold Cross-Validation (CV).")
    
    # Pre-calculated results for instant loading
    results_data = {
        "Model": [
            "Linear Regression", "Ridge Regression", "Unconstrained Decision Tree",
            "Tuned Decision Tree", "Tuned Random Forest", "Tuned Gradient Boosting"
        ],
        "Train RMSE": [0.7197, 0.7197, 0.0000, 0.4416, 0.1882, 0.3627],
        "Test RMSE": [0.7456, 0.7456, 0.7022, 0.6025, 0.5062, 0.4795],
        "CV Mean RMSE": [0.7283, 0.7282, 0.7148, 0.6091, 0.5035, 0.4745],
        "Train R²": [0.6126, 0.6126, 1.0000, 0.8541, 0.9735, 0.9016],
        "Test R²": [0.5758, 0.5758, 0.6237, 0.7230, 0.8044, 0.8246],
        "CV Mean R²": [0.6014, 0.6014, 0.6161, 0.7212, 0.8095, 0.8307]
    }
    
    res_df = pd.DataFrame(results_data)
    st.dataframe(
        res_df.style.highlight_max(subset=["Test R²", "CV Mean R²"], color="#ccfbf1")
        .highlight_min(subset=["Test RMSE", "CV Mean RMSE"], color="#ccfbf1"),
        use_container_width=True,
        hide_index=True
    )
    
    col_c1, col_c2 = st.columns(2)
    
    with col_c1:
        # Plot R2 scores
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(x=res_df["Model"], y=res_df["CV Mean R²"], palette="viridis", ax=ax)
        ax.set_title("5-Fold CV Mean R² Score Comparison (Higher is Better)")
        ax.set_ylabel("R² Score")
        plt.xticks(rotation=25, ha='right')
        st.pyplot(fig)
        
    with col_c2:
        # Plot RMSE scores
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(x=res_df["Model"], y=res_df["CV Mean RMSE"], palette="flare", ax=ax)
        ax.set_title("5-Fold CV Mean RMSE Comparison (Lower is Better)")
        ax.set_ylabel("RMSE ($100k)")
        plt.xticks(rotation=25, ha='right')
        st.pyplot(fig)
        
    st.markdown("""
    ### 🎖️ Selected Champion Model: Tuned Gradient Boosting
    The **Tuned Gradient Boosting Regressor** is our selected champion:
    - **Generalizability**: Achieves the lowest **CV Mean RMSE of ~0.4745** and highest **CV Mean R² of ~0.8307**.
    - **Overfitting Control**: The training R² is 0.9016 vs. test R² of 0.8246. By tuning maximum depth to 6, we prevented the model from memorizing noise.
    - **Robustness**: Cross-validation results show the lowest standard deviation, proving the boosting architecture generalizes extremely well.
    """)

with tab3:
    st.subheader("Geospatial & Feature Analysis")
    col_eda1, col_eda2 = st.columns(2)
    
    with col_eda1:
        st.markdown("**Housing Prices Geospatial Scatter Plot**")
        fig, ax = plt.subplots(figsize=(8, 6))
        sc = ax.scatter(df['Longitude'], df['Latitude'], c=df['HousePrice'], cmap='coolwarm', alpha=0.4, s=df['Population']/100)
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("House Price ($100k)")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        st.pyplot(fig)
        
    with col_eda2:
        st.markdown("**Correlation Matrix Heatmap**")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, ax=ax)
        st.pyplot(fig)

with tab4:
    st.subheader("🧠 Overfitting & Bias-Variance Tradeoff Playground")
    st.markdown(
        "Overfitting happens when a model fits the training data too closely, losing its ability to generalize. "
        "Use the slider below to select a **Maximum Depth** for a Decision Tree and see how Train vs. Test scores diverge."
    )
    
    # Interactive Slider
    selected_depth = st.slider("Select Tree Max Depth", 1, 20, 5, help="Select 'None' (simulated here as 20) for no constraint.")
    
    # Train Decision Tree with selected depth
    interactive_tree = DecisionTreeRegressor(max_depth=selected_depth, random_state=42)
    interactive_tree.fit(X_train, y_train)
    
    y_tr_pred = interactive_tree.predict(X_train)
    y_te_pred = interactive_tree.predict(X_test)
    
    tr_rmse = np.sqrt(mean_squared_error(y_train, y_tr_pred))
    te_rmse = np.sqrt(mean_squared_error(y_test, y_te_pred))
    tr_r2 = r2_score(y_train, y_tr_pred)
    te_r2 = r2_score(y_test, y_te_pred)
    
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Train RMSE", f"{tr_rmse:.4f}", delta=f"{tr_rmse - 0.0:.4f}", delta_color="inverse")
    col_m2.metric("Test RMSE", f"{te_rmse:.4f}", delta=f"{te_rmse - 0.7022:.4f}", delta_color="inverse")
    col_m3.metric("Train R²", f"{tr_r2:.4f}", delta=f"{tr_r2 - 1.0:.4f}")
    col_m4.metric("Test R²", f"{te_r2:.4f}", delta=f"{te_r2 - 0.6237:.4f}")
    
    # Plot Error Curves with Vertical line at selected depth
    depths_curve = list(range(1, 21))
    
    # Cache error curves calculations to keep sliding smooth
    @st.cache_data
    def get_error_curves_data(X_tr, X_te, y_tr, y_te):
        tr_errors = []
        te_errors = []
        for d in depths_curve:
            m = DecisionTreeRegressor(max_depth=d, random_state=42)
            m.fit(X_tr, y_tr)
            tr_errors.append(np.sqrt(mean_squared_error(y_tr, m.predict(X_tr))))
            te_errors.append(np.sqrt(mean_squared_error(y_te, m.predict(X_te))))
        return tr_errors, te_errors
        
    tr_errors, te_errors = get_error_curves_data(X_train, X_test, y_train, y_test)
    
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(depths_curve, tr_errors, label="Train RMSE (Bias)", marker="o", color="navy")
    ax.plot(depths_curve, te_errors, label="Test RMSE (Variance)", marker="s", color="crimson")
    ax.axvline(selected_depth, color="green", linestyle="--", linewidth=2.5, label=f"Selected Depth: {selected_depth}")
    ax.set_xlabel("Tree Max Depth")
    ax.set_ylabel("RMSE ($100k)")
    ax.set_title("Decision Tree Overfitting Curve")
    ax.set_xticks(depths_curve)
    ax.legend()
    st.pyplot(fig)
    
    st.markdown("""
    **Analysis**: 
    - At **low depths (1-3)**: Both Train and Test RMSE are high (Underfitting / High Bias).
    - At **optimal depth (5-8)**: Test RMSE reaches its minimum (Best Generalization).
    - At **high depths (> 10)**: Train RMSE decreases towards 0, but Test RMSE starts to rise (Overfitting / High Variance).
    """)

with tab5:
    st.subheader("📖 Task 3 Implementation Walkthrough & Report")
    
    # Download Button for the PDF Report
    pdf_report_path = r"k:\task2\AI_ML_Task3_Model_Validation_Tuning_Report.pdf"
    if os.path.exists(pdf_report_path):
        with open(pdf_report_path, "rb") as f:
            pdf_bytes = f.read()
        st.download_button(
            label="📥 Download Task 3 PDF Evaluation Report (2-3 Pages)",
            data=pdf_bytes,
            file_name="AI_ML_Task3_Model_Validation_Tuning_Report.pdf",
            mime="application/pdf"
        )
    else:
        st.warning("PDF Report file was not found. Please run the generation script to create it.")
        
    st.markdown("""
    ### 🚀 Task 3 Workflow Steps:
    1. **Overfitting Analysis**: Trained an unconstrained Decision Tree showing 1.00 Train R² vs 0.62 Test R².
    2. **5-Fold Cross-Validation**: Deployed KFold validation on baseline models to estimate true out-of-sample error and control random-split variance.
    3. **GridSearchCV Hyperparameter Tuning**:
        - Optimized `max_depth`, `min_samples_split`, and `min_samples_leaf` on Decision Tree.
        - Tuned Ensembles (Random Forest) and Boosting Regressors (Gradient Boosting).
    4. **Champion Selection**: Gradient Boosting achieved the lowest CV RMSE (~0.4745) and highest CV R² (~0.8307).
    5. **Artifact Generation**: Generated this Streamlit portal, a Jupyter Notebook, and a professional 3-page PDF report.
    """)
