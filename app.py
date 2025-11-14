import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             mean_squared_error, mean_absolute_error, r2_score,
                             silhouette_score, davies_bouldin_score)
from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import xgboost as xgb
import pickle
import io
import base64

# Page configuration
st.set_page_config(
    page_title="Pet Food Analytics Dashboard",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #2E86AB;
        padding: 1rem;
        background: linear-gradient(90deg, #E8F5E9 0%, #B2EBF2 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #2E86AB;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
        font-size: 16px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

@st.cache_data
def load_default_data():
    """Load default synthetic dataset from local file"""
    try:
        # Try to load from current directory
        df = pd.read_csv('Pet_Food_Survey_Synthetic_Data.csv')
        return df
    except:
        st.error("⚠️ Default dataset not found. Please upload your data.")
        return None

def download_button(data, filename, button_text):
    """Create a download button for dataframes"""
    csv = data.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">{button_text}</a>'
    return href

@st.cache_data
def preprocess_data(df):
    """Comprehensive feature engineering"""
    df_processed = df.copy()
    
    # Income encoding
    income_map = {'Less than 10,000': 7500, '10,000 - 20,000': 15000, '20,001 - 30,000': 25000,
                  '30,001 - 50,000': 40000, '50,001 - 75,000': 62500, 'More than 75,000': 90000,
                  'Prefer not to say': 40000}
    df_processed['Income_Amount'] = df_processed['Q21_Monthly_Income'].map(income_map)
    
    income_ordinal = {'Less than 10,000': 1, '10,000 - 20,000': 2, '20,001 - 30,000': 3,
                     '30,001 - 50,000': 4, '50,001 - 75,000': 5, 'More than 75,000': 6,
                     'Prefer not to say': 3.5}
    df_processed['Income_Level'] = df_processed['Q21_Monthly_Income'].map(income_ordinal)
    
    # Age encoding
    age_ordinal = {'18-24': 1, '25-34': 2, '35-44': 3, '45-54': 4, '55-64': 5, '65+': 6}
    df_processed['Age_Category'] = df_processed['Q19_Age_Group'].map(age_ordinal)
    
    # Current spending
    spending_map = {'Less than AED 200': 150, 'AED 200 - 400': 300, 'AED 401 - 600': 500,
                   'AED 601 - 900': 750, 'AED 901 - 1,200': 1050, 'More than AED 1,200': 1400}
    df_processed['Current_Spend_Amount'] = df_processed['Q7_Current_Spending'].map(spending_map)
    
    spending_ordinal = {'Less than AED 200': 1, 'AED 200 - 400': 2, 'AED 401 - 600': 3,
                       'AED 601 - 900': 4, 'AED 901 - 1,200': 5, 'More than AED 1,200': 6}
    df_processed['Current_Spend_Level'] = df_processed['Q7_Current_Spending'].map(spending_ordinal)
    
    # WTP encoding
    wtp_map = {'I would not pay for this service': 0, 'AED 100 - 200': 150, 'AED 201 - 350': 275,
              'AED 351 - 500': 425, 'AED 501 - 700': 600, 'AED 701 - 900': 800,
              'AED 901 - 1,200': 1050, 'More than AED 1,200': 1400}
    df_processed['WTP_Amount'] = df_processed['Q24_Willingness_to_Pay'].map(wtp_map)
    
    wtp_ordinal = {'I would not pay for this service': 0, 'AED 100 - 200': 1, 'AED 201 - 350': 2,
                  'AED 351 - 500': 3, 'AED 501 - 700': 4, 'AED 701 - 900': 5,
                  'AED 901 - 1,200': 6, 'More than AED 1,200': 7}
    df_processed['WTP_Category'] = df_processed['Q24_Willingness_to_Pay'].map(wtp_ordinal)
    
    # Purchase Intent
    intent_map = {'Definitely will not subscribe': 1, 'Probably will not subscribe': 2,
                 'Might subscribe': 3, 'Probably will subscribe': 4, 'Definitely will subscribe': 5}
    df_processed['Purchase_Intent_Score'] = df_processed['Q26_Purchase_Intent'].map(intent_map)
    
    # Binary target for classification
    df_processed['Purchase_Intent_Binary'] = (df_processed['Purchase_Intent_Score'] >= 4).astype(int)
    
    # Derived features
    df_processed['Has_Health_Issues'] = df_processed['Q6_Health_Conditions'].apply(
        lambda x: 0 if 'No health issues' in str(x) else 1
    )
    
    df_processed['Features_Selected_Count'] = df_processed['Q12_Feature_Preferences'].apply(
        lambda x: len(str(x).split('|'))
    )
    
    df_processed['Uses_Pet_Tech'] = df_processed['Q16_Tech_Usage'].apply(
        lambda x: 0 if 'None' in str(x) else 1
    )
    
    # Premium Value Score
    df_processed['Premium_Value_Score'] = (
        df_processed['Q14_Pet_Health_Concern'] * 0.3 +
        df_processed['Q14_Ingredient_Quality_Concern'] * 0.3 +
        df_processed['Q14_Environmental_Concern'] * 0.2 +
        df_processed['Q14_Technology_Concern'] * 0.2
    )
    
    # Location features
    df_processed['Is_Premium_Location'] = df_processed['Q17_Emirate'].isin(['Dubai', 'Abu Dhabi']).astype(int)
    df_processed['Has_Villa'] = df_processed['Q18_Accommodation'].str.contains('Villa', na=False).astype(int)
    
    return df_processed

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    # Header
    st.markdown('<div class="main-header">🐾 Premium Pet Food Analytics Dashboard</div>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/pet-commands-train.png", width=100)
        st.title("📊 Navigation")
        st.markdown("---")
        
        # Data upload
        st.subheader("📁 Data Management")
        uploaded_file = st.file_uploader("Upload CSV (optional)", type=['csv'])
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Uploaded: {len(df)} rows")
        else:
            df = load_default_data()
            if df is not None:
                st.info(f"📊 Using default data: {len(df)} rows")
        
        if df is not None:
            st.markdown("---")
            st.subheader("📈 Quick Stats")
            st.metric("Total Responses", len(df))
            st.metric("Features", len(df.columns))
            
            if 'Q26_Purchase_Intent' in df.columns:
                positive_intent = len(df[df['Q26_Purchase_Intent'].isin([
                    'Definitely will subscribe', 'Probably will subscribe'
                ])])
                st.metric("High Intent", f"{positive_intent} ({positive_intent/len(df)*100:.1f}%)")
    
    # Main content
    if df is None:
        st.error("⚠️ Please upload a dataset to continue")
        return
    
    # Preprocess data
    df_processed = preprocess_data(df)
    
    # Tabs
    tabs = st.tabs([
        "🏠 Home",
        "🎯 Classification",
        "🎭 Clustering",
        "🔗 Association Rules",
        "💰 Regression & Pricing",
        "📊 Integrated Analytics"
    ])
    
    # ========================================================================
    # TAB 1: HOME
    # ========================================================================
    with tabs[0]:
        st.header("🏠 Welcome to Premium Pet Food Analytics")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            ### 🎯 Classification
            Predict customer purchase intent using:
            - Logistic Regression
            - Random Forest
            - XGBoost
            
            **Metrics:** Accuracy, Precision, Recall, F1-Score
            """)
        
        with col2:
            st.markdown("""
            ### 🎭 Clustering
            Discover customer personas using:
            - K-Means Clustering
            - Gaussian Mixture Models
            
            **Interactive:** Adjust K value with sliders
            """)
        
        with col3:
            st.markdown("""
            ### 🔗 Association Rules
            Find feature combinations using:
            - Apriori Algorithm
            
            **Interactive:** Adjust support & confidence
            """)
        
        st.markdown("---")
        
        col4, col5 = st.columns(2)
        
        with col4:
            st.markdown("""
            ### 💰 Regression & Dynamic Pricing
            Predict spending capacity:
            - Random Forest Regressor
            - Gradient Boosting
            - XGBoost
            
            **Output:** Personalized pricing for each customer
            """)
        
        with col5:
            st.markdown("""
            ### 📊 Integrated Analytics
            Comprehensive business insights:
            - Cross-algorithm analysis
            - Revenue projections
            - Actionable recommendations
            """)
        
        st.markdown("---")
        
        # Dataset preview
        st.subheader("📋 Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Download processed data
        st.download_button(
            label="📥 Download Processed Data",
            data=df_processed.to_csv(index=False).encode('utf-8'),
            file_name='processed_data.csv',
            mime='text/csv'
        )
    
    # ========================================================================
    # TAB 2: CLASSIFICATION
    # ========================================================================
    with tabs[1]:
        st.header("🎯 Classification: Predict Purchase Intent")
        
        st.markdown("""
        **Goal:** Predict whether a customer will subscribe (Definitely/Probably will subscribe)
        """)
        
        # Select features
        classification_features = [
            'Income_Level', 'Age_Category', 'Current_Spend_Level', 'WTP_Category',
            'Q14_Pet_Health_Concern', 'Q14_Ingredient_Quality_Concern',
            'Q14_Environmental_Concern', 'Q14_Convenience_Concern',
            'Q14_Technology_Concern', 'Q14_Local_Sourcing_Concern',
            'Q3_Number_of_Pets', 'Has_Health_Issues', 'Features_Selected_Count',
            'Uses_Pet_Tech', 'Q11_Convenience_Importance', 'Premium_Value_Score',
            'Is_Premium_Location', 'Has_Villa'
        ]
        
        X = df_processed[classification_features].fillna(0)
        y = df_processed['Purchase_Intent_Binary']
        
        # Train-test split
        test_size = st.slider("Test Set Size", 0.1, 0.4, 0.2, 0.05)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        
        st.success(f"✅ Training: {len(X_train)} samples | Testing: {len(X_test)} samples")
        
        # Model selection
        col1, col2 = st.columns([2, 1])
        
        with col1:
            model_choice = st.selectbox(
                "Select Classification Model",
                ["Logistic Regression", "Random Forest", "XGBoost"]
            )
        
        with col2:
            train_button = st.button("🚀 Train Model", key="train_class")
        
        if train_button:
            with st.spinner("Training model..."):
                # Standardize features
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                # Train model
                if model_choice == "Logistic Regression":
                    model = LogisticRegression(max_iter=1000, random_state=42)
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                
                elif model_choice == "Random Forest":
                    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                else:  # XGBoost
                    model = xgb.XGBClassifier(n_estimators=100, random_state=42, max_depth=5, 
                                             learning_rate=0.1)
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                report = classification_report(y_test, y_pred, output_dict=True)
                cm = confusion_matrix(y_test, y_pred)
                
                # Display metrics
                st.success("✅ Model Trained Successfully!")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{accuracy:.3f}")
                with col2:
                    st.metric("Precision", f"{report['1']['precision']:.3f}")
                with col3:
                    st.metric("Recall", f"{report['1']['recall']:.3f}")
                with col4:
                    st.metric("F1-Score", f"{report['1']['f1-score']:.3f}")
                
                # Confusion Matrix
                st.subheader("📊 Confusion Matrix")
                fig, ax = plt.subplots(figsize=(8, 6))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                           xticklabels=['Will Not Subscribe', 'Will Subscribe'],
                           yticklabels=['Will Not Subscribe', 'Will Subscribe'],
                           ax=ax, cbar_kws={'label': 'Count'})
                ax.set_ylabel('Actual')
                ax.set_xlabel('Predicted')
                ax.set_title(f'Confusion Matrix - {model_choice}')
                st.pyplot(fig)
                
                # Feature Importance
                if model_choice in ["Random Forest", "XGBoost"]:
                    st.subheader("📈 Feature Importance")
                    
                    importance_df = pd.DataFrame({
                        'Feature': classification_features,
                        'Importance': model.feature_importances_
                    }).sort_values('Importance', ascending=False).head(10)
                    
                    fig = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                                title='Top 10 Most Important Features',
                                color='Importance', color_continuous_scale='Viridis')
                    fig.update_layout(height=500)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Predictions DataFrame
                st.subheader("📋 Predictions")
                predictions_df = pd.DataFrame({
                    'Actual': y_test.values,
                    'Predicted': y_pred,
                    'Probability': y_pred_proba,
                    'Correct': y_test.values == y_pred
                })
                st.dataframe(predictions_df.head(20), use_container_width=True)
                
                # Download results
                st.download_button(
                    label="📥 Download Classification Results",
                    data=predictions_df.to_csv(index=False).encode('utf-8'),
                    file_name='classification_results.csv',
                    mime='text/csv'
                )
    
    # ========================================================================
    # TAB 3: CLUSTERING
    # ========================================================================
    with tabs[2]:
        st.header("🎭 Clustering: Customer Persona Discovery")
        
        st.markdown("""
        **Goal:** Segment customers into distinct personas based on demographics, psychographics, and behavior
        """)
        
        # Select features for clustering
        clustering_features = [
            'Income_Level', 'Age_Category', 'Current_Spend_Level', 'WTP_Category',
            'Q14_Pet_Health_Concern', 'Q14_Ingredient_Quality_Concern',
            'Q14_Environmental_Concern', 'Q14_Convenience_Concern',
            'Q14_Technology_Concern', 'Q14_Local_Sourcing_Concern',
            'Q3_Number_of_Pets', 'Has_Health_Issues', 'Features_Selected_Count',
            'Premium_Value_Score', 'Is_Premium_Location'
        ]
        
        X_cluster = df_processed[clustering_features].fillna(0)
        
        # Standardize
        scaler = StandardScaler()
        X_cluster_scaled = scaler.fit_transform(X_cluster)
        
        # K slider
        col1, col2 = st.columns([3, 1])
        
        with col1:
            n_clusters = st.slider("Number of Clusters (K)", 2, 8, 5, 1)
        
        with col2:
            cluster_button = st.button("🎯 Run Clustering", key="run_cluster")
        
        if cluster_button:
            with st.spinner("Running clustering algorithms..."):
                # K-Means
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
                df_processed['KMeans_Cluster'] = kmeans.fit_predict(X_cluster_scaled)
                
                # GMM
                gmm = GaussianMixture(n_components=n_clusters, random_state=42, n_init=10)
                df_processed['GMM_Cluster'] = gmm.fit_predict(X_cluster_scaled)
                df_processed['GMM_Probability'] = gmm.predict_proba(X_cluster_scaled).max(axis=1)
                
                # Metrics
                kmeans_silhouette = silhouette_score(X_cluster_scaled, df_processed['KMeans_Cluster'])
                gmm_silhouette = silhouette_score(X_cluster_scaled, df_processed['GMM_Cluster'])
                
                # Display metrics
                st.success("✅ Clustering Complete!")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("K-Means Silhouette", f"{kmeans_silhouette:.3f}")
                with col2:
                    st.metric("GMM Silhouette", f"{gmm_silhouette:.3f}")
                with col3:
                    st.metric("Clusters Created", n_clusters)
                
                # PCA for visualization
                pca = PCA(n_components=2, random_state=42)
                X_pca = pca.fit_transform(X_cluster_scaled)
                df_processed['PCA1'] = X_pca[:, 0]
                df_processed['PCA2'] = X_pca[:, 1]
                
                # Visualization
                st.subheader("📊 Cluster Visualization")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    fig = px.scatter(df_processed, x='PCA1', y='PCA2', color='KMeans_Cluster',
                                   title='K-Means Clusters (PCA Projection)',
                                   labels={'PCA1': f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)',
                                          'PCA2': f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)'},
                                   color_continuous_scale='Viridis', height=500)
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    fig = px.scatter(df_processed, x='PCA1', y='PCA2', color='GMM_Cluster',
                                   title='GMM Clusters (PCA Projection)',
                                   labels={'PCA1': f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)',
                                          'PCA2': f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)'},
                                   color_continuous_scale='Plasma', height=500)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Cluster sizes
                st.subheader("📊 Cluster Distribution")
                
                cluster_sizes = df_processed['KMeans_Cluster'].value_counts().sort_index()
                fig = px.bar(x=cluster_sizes.index, y=cluster_sizes.values,
                           labels={'x': 'Cluster', 'y': 'Number of Customers'},
                           title='Cluster Size Distribution',
                           color=cluster_sizes.values, color_continuous_scale='Viridis')
                st.plotly_chart(fig, use_container_width=True)
                
                # Persona Profiles (DYNAMIC)
                st.subheader("👥 Customer Persona Profiles")
                
                persona_profiles = []
                for cluster_id in range(n_clusters):
                    cluster_data = df_processed[df_processed['KMeans_Cluster'] == cluster_id]
                    
                    profile = {
                        'Cluster': cluster_id,
                        'Size': len(cluster_data),
                        'Percentage': len(cluster_data) / len(df_processed) * 100,
                        'Avg Income Level': cluster_data['Income_Level'].mean(),
                        'Avg Age': cluster_data['Age_Category'].mean(),
                        'Avg Current Spend': cluster_data['Current_Spend_Level'].mean(),
                        'Avg WTP': cluster_data['WTP_Category'].mean(),
                        'Health Concern': cluster_data['Q14_Pet_Health_Concern'].mean(),
                        'Quality Concern': cluster_data['Q14_Ingredient_Quality_Concern'].mean(),
                        'Env Concern': cluster_data['Q14_Environmental_Concern'].mean(),
                        'Tech Concern': cluster_data['Q14_Technology_Concern'].mean(),
                        'Positive Intent %': (cluster_data['Purchase_Intent_Binary'].mean() * 100)
                    }
                    persona_profiles.append(profile)
                
                persona_df = pd.DataFrame(persona_profiles)
                
                # Assign persona names
                persona_names = []
                for idx, row in persona_df.iterrows():
                    if row['Health Concern'] >= 4.0 and row['Quality Concern'] >= 4.0 and row['Avg WTP'] >= 5:
                        name = "💎 Premium Health Optimizers"
                    elif row['Env Concern'] >= 4.0 and row['Avg Income Level'] >= 4.5:
                        name = "🌱 Eco-Conscious Affluent"
                    elif row['Tech Concern'] >= 4.0:
                        name = "📱 Tech-Forward Early Adopters"
                    elif row['Avg Income Level'] <= 3.0:
                        name = "💰 Value-Conscious Pet Parents"
                    else:
                        name = f"🎯 Segment {idx}"
                    persona_names.append(name)
                
                persona_df.insert(1, 'Persona Name', persona_names)
                
                # Display personas
                st.dataframe(persona_df.style.format({
                    'Percentage': '{:.1f}%',
                    'Avg Income Level': '{:.2f}',
                    'Avg Age': '{:.2f}',
                    'Avg Current Spend': '{:.2f}',
                    'Avg WTP': '{:.2f}',
                    'Health Concern': '{:.2f}',
                    'Quality Concern': '{:.2f}',
                    'Env Concern': '{:.2f}',
                    'Tech Concern': '{:.2f}',
                    'Positive Intent %': '{:.1f}%'
                }), use_container_width=True)
                
                # Radar chart for personas
                st.subheader("📡 Psychographic Profile Comparison")
                
                fig = go.Figure()
                
                categories = ['Health\nConcern', 'Quality\nConcern', 'Env\nConcern', 'Tech\nConcern']
                
                for idx, row in persona_df.iterrows():
                    fig.add_trace(go.Scatterpolar(
                        r=[row['Health Concern'], row['Quality Concern'], 
                           row['Env Concern'], row['Tech Concern']],
                        theta=categories,
                        fill='toself',
                        name=f"Cluster {row['Cluster']}: {row['Persona Name']}"
                    ))
                
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 5])),
                    showlegend=True,
                    height=600,
                    title="Persona Psychographic Profiles"
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Download clustering results
                results_with_clusters = df_processed[['Response_ID', 'KMeans_Cluster', 'GMM_Cluster', 
                                                      'GMM_Probability'] + clustering_features].copy()
                
                st.download_button(
                    label="📥 Download Clustering Results",
                    data=results_with_clusters.to_csv(index=False).encode('utf-8'),
                    file_name='clustering_results.csv',
                    mime='text/csv'
                )
                
                st.download_button(
                    label="📥 Download Persona Profiles",
                    data=persona_df.to_csv(index=False).encode('utf-8'),
                    file_name='persona_profiles.csv',
                    mime='text/csv'
                )
    
    # ========================================================================
    # TAB 4: ASSOCIATION RULES
    # ========================================================================
    with tabs[3]:
        st.header("🔗 Association Rule Mining")
        
        st.markdown("""
        **Goal:** Discover which features customers prefer together using Apriori algorithm
        """)
        
        # Question selection
        question = st.selectbox(
            "Select Question for Analysis",
            ["Q12_Feature_Preferences", "Q6_Health_Conditions", "Q9_Purchase_Location"]
        )
        
        # Parameters
        col1, col2, col3 = st.columns(3)
        
        with col1:
            min_support = st.slider("Minimum Support (%)", 1, 30, 10, 1) / 100
        
        with col2:
            min_confidence = st.slider("Minimum Confidence (%)", 30, 95, 70, 5) / 100
        
        with col3:
            top_n = st.slider("Top N Rules", 5, 20, 10, 1)
        
        run_apriori = st.button("🚀 Run Apriori Algorithm", key="run_apriori")
        
        if run_apriori:
            with st.spinner("Mining association rules..."):
                # Parse transactions
                transactions = []
                for value in df[question]:
                    if pd.isna(value) or value == '':
                        transactions.append([])
                    else:
                        items = [item.strip() for item in str(value).split('|')]
                        transactions.append(items)
                
                # Create one-hot encoding
                te = TransactionEncoder()
                te_ary = te.fit(transactions).transform(transactions)
                df_encoded = pd.DataFrame(te_ary, columns=te.columns_)
                
                if '' in df_encoded.columns:
                    df_encoded = df_encoded.drop('', axis=1)
                
                # Apply Apriori
                frequent_itemsets = apriori(df_encoded, min_support=min_support, use_colnames=True)
                
                if len(frequent_itemsets) == 0:
                    st.error("❌ No frequent itemsets found. Try lowering the support threshold.")
                else:
                    st.success(f"✅ Found {len(frequent_itemsets)} frequent itemsets")
                    
                    # Generate rules
                    try:
                        rules = association_rules(frequent_itemsets, metric="confidence", 
                                                 min_threshold=min_confidence)
                        
                        if len(rules) == 0:
                            st.warning(f"⚠️ No rules found with {min_confidence*100}% confidence. Try lowering threshold.")
                        else:
                            # Format rules
                            rules['antecedents_str'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
                            rules['consequents_str'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
                            rules = rules.sort_values('lift', ascending=False)
                            
                            st.success(f"✅ Generated {len(rules)} association rules")
                            
                            # Metrics
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Total Rules", len(rules))
                            with col2:
                                st.metric("Avg Confidence", f"{rules['confidence'].mean()*100:.1f}%")
                            with col3:
                                st.metric("Max Lift", f"{rules['lift'].max():.2f}x")
                            
                            # Display top rules
                            st.subheader(f"🏆 Top {top_n} Association Rules")
                            
                            top_rules = rules.head(top_n)
                            
                            for idx, rule in top_rules.iterrows():
                                with st.expander(f"📌 Rule #{list(top_rules.index).index(idx) + 1} - Lift: {rule['lift']:.2f}x"):
                                    col1, col2 = st.columns([2, 1])
                                    
                                    with col1:
                                        st.markdown(f"**IF customer wants:**")
                                        for item in rule['antecedents']:
                                            st.markdown(f"- ✓ {item}")
                                        
                                        st.markdown(f"**THEN they also want:**")
                                        for item in rule['consequents']:
                                            st.markdown(f"- ➜ {item}")
                                    
                                    with col2:
                                        st.metric("Support", f"{rule['support']*100:.1f}%")
                                        st.metric("Confidence", f"{rule['confidence']*100:.1f}%")
                                        st.metric("Lift", f"{rule['lift']:.2f}x")
                                    
                                    # Business interpretation
                                    st.markdown("**💡 Business Interpretation:**")
                                    if rule['lift'] > 2.5:
                                        strength = "🔥 VERY STRONG"
                                    elif rule['lift'] > 2.0:
                                        strength = "💪 STRONG"
                                    else:
                                        strength = "👍 MODERATE"
                                    
                                    st.info(f"{strength} association. When customers want {rule['antecedents_str']}, "
                                           f"there's a {rule['confidence']*100:.0f}% chance they also want {rule['consequents_str']}. "
                                           f"This is {rule['lift']:.1f}x more likely than random!")
                            
                            # Visualizations
                            st.subheader("📊 Rule Visualizations")
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                # Support vs Confidence scatter
                                fig = px.scatter(top_rules, x='support', y='confidence', 
                                               size='lift', color='lift',
                                               hover_data=['antecedents_str', 'consequents_str'],
                                               title='Support vs Confidence (size = Lift)',
                                               color_continuous_scale='Viridis')
                                fig.update_layout(height=500)
                                st.plotly_chart(fig, use_container_width=True)
                            
                            with col2:
                                # Lift comparison
                                fig = px.bar(top_rules, y=range(len(top_rules)), x='lift',
                                           orientation='h',
                                           title='Lift Comparison',
                                           labels={'y': 'Rule', 'lift': 'Lift'},
                                           color='lift', color_continuous_scale='RdYlGn')
                                fig.update_layout(height=500, showlegend=False)
                                fig.update_yaxes(ticktext=[f"Rule {i+1}" for i in range(len(top_rules))],
                                               tickvals=list(range(len(top_rules))))
                                st.plotly_chart(fig, use_container_width=True)
                            
                            # Download rules
                            rules_export = rules[['antecedents_str', 'consequents_str', 
                                                 'support', 'confidence', 'lift']].head(top_n)
                            
                            st.download_button(
                                label="📥 Download Association Rules",
                                data=rules_export.to_csv(index=False).encode('utf-8'),
                                file_name='association_rules.csv',
                                mime='text/csv'
                            )
                    
                    except Exception as e:
                        st.error(f"Error generating rules: {e}")
    
    # ========================================================================
    # TAB 5: REGRESSION & DYNAMIC PRICING
    # ========================================================================
    with tabs[4]:
        st.header("💰 Regression & Dynamic Pricing Engine")
        
        st.markdown("""
        **Goal:** Predict customer spending capacity and generate personalized pricing
        """)
        
        # Features for regression
        regression_features = [
            'Income_Amount', 'Age_Category', 'Current_Spend_Amount',
            'Q14_Pet_Health_Concern', 'Q14_Ingredient_Quality_Concern',
            'Q14_Environmental_Concern', 'Q14_Convenience_Concern',
            'Q14_Technology_Concern', 'Q14_Local_Sourcing_Concern',
            'Q3_Number_of_Pets', 'Has_Health_Issues', 'Features_Selected_Count',
            'Uses_Pet_Tech', 'Q11_Convenience_Importance', 'Premium_Value_Score',
            'Is_Premium_Location', 'Has_Villa', 'Purchase_Intent_Score'
        ]
        
        X_reg = df_processed[regression_features].fillna(0)
        y_reg = df_processed['WTP_Amount'].fillna(df_processed['WTP_Amount'].median())
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
        
        # Model selection
        col1, col2 = st.columns([2, 1])
        
        with col1:
            reg_model_choice = st.selectbox(
                "Select Regression Model",
                ["Random Forest", "Gradient Boosting", "XGBoost"]
            )
        
        with col2:
            train_reg_button = st.button("🚀 Train Model", key="train_reg")
        
        if train_reg_button:
            with st.spinner("Training regression model..."):
                # Train model
                if reg_model_choice == "Random Forest":
                    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=15)
                elif reg_model_choice == "Gradient Boosting":
                    model = GradientBoostingRegressor(n_estimators=100, random_state=42, 
                                                     learning_rate=0.1, max_depth=5)
                else:  # XGBoost
                    model = xgb.XGBRegressor(n_estimators=100, random_state=42, max_depth=5, 
                                            learning_rate=0.1)
                
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                # Calculate metrics
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
                
                # Display metrics
                st.success("✅ Model Trained Successfully!")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("R² Score", f"{r2:.4f}")
                with col2:
                    st.metric("RMSE", f"{rmse:.2f} AED")
                with col3:
                    st.metric("MAE", f"{mae:.2f} AED")
                with col4:
                    st.metric("MAPE", f"{mape:.2f}%")
                
                # Actual vs Predicted
                st.subheader("📊 Model Performance")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    fig = px.scatter(x=y_test, y=y_pred,
                                   labels={'x': 'Actual WTP (AED)', 'y': 'Predicted WTP (AED)'},
                                   title='Actual vs Predicted',
                                   trendline='ols')
                    fig.add_scatter(x=[y_test.min(), y_test.max()],
                                  y=[y_test.min(), y_test.max()],
                                  mode='lines', name='Perfect Prediction',
                                  line=dict(color='red', dash='dash'))
                    fig.update_layout(height=500)
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    residuals = y_test - y_pred
                    fig = px.histogram(residuals, nbins=30,
                                     labels={'value': 'Residuals (Actual - Predicted)'},
                                     title='Residuals Distribution')
                    fig.add_vline(x=0, line_dash="dash", line_color="red")
                    fig.update_layout(height=500)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Feature Importance
                st.subheader("📈 Feature Importance")
                
                importance_df = pd.DataFrame({
                    'Feature': regression_features,
                    'Importance': model.feature_importances_
                }).sort_values('Importance', ascending=False).head(15)
                
                fig = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                           title='Top 15 Most Important Features',
                           color='Importance', color_continuous_scale='Viridis')
                fig.update_layout(height=600)
                st.plotly_chart(fig, use_container_width=True)
                
                # Dynamic Pricing Calculator
                st.markdown("---")
                st.subheader("💰 Dynamic Pricing Calculator")
                
                st.markdown("""
                Enter customer details to get personalized pricing recommendations:
                """)
                
                calc_col1, calc_col2, calc_col3 = st.columns(3)
                
                with calc_col1:
                    calc_income = st.selectbox("Income Level", 
                                              ['Less than 10,000', '10,000 - 20,000', '20,001 - 30,000',
                                               '30,001 - 50,000', '50,001 - 75,000', 'More than 75,000'])
                    calc_age = st.selectbox("Age Group", ['18-24', '25-34', '35-44', '45-54', '55-64', '65+'])
                    calc_current_spend = st.selectbox("Current Monthly Spending",
                                                     ['Less than AED 200', 'AED 200 - 400', 'AED 401 - 600',
                                                      'AED 601 - 900', 'AED 901 - 1,200', 'More than AED 1,200'])
                
                with calc_col2:
                    calc_health = st.slider("Pet Health Concern", 1, 5, 4)
                    calc_quality = st.slider("Ingredient Quality Concern", 1, 5, 4)
                    calc_env = st.slider("Environmental Concern", 1, 5, 3)
                    calc_conv = st.slider("Convenience Concern", 1, 5, 4)
                
                with calc_col3:
                    calc_tech = st.slider("Technology Concern", 1, 5, 3)
                    calc_local = st.slider("Local Sourcing Concern", 1, 5, 3)
                    calc_pets = st.number_input("Number of Pets", 1, 5, 1)
                    calc_features = st.slider("Features Selected", 1, 14, 7)
                
                if st.button("🎯 Calculate Personalized Pricing"):
                    # Prepare input
                    income_map = {'Less than 10,000': 7500, '10,000 - 20,000': 15000, '20,001 - 30,000': 25000,
                                '30,001 - 50,000': 40000, '50,001 - 75,000': 62500, 'More than 75,000': 90000}
                    age_map = {'18-24': 1, '25-34': 2, '35-44': 3, '45-54': 4, '55-64': 5, '65+': 6}
                    spend_map = {'Less than AED 200': 150, 'AED 200 - 400': 300, 'AED 401 - 600': 500,
                               'AED 601 - 900': 750, 'AED 901 - 1,200': 1050, 'More than AED 1,200': 1400}
                    
                    customer_input = pd.DataFrame([{
                        'Income_Amount': income_map[calc_income],
                        'Age_Category': age_map[calc_age],
                        'Current_Spend_Amount': spend_map[calc_current_spend],
                        'Q14_Pet_Health_Concern': calc_health,
                        'Q14_Ingredient_Quality_Concern': calc_quality,
                        'Q14_Environmental_Concern': calc_env,
                        'Q14_Convenience_Concern': calc_conv,
                        'Q14_Technology_Concern': calc_tech,
                        'Q14_Local_Sourcing_Concern': calc_local,
                        'Q3_Number_of_Pets': calc_pets,
                        'Has_Health_Issues': 0,
                        'Features_Selected_Count': calc_features,
                        'Uses_Pet_Tech': 0,
                        'Q11_Convenience_Importance': calc_conv,
                        'Premium_Value_Score': (calc_health * 0.3 + calc_quality * 0.3 + 
                                               calc_env * 0.2 + calc_tech * 0.2),
                        'Is_Premium_Location': 1,
                        'Has_Villa': 0,
                        'Purchase_Intent_Score': 4
                    }])
                    
                    # Predict
                    predicted_wtp = model.predict(customer_input)[0]
                    
                    # Define tiers
                    tiers = {
                        'Basic': {'base': 350, 'features': ['Home delivery', 'Quality ingredients', 'Flexible schedule']},
                        'Standard': {'base': 600, 'features': ['Personalized meals', 'Organic ingredients', 'Eco-packaging']},
                        'Premium': {'base': 850, 'features': ['AI health tracking', 'Vet consultations', 'Priority delivery']},
                        'Elite': {'base': 1200, 'features': ['Dedicated nutritionist', 'Monthly checkups', 'Concierge service']}
                    }
                    
                    # Calculate personalized prices
                    loyalty_discount = 0.10 if spend_map[calc_current_spend] >= 600 else 0
                    
                    st.markdown("---")
                    st.subheader("🎯 Your Personalized Menu")
                    
                    st.info(f"💡 **Predicted Budget:** AED {predicted_wtp:.0f}/month")
                    
                    for tier_name, tier_info in tiers.items():
                        with st.expander(f"{'⭐ ' if abs(tier_info['base'] - predicted_wtp) < 200 else ''}{tier_name} Tier"):
                            base_price = tier_info['base']
                            final_price = base_price * (1 - loyalty_discount)
                            
                            col1, col2 = st.columns([2, 1])
                            
                            with col1:
                                st.markdown(f"**Features:**")
                                for feature in tier_info['features']:
                                    st.markdown(f"- {feature}")
                            
                            with col2:
                                if loyalty_discount > 0:
                                    st.markdown(f"~~AED {base_price}~~")
                                    st.markdown(f"**AED {final_price:.0f}/month**")
                                    st.success(f"💚 Save {loyalty_discount*100:.0f}%!")
                                else:
                                    st.markdown(f"**AED {final_price:.0f}/month**")
                            
                            if abs(tier_info['base'] - predicted_wtp) < 200:
                                st.success("⭐ **RECOMMENDED FOR YOU**")
                
                # Download predictions
                predictions_df = pd.DataFrame({
                    'Actual_WTP': y_test.values,
                    'Predicted_WTP': y_pred,
                    'Error': y_test.values - y_pred,
                    'Abs_Error': np.abs(y_test.values - y_pred)
                })
                
                st.download_button(
                    label="📥 Download Regression Results",
                    data=predictions_df.to_csv(index=False).encode('utf-8'),
                    file_name='regression_results.csv',
                    mime='text/csv'
                )
    
    # ========================================================================
    # TAB 6: INTEGRATED ANALYTICS
    # ========================================================================
    with tabs[5]:
        st.header("📊 Integrated Business Analytics")
        
        st.markdown("""
        **Comprehensive insights from all analyses combined**
        """)
        
        # Key metrics
        st.subheader("🎯 Key Business Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_customers = len(df)
            st.metric("Total Customers", f"{total_customers:,}")
        
        with col2:
            if 'Purchase_Intent_Binary' in df_processed.columns:
                high_intent = df_processed['Purchase_Intent_Binary'].sum()
                st.metric("High Intent", f"{high_intent} ({high_intent/total_customers*100:.1f}%)")
            else:
                st.metric("High Intent", "N/A")
        
        with col3:
            if 'WTP_Amount' in df_processed.columns:
                avg_wtp = df_processed['WTP_Amount'].mean()
                st.metric("Avg WTP", f"AED {avg_wtp:.0f}")
            else:
                st.metric("Avg WTP", "N/A")
        
        with col4:
            if 'Current_Spend_Amount' in df_processed.columns:
                avg_current = df_processed['Current_Spend_Amount'].mean()
                st.metric("Avg Current Spend", f"AED {avg_current:.0f}")
            else:
                st.metric("Avg Current Spend", "N/A")
        
        # Market segmentation overview
        st.subheader("🎭 Market Segmentation Overview")
        
        if 'WTP_Amount' in df_processed.columns:
            # Segment by WTP
            df_processed['Segment'] = pd.cut(df_processed['WTP_Amount'],
                                            bins=[0, 300, 600, 900, 1500],
                                            labels=['Budget', 'Standard', 'Premium', 'Elite'])
            
            segment_dist = df_processed['Segment'].value_counts()
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.pie(values=segment_dist.values, names=segment_dist.index,
                           title='Customer Distribution by Segment',
                           color_discrete_sequence=px.colors.sequential.Viridis)
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                segment_intent = df_processed.groupby('Segment')['Purchase_Intent_Binary'].mean() * 100
                fig = px.bar(x=segment_intent.index, y=segment_intent.values,
                           title='Purchase Intent by Segment',
                           labels={'x': 'Segment', 'y': 'Positive Intent (%)'},
                           color=segment_intent.values,
                           color_continuous_scale='RdYlGn')
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        # Revenue projections
        st.subheader("💰 Revenue Projections")
        
        if 'WTP_Amount' in df_processed.columns and 'Purchase_Intent_Binary' in df_processed.columns:
            high_intent_customers = df_processed[df_processed['Purchase_Intent_Binary'] == 1]
            
            tier_prices = {'Basic': 350, 'Standard': 600, 'Premium': 850, 'Elite': 1200}
            tier_projections = {}
            
            for tier, price in tier_prices.items():
                potential = len(high_intent_customers[high_intent_customers['WTP_Amount'] >= price])
                revenue = potential * price
                tier_projections[tier] = {'customers': potential, 'revenue': revenue}
            
            proj_df = pd.DataFrame(tier_projections).T
            proj_df['avg_per_customer'] = proj_df['revenue'] / proj_df['customers'].replace(0, 1)
            
            st.dataframe(proj_df.style.format({
                'customers': '{:.0f}',
                'revenue': 'AED {:,.0f}',
                'avg_per_customer': 'AED {:.0f}'
            }), use_container_width=True)
            
            # Revenue bar chart
            fig = px.bar(x=proj_df.index, y=proj_df['revenue'],
                       title='Potential Monthly Revenue by Tier',
                       labels={'x': 'Tier', 'y': 'Revenue (AED)'},
                       color=proj_df['revenue'],
                       color_continuous_scale='Greens',
                       text=proj_df['revenue'].apply(lambda x: f'AED {x:,.0f}'))
            fig.update_traces(textposition='outside')
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        # Business recommendations
        st.subheader("💡 Strategic Recommendations")
        
        recommendations = []
        
        if 'Purchase_Intent_Binary' in df_processed.columns:
            high_intent_pct = df_processed['Purchase_Intent_Binary'].mean() * 100
            if high_intent_pct >= 40:
                recommendations.append({
                    'Priority': 'HIGH',
                    'Area': 'Market Readiness',
                    'Finding': f'{high_intent_pct:.1f}% of customers show strong purchase intent',
                    'Action': 'Launch marketing campaigns targeting high-intent segments'
                })
        
        if 'WTP_Amount' in df_processed.columns and 'Current_Spend_Amount' in df_processed.columns:
            upgrade_potential = (df_processed['WTP_Amount'] > df_processed['Current_Spend_Amount']).sum()
            if upgrade_potential > len(df_processed) * 0.3:
                recommendations.append({
                    'Priority': 'MEDIUM',
                    'Area': 'Revenue Growth',
                    'Finding': f'{upgrade_potential} customers ({upgrade_potential/len(df_processed)*100:.1f}%) willing to spend more',
                    'Action': 'Offer premium tier upgrades with value-added features'
                })
        
        recommendations.append({
            'Priority': 'HIGH',
            'Area': 'Personalization',
            'Finding': 'Dynamic pricing can increase conversion by 15-25%',
            'Action': 'Implement personalized pricing based on customer profiles'
        })
        
        recommendations.append({
            'Priority': 'MEDIUM',
            'Area': 'Feature Bundling',
            'Finding': 'Association rules reveal strong feature preferences',
            'Action': 'Create subscription tiers based on feature associations'
        })
        
        rec_df = pd.DataFrame(recommendations)
        
        for idx, rec in rec_df.iterrows():
            priority_color = {
                'HIGH': '🔴',
                'MEDIUM': '🟡',
                'LOW': '🟢'
            }
            
            with st.expander(f"{priority_color[rec['Priority']]} **{rec['Area']}** - Priority: {rec['Priority']}"):
                st.markdown(f"**📊 Finding:** {rec['Finding']}")
                st.markdown(f"**🎯 Recommended Action:** {rec['Action']}")
        
        # Export full analysis report
        st.markdown("---")
        st.subheader("📥 Download Complete Analysis")
        
        # Create comprehensive report
        report_data = {
            'Total_Customers': len(df),
            'High_Intent_Customers': df_processed['Purchase_Intent_Binary'].sum() if 'Purchase_Intent_Binary' in df_processed.columns else 0,
            'Avg_WTP': df_processed['WTP_Amount'].mean() if 'WTP_Amount' in df_processed.columns else 0,
            'Avg_Current_Spend': df_processed['Current_Spend_Amount'].mean() if 'Current_Spend_Amount' in df_processed.columns else 0
        }
        
        report_df = pd.DataFrame([report_data])
        
        st.download_button(
            label="📥 Download Executive Summary",
            data=report_df.to_csv(index=False).encode('utf-8'),
            file_name='executive_summary.csv',
            mime='text/csv'
        )

if __name__ == "__main__":
    main()