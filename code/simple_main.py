"""
Simplified Production-Ready Dubai AI Property Investment Advisor
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
import os
from pathlib import Path

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))
from dynamic_ml_engine import DynamicMLEngine

# Page configuration
st.set_page_config(
    page_title="Dubai AI Property Advisor",
    page_icon="🏢",
    layout="wide"
)

# Complete Light Theme
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* Global Light Theme Styling */
.stApp {
    background: #f8f9fa;
    font-family: 'Inter', sans-serif;
}

.main .block-container {
    background: #ffffff;
    border-radius: 16px;
    padding: 2rem;
    margin-top: 1rem;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
    border: 1px solid #e9ecef;
}

/* Streamlit Component Overrides */
.stApp > header {
    background: transparent;
}

.stApp .main {
    background: #f8f9fa;
}

/* Sidebar Complete Light Theme */
.css-1d391kg, .css-1lcbmhc, .css-1outpf7, section[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 2px solid #e9ecef !important;
}

/* All Input Fields Light Theme */
.stSelectbox > div > div, .stMultiSelect > div > div, .stTextInput > div > div > input {
    background: #ffffff !important;
    border: 2px solid #e9ecef !important;
    border-radius: 8px !important;
    color: #495057 !important;
}

.stSelectbox > div > div:focus-within, .stMultiSelect > div > div:focus-within {
    border-color: #3498db !important;
    box-shadow: 0 0 10px rgba(52, 152, 219, 0.1) !important;
}

/* Slider Light Theme */
.stSlider > div > div > div > div {
    background: #3498db !important;
}

.stSlider > div > div > div {
    background: #e9ecef !important;
}

/* Plotly Chart Container Light Theme */
.js-plotly-plot {
    background: #ffffff !important;
    border-radius: 12px !important;
    border: 1px solid #e9ecef !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04) !important;
}

/* Map Light Theme */
.stDeckGlJsonChart, .stMap {
    background: #ffffff !important;
    border-radius: 12px !important;
    border: 1px solid #e9ecef !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04) !important;
}

/* Main Title */
.main-title {
    font-size: 3.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, #2c3e50 0%, #3498db 50%, #9b59b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 1rem;
    letter-spacing: -1px;
    line-height: 1.2;
}

/* Metric Cards */
.metric-card {
    background: #ffffff;
    border: 2px solid #f8f9fa;
    padding: 2rem 1.5rem;
    border-radius: 16px;
    text-align: center;
    margin: 1rem 0;
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.06);
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}

.metric-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, #3498db 0%, #9b59b6 100%);
}

.metric-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 15px 40px rgba(0, 0, 0, 0.1);
    border-color: #e3f2fd;
}

.metric-card h3 {
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0;
    color: #2c3e50;
}

.metric-card p {
    font-size: 0.85rem;
    font-weight: 600;
    color: #7f8c8d;
    margin: 0.5rem 0 0 0;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* Property Cards */
.property-card {
    background: #ffffff;
    border: 2px solid #f1f3f4;
    border-radius: 20px;
    padding: 2rem;
    margin: 1.5rem 0;
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.06);
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}

.property-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, #3498db 0%, #9b59b6 100%);
}

.property-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 15px 40px rgba(0, 0, 0, 0.1);
    border-color: #e3f2fd;
}

.property-card h3 {
    font-size: 1.4rem;
    font-weight: 700;
    color: #2c3e50;
    margin-bottom: 1.5rem;
}

.property-card p {
    font-size: 0.95rem;
    color: #34495e;
    margin: 0.5rem 0;
    font-weight: 500;
}

/* Score Styling */
.score-excellent { 
    color: #27ae60;
    font-weight: 800;
    font-size: 1.6rem;
}

.score-good { 
    color: #3498db;
    font-weight: 800;
    font-size: 1.6rem;
}

.score-fair { 
    color: #f39c12;
    font-weight: 800;
    font-size: 1.6rem;
}

.score-poor { 
    color: #e74c3c;
    font-weight: 800;
    font-size: 1.6rem;
}

/* Sidebar Styling */
.css-1d391kg {
    background: #ffffff;
    border-radius: 16px;
    margin: 1rem;
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.06);
    border: 1px solid #f1f3f4;
}

/* Button Styling */
.stButton > button {
    background: linear-gradient(135deg, #3498db 0%, #9b59b6 100%);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.8rem 2rem;
    font-weight: 600;
    font-size: 0.95rem;
    transition: all 0.3s ease;
    box-shadow: 0 6px 20px rgba(52, 152, 219, 0.25);
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 30px rgba(52, 152, 219, 0.35);
    background: linear-gradient(135deg, #2980b9 0%, #8e44ad 100%);
}

/* Tab Styling - Complete Light Theme */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px !important;
    background: #ffffff !important;
    padding: 8px !important;
    border-radius: 12px !important;
    border: 2px solid #e9ecef !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04) !important;
}

.stTabs [data-baseweb="tab"] {
    background: #f8f9fa !important;
    border-radius: 8px !important;
    color: #6c757d !important;
    font-weight: 600 !important;
    border: 1px solid #dee2e6 !important;
    padding: 12px 24px !important;
    transition: all 0.3s ease !important;
}

.stTabs [data-baseweb="tab"]:hover {
    background: #e9ecef !important;
    color: #495057 !important;
}

.stTabs [aria-selected="true"] {
    background: #3498db !important;
    color: white !important;
    box-shadow: 0 4px 12px rgba(52, 152, 219, 0.2) !important;
    border-color: #3498db !important;
}

/* Input Styling */
.stSelectbox > div > div {
    background: #ffffff;
    border: 2px solid #e9ecef;
    border-radius: 10px;
    transition: all 0.3s ease;
}

.stSelectbox > div > div:focus-within {
    border-color: #3498db;
    box-shadow: 0 0 15px rgba(52, 152, 219, 0.15);
}

.stSlider > div > div > div {
    background: linear-gradient(90deg, #3498db 0%, #9b59b6 100%);
}

/* Metric Value Styling */
.metric-value {
    font-size: 1.05rem;
    font-weight: 600;
    color: #2c3e50;
}

/* Alert Messages - Light Theme */
.stSuccess, [data-testid="stSuccess"] {
    background: #d4edda !important;
    border: 2px solid #c3e6cb !important;
    border-radius: 12px !important;
    color: #155724 !important;
    padding: 1rem !important;
}

.stInfo, [data-testid="stInfo"] {
    background: #d1ecf1 !important;
    border: 2px solid #bee5eb !important;
    border-radius: 12px !important;
    color: #0c5460 !important;
    padding: 1rem !important;
}

.stWarning, [data-testid="stWarning"] {
    background: #fff3cd !important;
    border: 2px solid #ffeaa7 !important;
    border-radius: 12px !important;
    color: #856404 !important;
    padding: 1rem !important;
}

.stError, [data-testid="stError"] {
    background: #f8d7da !important;
    border: 2px solid #f5c6cb !important;
    border-radius: 12px !important;
    color: #721c24 !important;
    padding: 1rem !important;
}

/* Additional Light Theme Components */
.stSpinner > div {
    border-color: #3498db !important;
}

.stProgress > div > div {
    background: #3498db !important;
}

[data-testid="metric-container"] {
    background: #ffffff !important;
    border: 1px solid #e9ecef !important;
    border-radius: 12px !important;
    padding: 1rem !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04) !important;
}

h1, h2, h3, h4, h5, h6 {
    color: #2c3e50 !important;
}

p, span, div {
    color: #495057 !important;
}

/* Header Enhancement */
.header-container {
    text-align: center;
    padding: 2.5rem 0;
    background: #ffffff;
    border-radius: 20px;
    margin-bottom: 2rem;
    border: 2px solid #f1f3f4;
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.06);
}

.subtitle {
    font-size: 1.3rem;
    font-weight: 600;
    color: #34495e;
    margin-bottom: 1rem;
}

.feature-line {
    font-size: 0.95rem;
    color: #7f8c8d;
    font-weight: 500;
    margin-bottom: 1.5rem;
}

.divider {
    height: 3px;
    width: 80px;
    background: linear-gradient(90deg, #3498db 0%, #9b59b6 100%);
    margin: 1.5rem auto;
    border-radius: 2px;
}

/* Animation Classes */
@keyframes fadeInUp {
    from {
        opacity: 0;
        transform: translateY(20px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.fade-in-up {
    animation: fadeInUp 0.5s ease-out;
}

/* Light Theme Specific */
.light-card {
    background: #ffffff;
    border: 2px solid #f8f9fa;
    border-radius: 16px;
    padding: 1.5rem;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.05);
    transition: all 0.3s ease;
}

.light-card:hover {
    border-color: #e3f2fd;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.08);
}

/* Responsive Design */
@media (max-width: 768px) {
    .main-title {
        font-size: 2.5rem;
    }
    
    .metric-card {
        padding: 1.5rem 1rem;
    }
    
    .property-card {
        padding: 1.5rem;
    }
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load the real estate data"""
    try:
        # Try processed data first
        processed_path = Path(__file__).parent / "data" / "processed" / "enhanced_dubai_properties.csv"
        if processed_path.exists():
            return pd.read_csv(processed_path)
        
        # Fallback to raw data
        raw_path = Path(__file__).parent / "data" / "raw" / "dubai_real_estate.csv"
        if raw_path.exists():
            df = pd.read_csv(raw_path)
            
            # Basic preprocessing
            df = df.rename(columns={
                'price': 'price_aed',
                'type': 'property_type', 
                'beds': 'bedrooms',
                'baths': 'bathrooms',
                'area_name': 'community',
                'Latitude': 'latitude',
                'Longitude': 'longitude'
            })
            
            # Clean data
            df = df.dropna(subset=['price_aed'])
            df = df[df['price_aed'] > 0]
            
            # Add area if missing
            if 'area_sqm' not in df.columns:
                df['area_sqm'] = df.get('total_building_area_sqft', 100) * 0.092903
            
            df = df[df['area_sqm'] > 0]
            
            # Add price per sqm
            df['price_per_sqm'] = df['price_aed'] / df['area_sqm']
            
            # Add estimated rental yield
            rental_yields = {'Studio': 0.08, 'Apartment': 0.07, 'Townhouse': 0.06, 'Villa': 0.05, 'Penthouse': 0.04}
            df['estimated_rental_yield'] = df['property_type'].map(rental_yields).fillna(0.06)
            
            return df
        
        return None
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

# Initialize ML Engine
@st.cache_resource
def get_ml_engine():
    """Get cached ML engine instance"""
    return DynamicMLEngine()

def calculate_investment_score(property_data, investor_profile):
    """Calculate investment score (fallback for non-ML mode)"""
    score = 50  # Base score
    
    # Budget alignment
    budget = investor_profile.get('budget', 5000000)
    price = property_data.get('price_aed', 0)
    
    if price <= budget * 0.8:
        score += 25
    elif price <= budget:
        score += 15
    else:
        score -= 25
    
    # Location premium
    premium_areas = ['Downtown Dubai', 'Dubai Marina', 'Business Bay', 'DIFC', 'Palm Jumeirah']
    community = str(property_data.get('community', ''))
    if any(area in community for area in premium_areas):
        score += 20
    
    # Property type preference (updated with all types from dataset)
    property_type = property_data.get('property_type', '')
    type_scores = {
        'Villa': 15, 
        'Penthouse': 12, 
        'Townhouse': 8, 
        'Apartment': 5, 
        'Hotel Apartment': 4,
        'Residential Plot': 10,
        'Residential Building': 6,
        'Villa Compound': 14,
        'Residential Floor': 3
    }
    for ptype, pscore in type_scores.items():
        if ptype.lower() in property_type.lower():
            score += pscore
            break
    
    # Size factor
    area = property_data.get('area_sqm', 0)
    if area > 200:
        score += 15
    elif area > 100:
        score += 8
    
    # Rental yield factor
    rental_yield = property_data.get('estimated_rental_yield', 0.06)
    if rental_yield > 0.07:
        score += 10
    elif rental_yield > 0.06:
        score += 5
    
    return max(0, min(100, score))

def get_score_class(score):
    """Get CSS class for score"""
    if score >= 80: return "score-excellent"
    elif score >= 65: return "score-good"
    elif score >= 50: return "score-fair"
    else: return "score-poor"

def get_score_gradient(score):
    """Get light theme gradient background for score"""
    if score >= 80: return "background: linear-gradient(135deg, #27ae60 0%, #2ecc71 100%); box-shadow: 0 8px 25px rgba(39, 174, 96, 0.2);"
    elif score >= 65: return "background: linear-gradient(135deg, #3498db 0%, #5dade2 100%); box-shadow: 0 8px 25px rgba(52, 152, 219, 0.2);"
    elif score >= 50: return "background: linear-gradient(135deg, #f39c12 0%, #f7dc6f 100%); box-shadow: 0 8px 25px rgba(243, 156, 18, 0.2);"
    else: return "background: linear-gradient(135deg, #e74c3c 0%, #ec7063 100%); box-shadow: 0 8px 25px rgba(231, 76, 60, 0.2);"

def display_property_card(property_data, score=None):
    """Display property card"""
    property_type = property_data.get('property_type', 'N/A')
    community = property_data.get('community', 'N/A')
    price = property_data.get('price_aed', 0)
    area = property_data.get('area_sqm', 0)
    bedrooms = property_data.get('bedrooms', 0)
    bathrooms = property_data.get('bathrooms', 0)
    price_per_sqm = price / area if area > 0 else 0
    rental_yield = property_data.get('estimated_rental_yield', 0.06)
    
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.markdown(f"""
        <div class="property-card fade-in-up">
            <h3>🏠 {property_type} • {community}</h3>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 2rem; margin: 1.5rem 0;">
                <div>
                    <p><strong>💰 Price:</strong> <span class="metric-value">{price:,.0f} AED</span></p>
                    <p><strong>📐 Area:</strong> <span class="metric-value">{area:.0f} sqm</span></p>
                    <p><strong>💎 Price/sqm:</strong> <span class="metric-value">{price_per_sqm:,.0f} AED</span></p>
                </div>
                <div>
                    <p><strong>🛏️ Bedrooms:</strong> <span class="metric-value">{bedrooms}</span></p>
                    <p><strong>🚿 Bathrooms:</strong> <span class="metric-value">{bathrooms}</span></p>
                    <p><strong>📊 Est. Yield:</strong> <span class="metric-value">{rental_yield*100:.1f}%</span></p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        annual_rent = price * rental_yield
        st.metric("📊 Annual Rent", f"{annual_rent:,.0f} AED")
        
        roi_5yr = ((price * 1.05**5 + annual_rent * 5) / price - 1) * 100
        st.metric("📈 5-Year ROI", f"{roi_5yr:.1f}%")
    
    with col3:
        if score is not None:
            score_class = get_score_class(score)
            score_gradient = get_score_gradient(score)
            score_gradient = get_score_gradient(score)
            st.markdown(f"""
            <div class="metric-card fade-in-up" style="{score_gradient} border: none;">
                <h2 style="color: white; font-size: 2.2rem; font-weight: 800; margin: 0;">{score:.0f}</h2>
                <p style="color: rgba(255,255,255,0.95); font-size: 0.8rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; margin: 0.5rem 0 0 0;">Investment Score</p>
            </div>
            """, unsafe_allow_html=True)

def main():
    """Main application"""
    
    # Initialize ML Engine
    ml_engine = get_ml_engine()
    
    # Professional Header
    st.markdown("""
    <div class="header-container fade-in-up">
        <h1 class="main-title">DUBAI PROPERTY ADVISOR</h1>
        <p class="subtitle">
            AI-Powered Real Estate Investment Intelligence Platform
        </p>
        <p class="feature-line">
            🤖 Machine Learning • 📊 Market Intelligence • 🎯 Personalized Recommendations • 🔍 Predictive Analytics
        </p>
        <div class="divider"></div>
        <p style="font-size: 0.9rem; color: #95A5A6; font-weight: 500; font-style: italic;">
            Powered by Advanced Ensemble Models & Real-Time Market Data
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    if df is None:
        st.error("❌ Could not load property data.")
        st.stop()
    
    # ML Model Status in sidebar
    with st.sidebar:
        st.markdown("---")
        st.subheader("🤖 ML Model Status")
        
        model_status = ml_engine.get_model_status()
        
        if model_status['price_model_loaded']:
            st.success("✅ Price Model: Loaded")
        else:
            st.error("❌ Price Model: Not Loaded")
        
        if model_status['classifier_loaded']:
            st.success("✅ Investment Classifier: Loaded")
        else:
            st.error("❌ Investment Classifier: Not Loaded")
        
        if model_status.get('last_training_time'):
            hours_ago = model_status.get('hours_since_training', 0)
            st.info(f"🕒 Last trained: {hours_ago:.1f}h ago")
        
        if model_status.get('performance'):
            perf = model_status['performance']
            st.metric("Price MAE", f"{perf.get('price_mae', 0):,.0f} AED")
            st.metric("Classification Acc", f"{perf.get('investment_accuracy', 0):.1%}")
        
        # Training controls
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🔄 Train Models", help="Train ML models with current data"):
                with st.spinner("Training models..."):
                    ml_engine.train_models(df, retrain=True)
                    st.rerun()
        
        with col2:
            use_ml = st.checkbox("🤖 Use ML", value=True, help="Use ML predictions vs rule-based scoring")
    
    # Light Theme Sidebar - Investor Profile
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 1.5rem 0; margin-bottom: 1.5rem; background: #f8f9fa; border-radius: 12px; border: 1px solid #e9ecef;">
            <h2 style="color: #2c3e50; font-weight: 700; margin: 0; font-size: 1.4rem;">👤 Investment Profile</h2>
            <p style="color: #6c757d; font-size: 0.85rem; margin: 0.5rem 0 0 0;">Customize your investment preferences</p>
        </div>
        """, unsafe_allow_html=True)
        
        budget = st.slider("💰 Budget (AED)", 500000, 20000000, 5000000, 250000)
        
        col1, col2 = st.columns(2)
        with col1:
            risk_tolerance = st.selectbox("⚖️ Risk Level", ["low", "medium", "high"], index=1)
        with col2:
            investment_horizon = st.slider("📅 Horizon (years)", 1, 20, 5)
        
        st.subheader("🎯 Preferences")
        
        investment_purpose = st.selectbox(
            "Investment Purpose",
            ["rental", "appreciation", "mixed"],
            help="Rental: Focus on rental income, Appreciation: Focus on capital gains"
        )
        
        property_types = st.multiselect("Property Types", 
            df['property_type'].unique() if 'property_type' in df.columns else [])
        
        communities = st.multiselect("Preferred Communities", 
            sorted(df['community'].unique()) if 'community' in df.columns else [])
        
        price_range = st.slider("Price Range (AED)", 
            int(df['price_aed'].min()), 
            min(budget * 2, int(df['price_aed'].max())), 
            (int(df['price_aed'].min()), budget))
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🎯 AI Recommendations", "📊 Market Analysis", "🗺️ Property Map", "🧮 ROI Calculator"])
    
    with tab1:
        st.header("🤖 AI-Powered Recommendations")
        
        # Apply filters
        filtered_df = df.copy()
        
        # Price filter
        filtered_df = filtered_df[
            (filtered_df['price_aed'] >= price_range[0]) & 
            (filtered_df['price_aed'] <= price_range[1])
        ]
        
        # Property type filter
        if property_types:
            filtered_df = filtered_df[filtered_df['property_type'].isin(property_types)]
        
        # Community filter
        if communities:
            filtered_df = filtered_df[filtered_df['community'].isin(communities)]
        
        st.info(f"📋 Found {len(filtered_df)} properties matching your criteria")
        
        if len(filtered_df) > 0:
            if st.button("🚀 Generate AI Recommendations", type="primary", use_container_width=True):
                with st.spinner("🤖 AI analyzing properties..."):
                    
                    investor_profile = {
                        'budget': budget,
                        'risk_tolerance': risk_tolerance,
                        'investment_purpose': investment_purpose,
                        'investment_horizon': investment_horizon
                    }
                    
                    if use_ml and ml_engine.price_model is not None:
                        # Use ML-based recommendations
                        st.info("🤖 Using Machine Learning predictions...")
                        
                        # Train models if needed
                        if ml_engine.price_model is None:
                            ml_engine.train_models(df)
                        
                        # Get ML recommendations
                        recommendations = ml_engine.generate_ml_recommendations(
                            filtered_df, investor_profile, top_n=10
                        )
                        
                        st.success(f"✨ Top {len(recommendations)} ML-Powered Recommendations")
                        
                        for i, rec in enumerate(recommendations, 1):
                            st.subheader(f"🏆 ML Recommendation #{i}")
                            
                            property_dict = rec['property']
                            ml_score = rec['ml_score']
                            predicted_price = rec['predicted_price']
                            actual_price = rec['actual_price']
                            investment_class = rec['investment_class']
                            is_undervalued = rec['is_undervalued']
                            
                            # Display property with ML insights
                            col1, col2 = st.columns([3, 1])
                            
                            with col1:
                                display_property_card(property_dict, ml_score)
                            
                            with col2:
                                st.markdown("### 🤖 ML Insights")
                                st.metric("Predicted Price", f"{predicted_price:,.0f} AED")
                                st.metric("Actual Price", f"{actual_price:,.0f} AED")
                                
                                price_diff = predicted_price - actual_price
                                price_diff_pct = (price_diff / actual_price) * 100 if actual_price > 0 else 0
                                
                                if price_diff > 0:
                                    st.success(f"💰 Undervalued by {price_diff_pct:.1f}%")
                                else:
                                    st.warning(f"📈 Overvalued by {abs(price_diff_pct):.1f}%")
                                
                                # Investment class badge
                                class_colors = {
                                    'Excellent': '🟢',
                                    'Good': '🔵', 
                                    'Average': '🟡',
                                    'Poor': '🔴'
                                }
                                st.markdown(f"**Investment Class:** {class_colors.get(investment_class, '⚪')} {investment_class}")
                            
                            # ML-based recommendation explanation
                            if ml_score >= 80:
                                if is_undervalued:
                                    st.success("🌟 ML RECOMMENDATION: Excellent opportunity! Property is undervalued by ML model with strong investment fundamentals.")
                                else:
                                    st.success("🌟 ML RECOMMENDATION: Excellent investment opportunity with strong ML-predicted performance.")
                            elif ml_score >= 65:
                                st.info("👍 ML RECOMMENDATION: Good investment potential according to ML analysis.")
                            elif ml_score >= 50:
                                st.warning("⚠️ ML RECOMMENDATION: Moderate opportunity - ML model suggests careful consideration.")
                            else:
                                st.error("❌ ML RECOMMENDATION: High risk according to ML analysis - not recommended for your profile.")
                            
                            st.divider()
                    
                    else:
                        # Use rule-based recommendations
                        st.info("📊 Using rule-based scoring (ML models not available)...")
                        
                        # Calculate scores for all properties
                        scores = []
                        for _, row in filtered_df.iterrows():
                            score = calculate_investment_score(row.to_dict(), investor_profile)
                            scores.append(score)
                        
                        filtered_df['ai_score'] = scores
                        
                        # Sort by score and get top recommendations
                        top_recommendations = filtered_df.nlargest(10, 'ai_score')
                        
                        st.success(f"✨ Top {len(top_recommendations)} Rule-Based Recommendations")
                        
                        for i, (_, row) in enumerate(top_recommendations.iterrows(), 1):
                            st.subheader(f"🏆 Recommendation #{i}")
                            
                            property_dict = row.to_dict()
                            score = row['ai_score']
                            
                            display_property_card(property_dict, score)
                            
                            # Recommendation explanation
                            if score >= 80:
                                st.success("🌟 Excellent investment opportunity! High potential returns with good location and features.")
                            elif score >= 65:
                                st.info("👍 Good investment potential with solid fundamentals.")
                            elif score >= 50:
                                st.warning("⚠️ Consider carefully - moderate investment opportunity.")
                            else:
                                st.error("❌ High risk investment - not recommended for your profile.")
                            
                            st.divider()
            else:
                # Show sample properties
                st.subheader("📋 Sample Properties")
                for _, row in filtered_df.head(3).iterrows():
                    display_property_card(row.to_dict())
    
    with tab2:
        st.header("📊 Market Intelligence Dashboard")
        
        # ML Model Performance Section
        if ml_engine.price_model is not None:
            st.subheader("🤖 ML Model Performance")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if ml_engine.model_performance:
                    mae = ml_engine.model_performance.get('price_mae', 0)
                    st.metric("Price Prediction MAE", f"{mae:,.0f} AED")
            
            with col2:
                if ml_engine.model_performance:
                    acc = ml_engine.model_performance.get('investment_accuracy', 0)
                    st.metric("Investment Classification Accuracy", f"{acc:.1%}")
            
            with col3:
                if ml_engine.model_performance:
                    samples = ml_engine.model_performance.get('training_samples', 0)
                    st.metric("Training Samples", f"{samples:,}")
            
            # Feature Importance
            feature_importance = ml_engine.get_feature_importance()
            if not feature_importance.empty:
                st.subheader("🎯 Feature Importance")
                
                fig = px.bar(
                    feature_importance.head(10),
                    x='importance',
                    y='feature',
                    orientation='h',
                    title="Top 10 Most Important Features for Price Prediction"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            st.divider()
        
        # Market metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card fade-in-up">
                <h3>🏢 {len(df):,}</h3>
                <p>Total Properties</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            avg_price = df['price_aed'].mean()
            st.markdown(f"""
            <div class="metric-card fade-in-up">
                <h3>💰 {avg_price:,.0f}</h3>
                <p>Average Price (AED)</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            avg_area = df['area_sqm'].mean()
            st.markdown(f"""
            <div class="metric-card fade-in-up">
                <h3>📐 {avg_area:.0f}</h3>
                <p>Average Area (sqm)</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            avg_yield = df['estimated_rental_yield'].mean() if 'estimated_rental_yield' in df.columns else 0.06
            st.markdown(f"""
            <div class="metric-card fade-in-up">
                <h3>📊 {avg_yield*100:.1f}%</h3>
                <p>Avg Rental Yield</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            if 'property_type' in df.columns:
                fig = px.pie(
                    values=df['property_type'].value_counts().values,
                    names=df['property_type'].value_counts().index,
                    title="Property Type Distribution"
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if 'community' in df.columns:
                top_communities = df.groupby('community')['price_aed'].mean().nlargest(10)
                fig = px.bar(
                    x=top_communities.values,
                    y=top_communities.index,
                    orientation='h',
                    title="Top 10 Communities by Avg Price"
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Price distribution
        fig = px.histogram(df, x='price_aed', nbins=50, title="Price Distribution")
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.header("🗺️ Property Locations")
        
        if 'latitude' in df.columns and 'longitude' in df.columns:
            # Map controls
            col1, col2 = st.columns(2)
            
            with col1:
                map_property_types = st.multiselect(
                    "Filter by Property Type:",
                    df['property_type'].unique() if 'property_type' in df.columns else [],
                    key="map_filter"
                )
            
            with col2:
                map_price_max = st.slider(
                    "Max Price (AED):",
                    int(df['price_aed'].min()),
                    int(df['price_aed'].max()),
                    int(df['price_aed'].max()),
                    key="map_price"
                )
            
            # Apply filters
            map_df = df.copy()
            if map_property_types:
                map_df = map_df[map_df['property_type'].isin(map_property_types)]
            map_df = map_df[map_df['price_aed'] <= map_price_max]
            
            # Sample for performance
            if len(map_df) > 1000:
                map_df = map_df.sample(1000)
            
            # Display map
            map_df_clean = map_df.dropna(subset=['latitude', 'longitude'])
            if len(map_df_clean) > 0:
                st.map(map_df_clean[['latitude', 'longitude']])
                
                # Map statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Properties Shown", len(map_df_clean))
                with col2:
                    st.metric("Avg Price", f"{map_df_clean['price_aed'].mean():,.0f} AED")
                with col3:
                    st.metric("Price Range", f"{map_df_clean['price_aed'].min():,.0f} - {map_df_clean['price_aed'].max():,.0f}")
            else:
                st.warning("No properties with location data found for the selected filters.")
        else:
            st.warning("Location data not available in the dataset.")
    
    with tab4:
        st.header("🧮 Investment ROI Calculator")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Investment Parameters")
            
            investment_amount = st.number_input("Investment Amount (AED)", value=budget, min_value=100000)
            annual_appreciation = st.slider("Annual Appreciation (%)", 0.0, 15.0, 5.0, 0.5)
            rental_yield = st.slider("Annual Rental Yield (%)", 0.0, 12.0, 6.0, 0.5)
            years = st.slider("Investment Period (years)", 1, 20, investment_horizon)
            
            # Additional costs
            st.subheader("💸 Additional Costs")
            maintenance_cost = st.slider("Annual Maintenance (%)", 0.0, 5.0, 1.0, 0.1)
            transaction_cost = st.slider("Transaction Costs (%)", 0.0, 10.0, 4.0, 0.5)
        
        with col2:
            st.subheader("💰 Projected Returns")
            
            # Calculate returns
            future_value = investment_amount * (1 + annual_appreciation/100) ** years
            annual_rental = investment_amount * (rental_yield/100)
            total_rental = annual_rental * years
            
            # Subtract costs
            annual_maintenance = investment_amount * (maintenance_cost/100)
            total_maintenance = annual_maintenance * years
            transaction_costs = investment_amount * (transaction_cost/100)
            
            net_rental = total_rental - total_maintenance
            net_future_value = future_value - transaction_costs
            
            total_return = net_future_value + net_rental - investment_amount
            roi = (total_return / investment_amount) * 100
            
            st.metric("🏠 Future Property Value", f"{net_future_value:,.0f} AED")
            st.metric("🏦 Net Rental Income", f"{net_rental:,.0f} AED")
            st.metric("💎 Total Net Return", f"{total_return:,.0f} AED")
            st.metric("🎯 ROI", f"{roi:.1f}%")
            st.metric("📊 Annual ROI", f"{roi/years:.1f}%")
        
        # ROI visualization
        years_range = list(range(1, years + 1))
        property_values = [investment_amount * (1 + annual_appreciation/100) ** y for y in years_range]
        cumulative_rental = [(annual_rental - annual_maintenance) * y for y in years_range]
        total_values = [pv + cr for pv, cr in zip(property_values, cumulative_rental)]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=years_range, y=property_values, name='Property Value', line=dict(color='blue', width=3)))
        fig.add_trace(go.Scatter(x=years_range, y=cumulative_rental, name='Net Rental Income', line=dict(color='green', width=3)))
        fig.add_trace(go.Scatter(x=years_range, y=total_values, name='Total Investment Value', line=dict(color='red', width=4)))
        
        fig.update_layout(
            title='📈 Investment Growth Projection',
            xaxis_title='Years',
            yaxis_title='Value (AED)',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()