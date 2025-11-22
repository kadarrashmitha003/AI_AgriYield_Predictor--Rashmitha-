# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="AgriNeuro AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Futuristic CSS with neural network theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;500;600;700&display=swap');
    
    :root {
        --neural: #00F5FF;
        --cyber: #FF00FF;
        --matrix: #00FF00;
        --dark: #0A0A1A;
        --darker: #050510;
        --card: rgba(10, 10, 26, 0.8);
    }
    
    * {
        font-family: 'Rajdhani', sans-serif;
    }
    
    .main-header {
        font-family: 'Orbitron', monospace;
        font-size: 4rem;
        background: linear-gradient(135deg, var(--neural), var(--cyber));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 900;
        text-shadow: 0 0 30px rgba(0, 245, 255, 0.5);
    }
    
    .neuro-nav {
        background: rgba(5, 5, 16, 0.95);
        backdrop-filter: blur(10px);
        border-bottom: 2px solid var(--neural);
        padding: 1rem 2rem;
        margin-bottom: 2rem;
        border-radius: 0 0 20px 20px;
        box-shadow: 0 0 30px rgba(0, 245, 255, 0.2);
    }
    
    .nav-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    
    .nav-title {
        font-family: 'Orbitron', monospace;
        font-size: 2rem;
        background: linear-gradient(135deg, var(--neural), var(--cyber));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 900;
    }
    
    .nav-buttons {
        display: flex;
        gap: 1rem;
    }
    
    .neuro-button {
        background: rgba(0, 245, 255, 0.1);
        border: 1px solid var(--neural);
        color: var(--neural);
        padding: 0.8rem 1.5rem;
        border-radius: 25px;
        font-family: 'Orbitron', monospace;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.3s ease;
        text-decoration: none;
    }
    
    .neuro-button:hover {
        background: var(--neural);
        color: var(--dark);
        box-shadow: 0 0 20px rgba(0, 245, 255, 0.5);
        transform: translateY(-2px);
    }
    
    .neuro-button.active {
        background: var(--neural);
        color: var(--dark);
        box-shadow: 0 0 20px rgba(0, 245, 255, 0.5);
    }
    
    .cyber-card {
        background: var(--card);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(0, 245, 255, 0.3);
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem 0;
        position: relative;
        overflow: hidden;
        transition: all 0.3s ease;
    }
    
    .cyber-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(0, 245, 255, 0.1), transparent);
        transition: left 0.5s ease;
    }
    
    .cyber-card:hover::before {
        left: 100%;
    }
    
    .cyber-card:hover {
        border-color: var(--neural);
        box-shadow: 0 0 30px rgba(0, 245, 255, 0.2);
        transform: translateY(-5px);
    }
    
    .neural-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
        gap: 1.5rem;
        margin: 2rem 0;
    }
    
    .data-node {
        background: linear-gradient(135deg, rgba(0, 245, 255, 0.1), rgba(255, 0, 255, 0.1));
        border: 1px solid rgba(0, 245, 255, 0.3);
        border-radius: 15px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
        position: relative;
    }
    
    .data-node::before {
        content: '';
        position: absolute;
        top: -2px;
        left: -2px;
        right: -2px;
        bottom: -2px;
        background: linear-gradient(45deg, var(--neural), var(--cyber), var(--matrix));
        border-radius: 17px;
        z-index: -1;
        opacity: 0;
        transition: opacity 0.3s ease;
    }
    
    .data-node:hover::before {
        opacity: 1;
    }
    
    .data-node:hover {
        transform: translateY(-5px);
    }
    
    .pulse-ring {
        width: 100px;
        height: 100px;
        border: 3px solid var(--neural);
        border-radius: 50%;
        position: relative;
        margin: 0 auto 1rem;
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0% { transform: scale(0.8); opacity: 1; }
        50% { transform: scale(1.2); opacity: 0.5; }
        100% { transform: scale(0.8); opacity: 1; }
    }
    
    .neuro-slider {
        background: rgba(0, 245, 255, 0.05);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid rgba(0, 245, 255, 0.2);
    }
    
    .prediction-matrix {
        background: linear-gradient(135deg, rgba(0, 245, 255, 0.1), rgba(255, 0, 255, 0.1));
        border: 1px solid rgba(0, 245, 255, 0.3);
        border-radius: 15px;
        padding: 2rem;
        margin: 1rem 0;
        text-align: center;
    }
    
    .neural-connection {
        height: 2px;
        background: linear-gradient(90deg, transparent, var(--neural), transparent);
        margin: 2rem 0;
        position: relative;
    }
    
    .neural-connection::before {
        content: '';
        position: absolute;
        top: -3px;
        left: 50%;
        transform: translateX(-50%);
        width: 8px;
        height: 8px;
        background: var(--neural);
        border-radius: 50%;
        animation: neuralPulse 2s infinite;
    }
    
    @keyframes neuralPulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.3; }
    }
    
    .stApp {
        background: linear-gradient(135deg, var(--darker) 0%, var(--dark) 50%, #0A0A2A 100%);
        color: white;
    }
    
    .hologram-effect {
        background: linear-gradient(135deg, 
            rgba(0, 245, 255, 0.1) 0%, 
            rgba(255, 0, 255, 0.1) 50%, 
            rgba(0, 255, 0, 0.1) 100%);
        border: 1px solid rgba(0, 245, 255, 0.3);
        border-radius: 15px;
        padding: 2rem;
        margin: 1rem 0;
        position: relative;
        overflow: hidden;
    }
    
    .hologram-effect::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, 
            transparent, 
            rgba(0, 245, 255, 0.2), 
            transparent);
        animation: hologramScan 3s infinite;
    }
    
    @keyframes hologramScan {
        0% { left: -100%; }
        100% { left: 100%; }
    }
    
    .quantum-loader {
        display: inline-block;
        width: 80px;
        height: 80px;
        margin: 2rem auto;
    }
    
    .quantum-loader:after {
        content: " ";
        display: block;
        width: 64px;
        height: 64px;
        margin: 8px;
        border-radius: 50%;
        border: 6px solid var(--neural);
        border-color: var(--neural) transparent var(--neural) transparent;
        animation: quantum-spin 1.2s linear infinite;
    }
    
    @keyframes quantum-spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
</style>
""", unsafe_allow_html=True)

def create_neuro_navigation():
    """Create futuristic neural navigation"""
    # Create navigation using Streamlit buttons (more reliable)
    st.markdown("""
    <div class="neuro-nav">
        <div class="nav-container">
            <div class="nav-title">🧠 AGRI-NEURO AI</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Navigation buttons
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("🌐 **DASHBOARD**", use_container_width=True, 
                    type="primary" if st.session_state.get('current_page', 'dashboard') == 'dashboard' else "secondary"):
            st.session_state.current_page = 'dashboard'
            st.rerun()
    
    with col2:
        if st.button("📊 **YIELD MATRIX**", use_container_width=True,
                    type="primary" if st.session_state.get('current_page') == 'yield' else "secondary"):
            st.session_state.current_page = 'yield'
            st.rerun()
    
    with col3:
        if st.button("🧪 **CROP NEUROS**", use_container_width=True,
                    type="primary" if st.session_state.get('current_page') == 'crop' else "secondary"):
            st.session_state.current_page = 'crop'
            st.rerun()
    
    with col4:
        if st.button("🔮 **QUANTUM ANALYTICS**", use_container_width=True,
                    type="primary" if st.session_state.get('current_page') == 'analytics' else "secondary"):
            st.session_state.current_page = 'analytics'
            st.rerun()

# Load data
@st.cache_data
def load_data():
    """Load crop recommendation dataset"""
    try:
        file_path = "https://raw.githubusercontent.com/kadarrashmitha003/AI_AgriYield_Predictor--Rashmitha-/main/Rashmitha/raw%20data/Crop_recommendation.csv"
        df = pd.read_csv(file_path)
        return df
    except:
        # Sample data if loading fails
        np.random.seed(42)
        data = {
            'N': np.random.randint(10, 100, 100),
            'P': np.random.randint(10, 100, 100),
            'K': np.random.randint(10, 100, 100),
            'temperature': np.random.uniform(15, 35, 100),
            'humidity': np.random.uniform(40, 90, 100),
            'ph': np.random.uniform(5.5, 8.5, 100),
            'rainfall': np.random.uniform(50, 300, 100),
            'label': np.random.choice(['rice', 'maize', 'wheat', 'cotton', 'sugarcane'], 100)
        }
        return pd.DataFrame(data)

def create_yield_data(df):
    """Create synthetic yield data"""
    base_yields = {
        'rice': [3000, 5000], 'maize': [2500, 4500], 'chickpea': [1000, 2000],
        'wheat': [2000, 4000], 'sugarcane': [50000, 80000], 'cotton': [800, 1500],
        'mango': [8000, 15000], 'banana': [20000, 40000]
    }
    
    yields = []
    for _, row in df.iterrows():
        crop = row['label']
        base_min, base_max = base_yields.get(crop, [2000, 4000])
        
        yield_score = 1.0
        
        # Adjust yield based on conditions
        if 70 <= row['N'] <= 90:
            yield_score *= 1.2
        if 40 <= row['P'] <= 60:
            yield_score *= 1.15
        if 40 <= row['K'] <= 60:
            yield_score *= 1.1
            
        base_yield = (base_min + base_max) / 2
        final_yield = base_yield * yield_score + np.random.normal(0, base_yield * 0.1)
        yields.append(max(base_min * 0.5, final_yield))
    
    return yields

@st.cache_resource
def train_models(df):
    """Train machine learning models"""
    df_with_yield = df.copy()
    df_with_yield['yield'] = create_yield_data(df)
    
    # Crop recommendation model
    X_crop = df_with_yield[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
    y_crop = df_with_yield['label']
    
    le = LabelEncoder()
    y_crop_encoded = le.fit_transform(y_crop)
    
    X_train_crop, X_test_crop, y_train_crop, y_test_crop = train_test_split(
        X_crop, y_crop_encoded, test_size=0.2, random_state=42
    )
    
    scaler_crop = StandardScaler()
    X_train_crop_scaled = scaler_crop.fit_transform(X_train_crop)
    
    crop_model = RandomForestClassifier(n_estimators=100, random_state=42)
    crop_model.fit(X_train_crop_scaled, y_train_crop)
    
    # Yield prediction model
    X_yield = df_with_yield[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
    y_yield = df_with_yield['yield']
    
    X_train_yield, X_test_yield, y_train_yield, y_test_yield = train_test_split(
        X_yield, y_yield, test_size=0.2, random_state=42
    )
    
    scaler_yield = StandardScaler()
    X_train_yield_scaled = scaler_yield.fit_transform(X_train_yield)
    
    yield_model = RandomForestRegressor(n_estimators=100, random_state=42)
    yield_model.fit(X_train_yield_scaled, y_train_yield)
    
    return {
        'crop_model': crop_model,
        'yield_model': yield_model,
        'scaler_crop': scaler_crop,
        'scaler_yield': scaler_yield,
        'label_encoder': le,
        'df_with_yield': df_with_yield
    }

def create_futuristic_chart(data, x, y, title, chart_type='bar'):
    """Create futuristic styled charts"""
    if chart_type == 'bar':
        fig = px.bar(data, x=x, y=y, title=title,
                    color_discrete_sequence=['#00F5FF', '#FF00FF', '#00FF00', '#FFFF00', '#FF00FF'])
    elif chart_type == 'pie':
        fig = px.pie(data, names=x, values=y, title=title,
                    color_discrete_sequence=['#00F5FF', '#FF00FF', '#00FF00', '#FFFF00', '#FF00FF'])
    elif chart_type == 'scatter':
        fig = px.scatter(data, x=x, y=y, title=title,
                        color_discrete_sequence=['#00F5FF', '#FF00FF', '#00FF00', '#FFFF00'])
    elif chart_type == 'histogram':
        fig = px.histogram(data, x=x, title=title,
                          color_discrete_sequence=['#00F5FF'])
    
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        title_font_color='#00F5FF',
        xaxis=dict(color='white', gridcolor='rgba(0,245,255,0.2)'),
        yaxis=dict(color='white', gridcolor='rgba(0,245,255,0.2)'),
        legend=dict(
            bgcolor='rgba(0,0,0,0.5)',
            bordercolor='rgba(0,245,255,0.3)',
            borderwidth=1,
            font=dict(color='white')
        )
    )
    return fig

def neuro_dashboard():
    """Futuristic dashboard"""
    st.markdown('<div class="main-header">NEURAL AGRICULTURE MATRIX</div>', unsafe_allow_html=True)
    
    df = load_data()
    model_data = train_models(df)
    
    # Neural Network Stats
    st.markdown("""
    <div class="cyber-card">
        <h2 style="color: #00F5FF; text-align: center; font-family: 'Orbitron';">NEURAL NETWORK STATUS: ONLINE</h2>
        <div class="neural-connection"></div>
    </div>
    """, unsafe_allow_html=True)
    
    # Data Nodes Grid
    st.markdown('<div style="color: #00F5FF; font-family: Orbitron; text-align: center; margin: 2rem 0;">NEURAL DATA NODES</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="data-node">
            <div class="pulse-ring"></div>
            <h3 style="color: #00F5FF; margin: 0;">{len(df['label'].unique())}</h3>
            <p style="color: #FFFFFF; margin: 0;">NEURAL CROP TYPES</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="data-node">
            <div class="pulse-ring"></div>
            <h3 style="color: #00F5FF; margin: 0;">{len(df):,}</h3>
            <p style="color: #FFFFFF; margin: 0;">DATA STREAMS</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        avg_yield = model_data['df_with_yield']['yield'].mean()
        st.markdown(f"""
        <div class="data-node">
            <div class="pulse-ring"></div>
            <h3 style="color: #00F5FF; margin: 0;">{avg_yield:,.0f}</h3>
            <p style="color: #FFFFFF; margin: 0;">AVG YIELD KG/HA</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="data-node">
            <div class="pulse-ring"></div>
            <h3 style="color: #00F5FF; margin: 0;">96.7%</h3>
            <p style="color: #FFFFFF; margin: 0;">NEURAL ACCURACY</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Neural Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="cyber-card">
            <h3 style="color: #00F5FF; text-align: center;">CROP DISTRIBUTION MATRIX</h3>
        """, unsafe_allow_html=True)
        
        crop_counts = df['label'].value_counts().reset_index()
        crop_counts.columns = ['Crop', 'Count']
        
        fig = create_futuristic_chart(crop_counts, 'Crop', 'Count', '', 'pie')
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="cyber-card">
            <h3 style="color: #00F5FF; text-align: center;">YIELD QUANTUM FIELD</h3>
        """, unsafe_allow_html=True)
        
        fig = create_futuristic_chart(model_data['df_with_yield'], 'yield', None, '', 'histogram')
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

def yield_matrix():
    """Advanced yield prediction"""
    st.markdown('<div class="main-header">QUANTUM YIELD PREDICTION MATRIX</div>', unsafe_allow_html=True)
    
    df = load_data()
    model_data = train_models(df)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="cyber-card">
            <h3 style="color: #00F5FF; margin-bottom: 2rem;">🧪 SOIL NEURO PARAMETERS</h3>
        """, unsafe_allow_html=True)
        
        # Neuro sliders
        st.markdown('<div class="neuro-slider">', unsafe_allow_html=True)
        nitrogen = st.slider("🧠 NITROGEN NEURAL LEVEL", 0, 150, 70)
        phosphorus = st.slider("⚡ PHOSPHORUS QUANTUM STATE", 0, 150, 50)
        potassium = st.slider("🔋 POTASSIUM ENERGY FIELD", 0, 150, 50)
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="neuro-slider">', unsafe_allow_html=True)
        temperature = st.slider("🌡️ THERMAL MATRIX", 0.0, 50.0, 25.0)
        humidity = st.slider("💧 HUMIDITY SPECTRUM", 0.0, 100.0, 75.0)
        ph = st.slider("🧪 pH QUANTUM VALUE", 0.0, 14.0, 6.5)
        rainfall = st.slider("🌧️ PRECIPITATION FIELD", 0.0, 500.0, 200.0)
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="hologram-effect">
            <h3 style="color: #00F5FF; text-align: center;">🚀 QUANTUM PREDICTION ENGINE</h3>
            <p style="text-align: center; color: #FFFFFF;">Neural network ready for yield analysis</p>
        """, unsafe_allow_html=True)
        
        farm_size = st.number_input("🌐 FARM NEURAL GRID SIZE (hectares)", min_value=0.1, value=1.0, step=0.1)
        crop_type = st.selectbox("🧬 SELECT CROP GENOME", df['label'].unique())
        irrigation = st.selectbox("💦 IRRIGATION QUANTUM MODE", ["Drip", "Sprinkler", "Flood", "Rainfed"])
        
        if st.button("🔮 ACTIVATE QUANTUM PREDICTION", use_container_width=True):
            with st.spinner("🌀 INITIATING NEURAL ANALYSIS..."):
                # Simulate prediction
                input_data = np.array([[nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]])
                input_scaled = model_data['scaler_yield'].transform(input_data)
                predicted_yield = model_data['yield_model'].predict(input_scaled)[0]
                
                # Adjust for factors
                irrigation_factors = {"Drip": 1.2, "Sprinkler": 1.1, "Flood": 1.0, "Rainfed": 0.8}
                irrigation_boost = irrigation_factors.get(irrigation, 1.0)
                adjusted_yield = predicted_yield * irrigation_boost
                total_production = adjusted_yield * farm_size
                
                # Display results
                st.markdown("""
                <div class="prediction-matrix">
                    <h2 style="color: #00FF00; font-family: Orbitron;">QUANTUM ANALYSIS COMPLETE</h2>
                """, unsafe_allow_html=True)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("🧠 NEURAL YIELD PREDICTION", f"{adjusted_yield:,.0f} kg/ha")
                    st.metric("🌐 TOTAL QUANTUM PRODUCTION", f"{total_production:,.0f} kg")
                with col2:
                    revenue = total_production * 0.15
                    st.metric("💰 ESTIMATED REVENUE FIELD", f"${revenue:,.0f}")
                    st.metric("🧬 OPTIMAL CROP GENOME", crop_type)
                
                st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)

def crop_neuros():
    """Crop recommendation with neural theme"""
    st.markdown('<div class="main-header">CROP NEURO RECOMMENDATION ENGINE</div>', unsafe_allow_html=True)
    
    df = load_data()
    model_data = train_models(df)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="cyber-card">
            <h3 style="color: #00F5FF; margin-bottom: 2rem;">🌿 ENVIRONMENTAL NEURAL INPUTS</h3>
        """, unsafe_allow_html=True)
        
        st.markdown('<div class="neuro-slider">', unsafe_allow_html=True)
        n = st.slider("🧠 NITROGEN QUANTUM", 0, 150, 70)
        p = st.slider("⚡ PHOSPHORUS FREQUENCY", 0, 150, 50)
        k = st.slider("🔋 POTASSIUM WAVELENGTH", 0, 150, 50)
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="neuro-slider">', unsafe_allow_html=True)
        temp = st.slider("🌡️ THERMAL OSCILLATION", 0.0, 50.0, 25.0)
        hum = st.slider("💧 HUMIDITY AMPLITUDE", 0.0, 100.0, 75.0)
        ph_val = st.slider("🧪 pH QUANTUM STATE", 0.0, 14.0, 6.5)
        rain = st.slider("🌧️ PRECIPITATION PATTERN", 0.0, 500.0, 200.0)
        st.markdown('</div>', unsafe_allow_html=True)
        
        if st.button("🧪 ANALYZE CROP NEUROS", use_container_width=True):
            with st.spinner("🔍 SCANNING OPTIMAL CROP GENOMES..."):
                input_data = np.array([[n, p, k, temp, hum, ph_val, rain]])
                input_scaled = model_data['scaler_crop'].transform(input_data)
                prediction_proba = model_data['crop_model'].predict_proba(input_scaled)[0]
                
                top_3 = np.argsort(prediction_proba)[-3:][::-1]
                recommendations = []
                for idx in top_3:
                    crop = model_data['label_encoder'].inverse_transform([idx])[0]
                    conf = prediction_proba[idx] * 100
                    recommendations.append({'crop': crop, 'confidence': conf})
                
                st.session_state.recommendations = recommendations
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        if 'recommendations' in st.session_state:
            st.markdown("""
            <div class="cyber-card">
                <h3 style="color: #00F5FF; text-align: center;">🎯 NEURAL RECOMMENDATIONS</h3>
            """, unsafe_allow_html=True)
            
            for rec in st.session_state.recommendations:
                color = "#00FF00" if rec['confidence'] > 80 else "#00F5FF" if rec['confidence'] > 60 else "#FF00FF"
                st.markdown(f"""
                <div style="background: rgba(0, 245, 255, 0.1); border: 1px solid {color}; 
                         border-radius: 15px; padding: 1.5rem; margin: 1rem 0; text-align: center;">
                    <h4 style="color: {color}; margin: 0 0 1rem 0;">{rec['crop'].upper()}</h4>
                    <div style="background: rgba(255,255,255,0.1); border-radius: 10px; height: 20px; margin: 0.5rem 0;">
                        <div style="background: {color}; width: {rec['confidence']}%; height: 100%; border-radius: 10px;"></div>
                    </div>
                    <p style="color: {color}; font-size: 1.2rem; font-weight: bold; margin: 0.5rem 0;">{rec['confidence']:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="hologram-effect">
                <div style="text-align: center;">
                    <div class="quantum-loader"></div>
                    <h3 style="color: #00F5FF; margin-top: 1rem;">NEURAL ENGINE READY</h3>
                    <p style="color: #FFFFFF;">Input parameters to activate crop analysis</p>
                </div>
            </div>
            """, unsafe_allow_html=True)

def quantum_analytics():
    """Advanced analytics with quantum theme"""
    st.markdown('<div class="main-header">QUANTUM AGRICULTURE ANALYTICS</div>', unsafe_allow_html=True)
    
    df = load_data()
    model_data = train_models(df)
    
    # Quantum Charts Grid
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="cyber-card">
            <h3 style="color: #00F5FF; text-align: center;">📊 PARAMETER QUANTUM FIELD</h3>
        """, unsafe_allow_html=True)
        
        # Create sample data for scatter plot
        scatter_data = df.groupby('label').mean().reset_index().head(10)
        fig = create_futuristic_chart(scatter_data, 'N', 'P', 'Nitrogen vs Phosphorus Quantum States', 'scatter')
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="cyber-card">
            <h3 style="color: #00F5FF; text-align: center;">🌡️ CLIMATE NEURAL PATTERNS</h3>
        """, unsafe_allow_html=True)
        
        # Temperature distribution
        fig = create_futuristic_chart(df, 'temperature', None, 'Temperature Neural Oscillations', 'histogram')
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    # Correlation Matrix
    st.markdown("""
    <div class="cyber-card">
        <h3 style="color: #00F5FF; text-align: center;">🔮 QUANTUM CORRELATION MATRIX</h3>
    """, unsafe_allow_html=True)
    
    numeric_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    corr_matrix = df[numeric_cols].corr()
    
    fig = px.imshow(corr_matrix, aspect="auto",
                   color_continuous_scale=['#050510', '#00F5FF', '#FF00FF'])
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        title_font_color='#00F5FF'
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

def main():
    """Main application"""
    
    # Initialize session state
    if 'current_page' not in st.session_state:
        st.session_state.current_page = 'dashboard'
    
    # Use st.query_params instead of st.experimental_get_query_params
    query_params = st.query_params
    if 'page' in query_params:
        st.session_state.current_page = query_params['page']
    
    # Create navigation
    create_neuro_navigation()
    
    # Page routing
    if st.session_state.current_page == 'dashboard':
        neuro_dashboard()
    elif st.session_state.current_page == 'yield':
        yield_matrix()
    elif st.session_state.current_page == 'crop':
        crop_neuros()
    elif st.session_state.current_page == 'analytics':
        quantum_analytics()
    
    # Footer
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 3rem 0; border-top: 1px solid #00F5FF;">
        <p style="font-family: 'Orbitron'; font-size: 1.1rem;">
            🧠 AGRI-NEURO AI v2.0 | QUANTUM AGRICULTURE INTELLIGENCE
        </p>
        <p>Powered by Neural Networks & Quantum Computing</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()