# app.py
import streamlit as st
import torch
import torch.nn as nn
import numpy as np

# Define identical model architectures so PyTorch can load the weights perfectly
class FareRegressor(nn.Module):
    def __init__(self, input_dim):
        super(FareRegressor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x)

class DemandClassifier(nn.Module):
    def __init__(self, input_dim):
        super(DemandClassifier, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

# Page Layout configuration
st.set_page_config(page_title="NYC Taxi Optimization Platform", layout="wide")

st.title("🚖 NYC Taxi Optimization & Deep Learning Analytics Platform")
st.markdown("---")

# Load models safely
@st.cache_resource
def load_ai_models():
    input_dim = 6 # 6 features: passenger_count, trip_distance, hour_sin, hour_cos, day_sin, day_cos
    
    reg_model = FareRegressor(input_dim)
    reg_model.load_state_dict(torch.load("data/processed/pytorch_fare_model.pth"))
    reg_model.eval()
    
    clf_model = DemandClassifier(input_dim)
    clf_model.load_state_dict(torch.load("data/processed/pytorch_demand_model.pth"))
    clf_model.eval()
    
    return reg_model, clf_model

try:
    fare_net, demand_net = load_ai_models()
    st.success("🤖 Neural Network weights loaded successfully into memory!")
except Exception as e:
    st.error("❌ Model weight files missing. Make sure Stage 3 and 4 scripts ran successfully.")

# Create a two-column interactive layout
col1, col2 = st.columns([1, 2])

with col1:
    st.header("⚙️ Simulation Controls")
    passenger_count = st.slider("👥 Passenger Count", 1, 6, 1)
    trip_distance = st.slider("📏 Trip Distance (Miles)", 0.1, 30.0, 3.5, step=0.1)
    pickup_hour = st.slider("⏰ Pickup Hour of Day", 0, 23, 12)
    pickup_day = st.selectbox("📅 Day of the Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    
    # Map weekdays to integers matching our training format (Monday=0, Sunday=6)
    day_mapping = {"Monday":0, "Tuesday":1, "Wednesday":2, "Thursday":3, "Friday":4, "Saturday":5, "Sunday":6}
    day_int = day_mapping[pickup_day]

with col2:
    st.header("🔮 Real-Time Deep Learning Predictions")
    
    # Compute cyclic features exactly like preprocessing engine
    hour_sin = np.sin(2 * np.pi * pickup_hour / 24.0)
    hour_cos = np.cos(2 * np.pi * pickup_hour / 24.0)
    day_sin = np.sin(2 * np.pi * day_int / 7.0)
    day_cos = np.cos(2 * np.pi * day_int / 7.0)
    
    # Pack feature vector together
    input_features = np.array([[passenger_count, trip_distance, hour_sin, hour_cos, day_sin, day_cos]], dtype=np.float32)
    input_tensor = torch.tensor(input_features)
    
    # Run Inference
    with torch.no_grad():
        predicted_fare = fare_net(input_tensor).item()
        demand_prob = demand_net(input_tensor).item()
        
    # Format layout metrics beautifully
    m1, m2 = st.columns(2)
    
    with m1:
        st.metric(label="💰 Predicted Fare Amount", value=f"${predicted_fare:.2f}")
        st.caption("Calculated live via deep regression weights.")
        
    with m2:
        is_high_demand = "⚠️ HIGH DEMAND ZONE" if demand_prob > 0.5 else "✅ NORMAL DEMAND"
        st.metric(label="📊 Fleet Density Status", value=is_high_demand, delta=f"{demand_prob*100:.1f}% Prob")
        st.caption("Calculated live via spatial classification layers.")

    st.markdown("### 📈 Model Input Feature Vector (Processed Real-Time Data)")
    st.json({
        "Passenger Count": passenger_count,
        "Trip Distance (Miles)": trip_distance,
        "Cyclic Hour Sine Track": float(hour_sin),
        "Cyclic Hour Cosine Track": float(hour_cos),
        "Cyclic Day Sine Track": float(day_sin),
        "Cyclic Day Cosine Track": float(day_cos)
    })