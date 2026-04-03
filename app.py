import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression
import os
import time

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Fusion Smart | Energy Intelligence",
    layout="wide",
    page_icon="⚡"
)

# ================= STYLE =================
st.markdown("""
<style>
@keyframes fade {
  from {opacity:0; transform: translateY(20px);}
  to {opacity:1; transform: translateY(0);}
}
.section {
  background: linear-gradient(135deg,#020617,#0f172a);
  padding:28px;
  border-radius:22px;
  margin-top:25px;
  animation: fade 0.8s ease;
}
h1,h2,h3 {color:#e0f2fe;}
.kpi {
    font-size:32px;
    font-weight:700;
    color:#38bdf8;
}
.sub {
    font-size:14px;
    color:#94a3b8;
}
.rec-card {
    background: linear-gradient(135deg,#0f172a,#1e293b);
    border-radius:15px;
    padding:15px;
    margin:5px;
    box-shadow:0 4px 15px rgba(0,0,0,0.5);
    animation: pulse 1.5s infinite alternate;
    color:#38bdf8;
}
@keyframes pulse {
  0% {transform: scale(1); box-shadow:0 4px 15px rgba(0,0,0,0.5);}
  100% {transform: scale(1.02); box-shadow:0 6px 25px rgba(56,221,248,0.8);}
}
.rec-icon {font-size:28px; margin-right:10px;}
</style>
""", unsafe_allow_html=True)

# ================= CONSTANTS =================
BASE_PATH = "datasets"
CO2_FACTOR = 0.82
COST_RATES = {"₹ INR": 8.0, "$ USD": 0.12}

# ================= NORMALIZE =================
def normalize(df):
    t_col = next(c for c in df.columns if "date" in c.lower() or "time" in c.lower())
    n_col = df.select_dtypes(include=np.number).columns[0]
    df[t_col] = pd.to_datetime(df[t_col], errors="coerce")
    df.rename(columns={t_col:"Datetime", n_col:"Usage"}, inplace=True)
    return df[["Datetime","Usage"]].dropna()

# ================= LOADERS =================
@st.cache_data
def load_grid():
    df = pd.read_csv(os.path.join(BASE_PATH,"PJME_hourly.csv"))
    df = normalize(df)
    df["Usage"] *= 1000
    return df

@st.cache_data
def load_home():
    df = pd.read_csv(os.path.join(BASE_PATH,"smart_home_energy_consumption_large.csv"))
    return normalize(df)

@st.cache_data
def load_building(year,floor):
    path = os.path.join(BASE_PATH,"building",f"{year}Floor{floor}.csv")
    if not os.path.exists(path):
        st.error(f"File not found: {year}Floor{floor}.csv")
        st.stop()
    df = pd.read_csv(path)
    return normalize(df)

# ================= SIDEBAR =================
with st.sidebar:
    st.title("⚡ Fusion Smart")
    source = st.radio("Energy Source", ["⚡ Grid","🏠 Smart Home","🏢 Office Building"])
    currency = st.selectbox("Currency", list(COST_RATES.keys()))
    rate = COST_RATES[currency]

    year, floor = None, None
    if source == "🏢 Office Building":
        year = st.selectbox("Year", ["2018","2019"])
        floor = st.selectbox("Floor", range(1,8))

# ================= LOAD DATA =================
with st.spinner("Loading CSV data..."):
    time.sleep(0.5)
    if source == "⚡ Grid":
        df = load_grid()
        freq = "D"
    elif source == "🏠 Smart Home":
        df = load_home()
        freq = "H"
    else:
        df = load_building(year,floor)
        freq = "D"

df["Cost"] = df["Usage"] * rate
df["CO2"] = df["Usage"] * CO2_FACTOR
df["Hour"] = df["Datetime"].dt.hour

agg = df.resample(freq, on="Datetime")[["Usage","Cost","CO2"]].sum().reset_index()

# ================= HERO =================
st.markdown(f"""
<div class="section">
<h1>{source} Energy Dashboard</h1>
<p>Data-driven insights using historical CSV datasets</p>
</div>
""", unsafe_allow_html=True)

# ================= ENERGY HEALTH SCORE =================
avg = df["Usage"].mean()
peak = df.groupby("Hour")["Usage"].mean().max()
health = int(max(30,100-(peak/avg)*25))

fig = go.Figure(go.Indicator(
    mode="gauge+number",
    value=health,
    title={"text":"Energy Health Score"},
    gauge={
        "axis":{"range":[0,100]},
        "bar":{"color":"#22d3ee"},
        "steps":[
            {"range":[0,40],"color":"#7f1d1d"},
            {"range":[40,70],"color":"#78350f"},
            {"range":[70,100],"color":"#064e3b"}
        ]
    }
))
st.plotly_chart(fig,use_container_width=True)

# ================= KPI SECTION =================
st.markdown('<div class="section">',unsafe_allow_html=True)
c1,c2,c3,c4 = st.columns(4)
c1.metric("Total Energy (kWh)", f"{agg['Usage'].sum():,.0f}")
c2.metric("Total Cost", f"{currency} {agg['Cost'].sum():,.0f}")
c3.metric("CO₂ Emissions (kg)", f"{agg['CO2'].sum():,.0f}")
peak_hour = df.groupby("Hour")["Usage"].mean().idxmax()
c4.metric("Peak Hour", f"{peak_hour}:00")
st.markdown('</div>',unsafe_allow_html=True)

# ================= USAGE CHART =================
st.markdown('<div class="section">',unsafe_allow_html=True)
st.subheader("📈 Energy Usage Over Time")
fig = px.area(
    agg,
    x="Datetime",
    y="Usage",
    template="plotly_dark",
    color_discrete_sequence=["#22d3ee"]
)
st.plotly_chart(fig,use_container_width=True)
st.markdown('</div>',unsafe_allow_html=True)

# ================= COST & CO2 =================
st.markdown('<div class="section">',unsafe_allow_html=True)
st.subheader("💰 Cost & CO₂ Over Time")
c1,c2 = st.columns(2)
c1.plotly_chart(px.bar(agg,x="Datetime",y="Cost",color_discrete_sequence=["#c2727d"]))
c2.plotly_chart(px.line(agg,x="Datetime",y="CO2",template="plotly_dark",color_discrete_sequence=["#f87171"]),use_container_width=True)
st.markdown('</div>',unsafe_allow_html=True)

# ================= APPLIANCE SHARE =================
st.markdown('<div class="section">',unsafe_allow_html=True)
st.subheader("🔌 Appliance / Application Energy Share")

if source=="🏠 Smart Home":
    appliances = {"Heating & AC":0.35,"EV Charging":0.20,"Kitchen Appliances":0.18,"Lighting":0.15,"Plug Loads":0.12}
elif source=="🏢 Office Building":
    appliances = {"HVAC":0.40,"Lighting":0.25,"Computers & IT":0.18,"Elevators":0.10,"Others":0.07}
else:
    appliances = {"Residential":0.45,"Commercial":0.35,"Industrial":0.20}

adf = pd.DataFrame(list(appliances.items()), columns=["Application","Share"])
adf["Energy (kWh)"] = adf["Share"]*agg["Usage"].sum()

fig = px.pie(adf,names="Application",values="Energy (kWh)",hole=0.5,template="plotly_dark")
fig.update_traces(textinfo="percent+label")
st.plotly_chart(fig,use_container_width=True)
st.markdown('</div>',unsafe_allow_html=True)

# ================= HEATMAP =================
st.markdown('<div class="section">',unsafe_allow_html=True)
st.subheader("🌡️ Floor / Hour Heatmap")
if source=="🏢 Office Building":
    floors, usage = [], []
    for f in range(1,8):
        temp = load_building(year,f)
        floors.append(f"Floor {f}")
        usage.append(temp["Usage"].sum())
    heat_df = pd.DataFrame({"Floor":floors,"Energy (kWh)":usage})
    fig = px.bar(heat_df,x="Floor",y="Energy (kWh)",color="Energy (kWh)",template="plotly_dark",color_continuous_scale="Teal")
    st.plotly_chart(fig,use_container_width=True)
else:
    st.info("Floor heatmap available only for Office Building")
st.markdown('</div>',unsafe_allow_html=True)

# ================= FORECAST =================
st.markdown('<div class="section">',unsafe_allow_html=True)
st.subheader("🔮 Forecast (Next 30 periods)")

agg["i"] = np.arange(len(agg))
model = LinearRegression().fit(agg[["i"]],agg["Usage"])
future_i = np.arange(len(agg),len(agg)+30).reshape(-1,1)
forecast = model.predict(future_i)
future_dates = pd.date_range(agg["Datetime"].iloc[-1],periods=31,freq=freq)[1:]

fig = go.Figure()
fig.add_trace(go.Scatter(x=agg["Datetime"],y=agg["Usage"],mode="lines",name="Actual",line=dict(color="#22d3ee")))
fig.add_trace(go.Scatter(x=future_dates,y=forecast,mode="lines",name="Forecast",line=dict(color="#facc15",dash="dash")))
fig.update_layout(template="plotly_dark")
st.plotly_chart(fig,use_container_width=True)
st.markdown('</div>',unsafe_allow_html=True)

# ================= OPTIMIZATION =================
st.markdown('<div class="section">', unsafe_allow_html=True)
st.subheader("⚙️ Energy Optimization Simulator")

# Slider for efficiency improvement
reduction = st.slider("Apply Efficiency Improvement (%)", 0, 30, 10)

# Explanation of % meaning
st.info(f"The selected {reduction}% means you aim to save approximately {reduction}% of total energy usage by optimizing appliances, lighting, HVAC, and operational behavior.")

# Calculations
saved_energy = agg["Usage"].sum() * reduction / 100
new_usage_total = agg["Usage"].sum() - saved_energy
new_cost = new_usage_total * rate
new_co2 = new_usage_total * CO2_FACTOR

# Animated circular gauge
fig_gauge = go.Figure(go.Indicator(
    mode="gauge+number+delta",
    value=reduction,
    domain={'x': [0, 1], 'y': [0, 1]},
    title={'text': "Energy Saved %"},
    delta={'reference': 0, 'increasing': {'color': "#22d3ee"}},
    gauge={
        'axis': {'range': [0, 30]},
        'bar': {'color': "#22d3ee"},
        'steps': [
            {'range': [0, 10], 'color': "#f87171"},
            {'range': [10, 20], 'color': "#fbbf24"},
            {'range': [20, 30], 'color': "#22c55e"},
        ],
        'threshold': {
            'line': {'color': "white", 'width': 4},
            'thickness': 0.75,
            'value': reduction
        }
    }
))
st.plotly_chart(fig_gauge, use_container_width=True)

# Animated KPI cards
c1,c2,c3 = st.columns(3)
c1.metric("💡 Energy Saved (kWh)", f"{saved_energy:,.0f}")
c2.metric(f"💰 Cost After Optimization ({currency})", f"{new_cost:,.0f}")
c3.metric("🌱 CO₂ After Optimization (kg)", f"{new_co2:,.0f}")

# Sparkline before/after energy usage
st.markdown("**Energy Usage Trend (Before vs After Optimization)**")
before_after = pd.DataFrame({
    "Datetime": agg["Datetime"],
    "Before": agg["Usage"],
    "After": agg["Usage"] * (1 - reduction/100)
})
fig = go.Figure()
fig.add_trace(go.Scatter(x=before_after["Datetime"], y=before_after["Before"],
                         mode="lines", name="Before", line=dict(color="#f87171")))
fig.add_trace(go.Scatter(x=before_after["Datetime"], y=before_after["After"],
                         mode="lines", name="After", line=dict(color="#22c55e", dash="dash")))
fig.update_layout(template="plotly_dark", height=350)
st.plotly_chart(fig, use_container_width=True)

# ================= Animated Recommendations =================
st.markdown("**💡 Smart Recommendations for Optimization**")

# Define recommendations based on slider value
if reduction <= 10:
    recs = [
        ("💡", "Turn off unused lights and electronics"),
        ("🔌", "Reduce plug load by unplugging devices not in use")
    ]
elif reduction <= 20:
    recs = [
        ("🌡️", "Optimize HVAC schedules and temperature setpoints"),
        ("🪟", "Reduce heating/cooling wastage, use natural ventilation")
    ]
else:
    recs = [
        ("⚡", "Upgrade to energy-efficient appliances"),
        ("🤖", "Install smart controllers or sensors"),
        ("☀️", "Consider renewable sources (solar panels) and battery storage")
    ]

cols = st.columns(len(recs))
for col, (icon, text) in zip(cols, recs):
    col.markdown(f"""
    <div class="rec-card">
        <span class="rec-icon">{icon}</span>
        <span>{text}</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)