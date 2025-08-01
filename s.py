import streamlit as st
import pandas as pd
import joblib
import datetime
import plotly.graph_objects as go
import base64
import streamlit.components.v1 as components

# --------------------------------
# Page config
# --------------------------------
st.set_page_config(page_title="🏠 Energy Predictor", layout="wide")

# --------------------------------
# Background Image
# --------------------------------
def set_bg_img(path):
    with open(path, "rb") as file:
        b64 = base64.b64encode(file.read()).decode()
    st.markdown(f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{b64}");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        </style>
    """, unsafe_allow_html=True)

set_bg_img("pic1.jpg")

# --------------------------------
# Inject HTML Header with CSS
# --------------------------------
st.markdown("""
    <style>
        .title-container {
            background: rgba(0, 0, 0, 0.6);
            padding: 20px;
            border-radius: 20px;
            text-align: center;
            color: #fff;
        }
        .title-container h1 {
            font-size: 3em;
            animation: glow 1.5s ease-in-out infinite alternate;
        }
        @keyframes glow {
            from { text-shadow: 0 0 10px #00ff99; }
            to { text-shadow: 0 0 20px #00ccff; }
        }
        .result-box {
            background: rgba(0, 0, 0, 0.5);
            color: white;
            padding: 15px;
            border-radius: 15px;
            font-size: 24px;
            text-align: center;
            border: 2px solid #00ffcc;
        }
    </style>
    <div class='title-container'>
        <h1>🏠 Energy Consumption Predictor</h1>
        <p>Estimate your home's energy usage based on lifestyle and weather</p>
    </div>
""", unsafe_allow_html=True)

# --------------------------------
# Load ML Model
# --------------------------------
model = joblib.load("Random_forest_model (2).pkl")

# --------------------------------
# Input Form
# --------------------------------
st.markdown("### 🧾 Input Your Household Details Below")

col1, col2 = st.columns(2)

with col1:
    num_occupants = st.number_input("👨‍👩‍👧‍👦 Number of occupants", min_value=1, value=3)
    house_size_sqft = st.number_input("🏠 House size (sqft)", min_value=100, value=1500)
    monthly_income = st.number_input("💰 Monthly income", min_value=1000, value=30000)
    outside_temp_celsius = st.number_input("🌡 Outside temperature (°C)", value=25)

with col2:
    year = st.number_input("📅 Year", min_value=2000, max_value=2100, value=2025)
    month = st.number_input("Month", min_value=1, max_value=12, value=8)
    day = st.number_input("Day", min_value=1, max_value=31, value=1)
    heating_type = st.selectbox("🔥 Heating Type", ["Electric", "Gas", "None"])
    cooling_type = st.selectbox("❄️ Cooling Type", ["AC", "Fan", "None"])
    manual_override = st.radio("Manual Override", ["Y", "N"], horizontal=True)
    energy_star_home = st.checkbox("🏅 Certified Energy Star Home")

# --------------------------------
# Feature Engineering
# --------------------------------
obj = datetime.date(year, month, day)
day_of_week = obj.weekday()

season_label = (
    "Winter" if month in [12, 1, 2]
    else "Summer" if month in [3, 4, 5]
    else "Rain" if month in [6, 7, 8]
    else "Spring"
)

is_weekend = int(day_of_week >= 5)
temp_above_avg = int(outside_temp_celsius > 28)
income_per_person = monthly_income / num_occupants
square_feet_per_person = house_size_sqft / num_occupants
high_income_flag = int(monthly_income == 40000)
low_temp_flag = int(outside_temp_celsius < 28)

input_data = {
    'num_occupants': num_occupants,
    'house_size_sqft': house_size_sqft,
    'monthly_income': monthly_income,
    'outside_temp_celsius': outside_temp_celsius,
    'year': year,
    'month': month,
    'day': day,
    'season': {'winter': 1, 'summer': 2, 'Rain': 3, 'Spring': 4}[season_label],
    'heating_type_Electric': int(heating_type == "Electric"),
    'heating_type_Gas': int(heating_type == "Gas"),
    'heating_type_None': int(heating_type == "None"),
    'cooling_type_AC': int(cooling_type == "AC"),
    'cooling_type_Fan': int(cooling_type == "Fan"),
    'cooling_type_None': int(cooling_type == "None"),
    'manual_override_Y': int(manual_override == "Y"),
    'manual_override_N': int(manual_override == "N"),
    'is_weekend': is_weekend,
    'temp_above_avg': temp_above_avg,
    'income_per_person': income_per_person,
    'square_feet_per_person': square_feet_per_person,
    'high_income_flag': high_income_flag,
    'low_temp_flag': low_temp_flag,
    'season_spring': int(season_label == 'Spring'),
    'season_summer': int(season_label == 'Summer'),
    'season_fall': int(season_label == 'Rain'),
    'season_winter': int(season_label == 'Winter'),
    'day_of_week_0': int(day_of_week == 0),
    'day_of_week_6': int(day_of_week == 6),
    'energy_star_home': int(energy_star_home)
}

input_df = pd.DataFrame([input_data])

# --------------------------------
# Prediction
# --------------------------------
if st.button("🔍 Predict Energy Usage"):
    prediction = model.predict(input_df)[0]

    # JavaScript alert on prediction
    components.html(
        f"""
        <script>
            alert("Prediction complete! Estimated energy consumption: {prediction:.2f} kWh");
        </script>
        """,
        height=0,
    )

    st.markdown(f"""
        <div class='result-box'>
            ✅ Estimated Energy Consumption: <strong>{prediction:.2f} kWh</strong>
        </div>
    """, unsafe_allow_html=True)

    # Gauge Chart
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prediction,
        title={'text': "Predicted Energy (kWh)"},
        gauge={
            'axis': {'range': [0, 1000]},
            'bar': {'color': "lime"},
            'steps': [
                {'range': [0, 300], 'color': "#a8e6cf"},
                {'range': [300, 700], 'color': "#ffd3b6"},
                {'range': [700, 1000], 'color': "#ffaaa5"},
            ],
        }
    ))

    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📋 Input Summary"):
        st.dataframe(input_df.T.rename(columns={0: "Value"}))









### Ingoogle collab using Dataset ###

# import pandas as pd
# import numpy as np

# df=pd.read_csv("/content/residential_energy_consumption_unclean.csv")
# df.head(1)

# import plotly.express as px
# px.pie(df,names="heating_type",title="heating type",hole=0.5)

# px.scatter_3d(df,x="house_size_sqft",y="household_id",z="num_occupants")

# #  Histogram
# px.histogram(df, x='energy_consumption_kwh', nbins=30, title='Energy Consumption Distribution').show()

# #  Boxplot
# px.box(df, x='heating_type', y='energy_consumption_kwh', title='Energy Consumption by Heating Type').show()

# px.line(df,x="smart_meter_installed",y="energy_consumption_kwh")

# px.funnel_area(df,names="heating_type",title="cooling_type")

# px.bar(df,x="household_id", y="internet_connected_devices").show()

# """#Duplicate values"""

# #dtection of duplicate values
# df.duplicated().sum()

# """#Missing values detect after treatment"""

# #Missing values detect after treatment
# (df.isnull().sum()/len(df))*100



# import missingno as msno
# import matplotlib.pyplot as plt
# msno.bar(df)
# plt.show()

# msno.matrix(df)
# plt.show()

# df.drop(columns=["occupant_names","notes"],axis=1,inplace=True)

# df.shape

# """#Identify categorical cols"""

# cat=df.select_dtypes(include="object").columns.tolist()
# cat

# """#Unique values"""

# for col in cat:
#   print(df[col].unique())

# df['manual_override'] = df['manual_override'].replace({'Y': 'Yes', 'N': 'No'})

# df["heating_type"]=df["heating_type"].replace({'Electrc':'eletric','Gas':'gas'})
# df["cooling_type"]=df["cooling_type"].replace({'Fan':'fan'})

# for col in cat:
#   print(df[col].unique())

# """#Identifying Numericakl Values"""

# num=df.select_dtypes(include="number").columns.tolist()
# num

# """#dropping the columns for not correlated to target values"""

# # Drop only if columns exist
# df.drop(columns=[col for col in ["occupant_names", "notes"] if col in df.columns], inplace=True)

# df.shape

# """#handling missing values"""

# df['manual_override'].fillna(df['manual_override'].mode()[0],inplace=True)
# df['monthly_income'].fillna(df['monthly_income'].mean(),inplace=True)
# df['cooling_type'].fillna("unknown",inplace=True)
# df['heating_type'].fillna(df['heating_type'].mode()[0],inplace=True)
# df['outside_temp_celsius'].fillna(df['outside_temp_celsius'].median(),inplace=True)
# df['house_size_sqft'].fillna(df['house_size_sqft'].median(),inplace=True)
# df['num_occupants'].fillna(df['num_occupants'].median(),inplace=True)

# df['timestamp']

# df['timestamp'] = pd.to_datetime(df['timestamp'],errors="coerce",dayfirst=True)

# df['timestamp'].head(5)

# df['timestamp'] .isnull().sum()

# df.dropna(subset="timestamp",inplace=True)

# df['timestamp'] .isnull().sum()

# """#Feature Extraction"""

# df['year']=df['timestamp'].dt.year

# df['year']

# df['month']=df['timestamp'].dt.month

# df['month']

# df['day']=df['timestamp'].dt.day

# df['day']

# df['season']=df['month']%12 // 3+1

# df.drop('timestamp',inplace=True,axis=1)

# df.shape

# assert (df.isnull().sum().sum())==0

# df.head(3)

# """# cat to numerical"""

# cat

# # Recompute categorical columns after all drops
# cat = df.select_dtypes(include="object").columns.tolist()
# df = pd.get_dummies(df, columns=cat, drop_first=True)

# y=df['energy_consumption_kwh']

# X=df.drop('energy_consumption_kwh',axis=1)
# y=df['energy_consumption_kwh']

# X.shape

# y.shape

# from sklearn.preprocessing import StandardScaler
# sc=StandardScaler()
# X=sc.fit_transform(X)

# from sklearn.linear_model import LinearRegression
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import r2_score,mean_squared_error

# X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

# model=RandomForestRegressor()
# model.fit(X_train,y_train)

# y_pred=model.predict(X_test)
# r2_score(y_test,y_pred)

# import joblib
# joblib.dump(model,"Linear.pkl")

# """# Feature Importance

# #Task
# #1 Hyper parameter tuning-Grid search,Random search
# #2 K-folding
# #3 feature importance
# #4 R2 near to 1
# #5 2 algrithms apply save the pkl file
# """

# model=RandomForestRegressor()
# model.fit(X_train,y_train)

# y_pred=model.predict(X_test)
# r2_score(y_test,y_pred)

# import joblib
# joblib.dump(model,"Random-Forest-model.pkl")

