import streamlit as st
import folium
from streamlit_folium import st_folium
import pandas as pd
import numpy as np

from train import train_model
@st.cache_resource
def load_model():
    return train_model()



st.set_page_config(
    page_title="House Price Prediction Apps"
    ,layout="wide"
)

if "location" not in st.session_state:
    st.session_state.location = [47.6062, -122.3321]


def update_location():
    clicked = st.session_state["house_map"].get("last_clicked")

    if clicked:
        st.session_state.location = [
            clicked["lat"],
            clicked["lng"]
        ]



with st.container():
    st.title("House Price Prediction Apps",anchor=False,text_alignment="center")
    st.subheader("King County, Washington DC, USA",anchor=False,text_alignment="center")
    
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.image("asset/HOME_KC_1.jpg", use_container_width=True)


with st.container(border=True):
    st.write("Please input your house properties")
    col1,col2=st.columns([1,1])
    with col1:
        bedroom=st.number_input("Bedrooms",step=1)
        bathroom=st.number_input("Bathrooms",step=1)
        sqftliv=st.number_input("Building Area")
    with col2:
        sqftlot=st.number_input("Land Area")
        floor=st.number_input("Numnber of Floor",step=1)
        grade=st.number_input("Grade")
    st.divider()
    view=st.slider("View Value of The House",step=1,min_value=0,max_value=4)
    st.divider()
    st.write("Please pin your house location")
    m=folium.Map(
        location=[47.6062, -122.3321],
        zoom_start=11
    )
    
    fg = folium.FeatureGroup()
    
    folium.Marker(
        location=st.session_state.location,
        tooltip="House Location",
        icon=folium.Icon(color="red", icon="home")
    ).add_to(fg)

    st_folium(
        m,
        key="house_map"
        ,height=400
        ,use_container_width=True
        ,feature_group_to_add=fg
        ,returned_objects=["last_clicked"]
        ,on_change=update_location
    )
    
    lat,long=st.session_state.location

    c1,c2=st.columns(2)
    
    c1.metric("Latitude", f"{lat:.6f}")
    c2.metric("Longitude", f"{long:.6f}")

    submit=st.button(
        "Predict House Price",
        use_container_width=True,
        type="primary"
    )

if submit:
    model = load_model()
    user_data=pd.DataFrame({
        "bedrooms": [bedroom],
        "bathrooms": [bathroom],
        "sqft_living": [sqftliv * 10.7639],
        "sqft_lot": [sqftlot * 10.7639],
        "floors": [floor],
        "grade": [grade],
        "view": [view],
        "lat": [lat],
        "long": [long]
    })
    
    user_data = user_data[model.feature_names_in_]
    prediction=model.predict(user_data)[0]

    st.divider()
    
    st.metric(
        "Estimated House Price",
        f"$ {prediction:,.2f}"
    )
    data = pd.read_csv("kc_house_data.csv")

    nearby = data[
        (abs(data["lat"] - lat) < 0.05) &
        (abs(data["long"] - long) < 0.05) &
        (abs(data["bedrooms"] - bedroom) <= 1) &
        (abs(data["grade"] - grade) <= 1) &
        (data["sqft_living"].between(
            sqftliv * 10.7639 * 0.7,
            sqftliv * 10.7639 * 1.3
        ))
    ]

    st.subheader("Comparable Properties", anchor=False)

    if not nearby.empty:

        st.write("Number of similar houses:", len(nearby))

        c1, c2, c3 = st.columns(3)

        c1.metric("Minimum Price", f"${nearby['price'].min():,.2f}")
        c2.metric("Median Price", f"${nearby['price'].median():,.2f}")
        c3.metric("Maximum Price", f"${nearby['price'].max():,.2f}")

    else:
        st.warning("No comparable properties found.")
        
    
    
