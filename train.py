import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error,mean_squared_error

from sklearn.ensemble import GradientBoostingRegressor

from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

from pathlib import Path

def train_model():

    BASE_DIR = Path(__file__).resolve().parent

    data = pd.read_csv(BASE_DIR / "kc_house_data.csv")
    features=[
        "bedrooms",
        "bathrooms"
        ,"sqft_living"
        ,"sqft_lot"
        ,"floors"
        ,"grade"
        ,"lat"
        ,"long"
        ,"view"
    ]
    train_data, test_data = train_test_split(data, test_size=0.1, random_state=20)

    target = "price"



    X_train=train_data[features]
    X_test=test_data[features]

    y_train=train_data[target]
    y_test=test_data[target]


    model=GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.6000000000000001,
        max_depth=3,
        random_state=20
    )
    model.fit(X_train,y_train)
    
    return model
