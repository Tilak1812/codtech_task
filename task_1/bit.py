import requests
import pandas as pd
from sqlalchemy import create_engine
from sklearn.preprocessing import StandardScaler
import streamlit as st
import plotly.express as px

def extract() -> dict:
    """ This API extracts data from
    https://api.coingecko.com/api/v3/coins/markets?vs_currency=usd
    """
    API_URL = "https://api.coingecko.com/api/v3/coins/markets?vs_currency=usd"
    data = requests.get(API_URL).json()
    return data

def transform(data: dict) -> pd.DataFrame:
    """ Transforms the dataset into desired structure and filters"""
    df = pd.DataFrame(data)
    print(f"Total Number of cryptocurrencies from API {len(data)}")
    df = df[df["name"].str.contains("Bitcoin")]
    print(f"Number of cryptocurrencies related to Bitcoin {len(df)}")
    df['id'] = [','.join(map(str, l)) if isinstance(l, list) else str(l) for l in df['id']]
    df['image'] = [','.join(map(str, l)) if isinstance(l, list) else str(l) for l in df['image']]
    df = df.reset_index(drop=True)
    return df[["id", "symbol", "name", "current_price", "market_cap", "total_volume"]]

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """ Preprocesses numerical features using StandardScaler """
    df_processed = df.copy()
    numerical_columns = ["current_price", "market_cap", "total_volume"]
    scaler = StandardScaler()
    df_processed[numerical_columns] = scaler.fit_transform(df[numerical_columns])
    scaled_columns = [col + "_scaled" for col in numerical_columns]
    df_processed = df_processed.rename(columns=dict(zip(numerical_columns, scaled_columns)))
    return df_processed[["id", "symbol", "name"] + scaled_columns]

def load(df: pd.DataFrame) -> None:
    """ Loads data into a sqllite database"""
    disk_engine = create_engine('sqlite:///my_bitcoin_data.db')
    df.to_sql('crypto_data', disk_engine, if_exists='replace')

def create_frontend():
    """ Creates a Streamlit frontend to display the data """
    st.title("Bitcoin Cryptocurrency Dashboard")
    
    # Load data from SQLite database
    engine = create_engine('sqlite:///my_bitcoin_data.db')
    df_loaded = pd.read_sql('SELECT * FROM crypto_data', con=engine)
    
    # Display raw data
    st.subheader("Bitcoin Data (Scaled Features)")
    st.dataframe(df_loaded)
    
    # Create a bar chart for scaled features
    st.subheader("Scaled Feature Comparison")
    fig = px.bar(
        df_loaded,
        x="name",
        y=["current_price_scaled", "market_cap_scaled", "total_volume_scaled"],
        barmode="group",
        title="Scaled Bitcoin Metrics",
        labels={
            "value": "Scaled Value",
            "variable": "Metric",
            "name": "Cryptocurrency"
        }
    )
    st.plotly_chart(fig)

# Main execution
if __name__ == "__main__":
    # Extract, transform, preprocess, and load data
    data = extract()
    df = transform(data)
    df_processed = preprocess(df)
    load(df_processed)
    
    # Verify loaded data
    engine = create_engine('sqlite:///my_bitcoin_data.db')
    df_loaded = pd.read_sql('SELECT * FROM crypto_data', con=engine)
    
    print("\nProcessed DataFrame with scaled features:")
    print(df_loaded.head())
    
    # Run Streamlit frontend
    create_frontend()