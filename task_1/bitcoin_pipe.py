import requests
import pandas as pd
from sqlalchemy import create_engine
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def extract() -> list:
    """Extracts data from CoinGecko cryptocurrency API."""
    API_URL = "https://api.coingecko.com/api/v3/coins/markets?vs_currency=usd"
    response = requests.get(API_URL)
    response.raise_for_status()
    return response.json()

def transform(data: list) -> pd.DataFrame:
    """Transforms raw JSON data into structured pandas DataFrame."""
    df = pd.DataFrame(data)
    print(f"Total cryptocurrencies fetched: {len(df)}")

    # Filter: Only Bitcoin-related coins
    df = df[df["name"].str.contains("Bitcoin")]
    print(f"Bitcoin-related coins: {len(df)}")

    # Select relevant features
    df = df[["id", "symbol", "name", "current_price", "market_cap", "total_volume"]]
    df = df.reset_index(drop=True)

    return df

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocesses numeric columns using sklearn pipeline."""
    numeric_features = ["current_price", "market_cap", "total_volume"]

    # Pipeline: Impute missing values and scale
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_transformer, numeric_features)],
        remainder="passthrough"  # Keep non-numeric columns
    )

    processed_array = preprocessor.fit_transform(df)

    # Rebuild into DataFrame
    processed_df = pd.DataFrame(processed_array, columns=numeric_features + ["id", "symbol", "name"])
    return processed_df

def load(df: pd.DataFrame):
    """Loads the cleaned DataFrame into an SQLite database."""
    engine = create_engine("sqlite:///my_bitcoin_2_pipe.db")
    df.to_sql("crypto_data", con=engine, if_exists="replace", index=False)
    print("Data successfully loaded into SQLite.")

def main():
    raw_data = extract()
    transformed_df = transform(raw_data)
    preprocessed_df = preprocess(transformed_df)
    load(preprocessed_df)

    # Optional: View the data
   # engine = create_engine("sqlite:///my_bitcoin_2_pipe.db")
    df_loaded = pd.read_sql("SELECT * FROM crypto_data", con=engine)
    print(df_loaded.head())

if __name__ == "__main__":
    main()
