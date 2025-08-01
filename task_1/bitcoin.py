import requests
import pandas as pd
from sklearn.discriminant_analysis import StandardScaler
from sqlalchemy import create_engine

def extract()-> dict:
    """ This API extracts data from
    https://api.coingecko.com/api/v3/coins/bitcoin
    """
    API_URL = "https://api.coingecko.com/api/v3/coins/markets?vs_currency=usd"
    data = requests.get(API_URL).json()
    return data

def transform(data:dict) -> pd.DataFrame:
    """ Transforms the dataset into desired structure and filters"""
    df = pd.DataFrame(data)
    print(f"Total Number of cryptocurrencies from API {len(data)}")
    df = df[df["name"].str.contains("Bitcoin")]
    print(f"Number of cryptocurrencies related to Bitcoin {len(df)}")
    df['id'] = [','.join(map(str, l)) for l in df['id']]
    df['image'] = [','.join(map(str, l)) for l in df['image']]
    df = df.reset_index(drop=True)
    return df[["id","symbol","name","current_price","market_cap","total_volume"]]

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """ Preprocesses numerical features using StandardScaler """
    # Create a copy of the dataframe to avoid modifying the original
    df_processed = df.copy()
    
    # Select numerical columns for scaling
    numerical_columns = ["current_price", "market_cap", "total_volume"]
    
    # Initialize StandardScaler
    scaler = StandardScaler()
    
    # Scale numerical features
    df_processed[numerical_columns] = scaler.fit_transform(df[numerical_columns])
    
    # Add suffix to scaled columns
    scaled_columns = [col + "_scaled" for col in numerical_columns]
    df_processed = df_processed.rename(columns=dict(zip(numerical_columns, scaled_columns)))
    
    # Keep original columns and add scaled columns
    return df_processed[["id", "symbol", "name"] + scaled_columns]

def load(df: pd.DataFrame) -> None:
    """ Loads data into a sqllite database"""
    disk_engine = create_engine('sqlite:///my_bitcoin_data.db')
    df.to_sql('crypto_data', disk_engine, if_exists='replace')

# %%
data = extract()
df = transform(data)
load(df)



#engine = create_engine('sqlite:///my_bitcoin_data.db')

#df_loaded = pd.read_sql('SELECT * FROM crypto_data', con=engine)

#print(df_loaded.head())

if __name__ == "__main__":
    # Extract and transform data
    data = extract()
    df = transform(data)
    
    # Preprocess data
    df_processed = preprocess(df)
    
    # Load processed data to database
    load(df_processed)
    
    # Verify loaded data
    engine = create_engine('sqlite:///my_bitcoin_data.db')
    df_loaded = pd.read_sql('SELECT * FROM crypto_data', con=engine)
    
    print("\nProcessed DataFrame with scaled features:")
    print(df_loaded.head())

