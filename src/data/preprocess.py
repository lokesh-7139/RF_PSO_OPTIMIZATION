import pandas as pd

def load_and_clean_data(config):
    df = pd.read_excel(config["data"]["input_path"])

    df.to_csv(config["data"]["processed_path"], index=False)

    df['R1'] = df['R1'].astype(str).str.replace(r"[^\d\.]", "", regex=True)
    df['R1'] = pd.to_numeric(df['R1'], errors='coerce')

    df = df.dropna(subset=['R1'])

    return df


def split_features_targets(df):
    X = df.drop(columns=["Output Power", "Output Frequency"])
    y = df[["Output Power", "Output Frequency"]]
    return X, y