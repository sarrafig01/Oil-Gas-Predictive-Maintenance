from sklearn.preprocessing import StandardScaler

def preprocess_data(df):
    X = df[['temperature', 'pressure', 'vibration']]
    y = df['failure']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y
