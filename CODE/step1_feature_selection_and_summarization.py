import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.impute import KNNImputer

DATA_PATH = '/path'
SAVE_PATH = '/path/dataset.parquet'

df = pd.read_parquet(DATA_PATH, engine='fastparquet')

df['time'] = df['time'] + pd.Timedelta(hours=9)

df = df[(df['time'].dt.month == 8) & 
                        (df['time'].dt.year == 2023) & 
                        (df['time'].dt.day == 1)]

target_features = ['target_feature']
df_copy = df.copy()
categorical_cols = df_copy.select_dtypes(include=['object', 'category']).columns.tolist()

le_dict = {}
for col in categorical_cols:
    le = LabelEncoder()
    try:
        df_copy[col] = le.fit_transform(df_copy[col].astype(str))
        le_dict[col] = le
    except:
        print(f"Encoding failed for column: {col}")

X = df_copy.drop(columns=target_features)
X = df_copy.drop(columns=['create_dt'])
y = df_copy[target_features]

rf_multi = MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42))
rf_multi.fit(X, y)

rf_importances = np.mean(
    [model.feature_importances_ for model in rf_multi.estimators_],
    axis=0
)
rf_importance_series = pd.Series(rf_importances, index=X.columns).sort_values(ascending=False)
top_rf_features = rf_importance_series.head(30).index.tolist()

spearman_scores = []
for target in target_features:
    try:
        corr = df_copy.corr(method='spearman')[target].drop(target_features, errors='ignore')
        spearman_scores.append(corr.abs())
    except:
        print(f"Spearman correlation failed for: {target}")

mean_spearman_corr = pd.concat(spearman_scores, axis=1).mean(axis=1)
spearman_sorted = mean_spearman_corr.sort_values(ascending=False)
top_spearman_features = spearman_sorted.head(30).index.tolist()

selected_features = list(set(top_rf_features).intersection(set(top_spearman_features)))
X_selected = df_copy[selected_features]

df = df[selected_features]

numeric_cols = df.select_dtypes(include=['number']).columns.tolist()

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

START = 'start_date'
END = 'end_date'
FREQ = '5T'

start_time = pd.Timestamp(START)
end_time = pd.Timestamp(END)
time_index = pd.date_range(start=start_time, end=end_time, freq=FREQ) 

def resample_device_data(device_df):
    device_df = device_df.set_index('time')
    resampled = device_df.resample(FREQ).first()
    resampled = resampled.reindex(time_index)
    return resampled

resampled_dfs = []

for device_id, group in df.groupby('device'):
    device_resampled = resample_device_data(group)
    device_resampled['device'] = device_id
    device_resampled['time'] = device_resampled.index 
    resampled_dfs.append(device_resampled)

final_df = pd.concat(resampled_dfs).reset_index(drop=True)

cols = ['device', 'time'] + [col for col in final_df.columns if col not in ['device', 'time']]
final_df = final_df[cols]

expected_len = 288
max_missing = expected_len * 0.5 

missing_counts = final_df.groupby('device').apply(
    lambda x: x.isnull().sum(axis=1).gt(0).sum()
)

valid_devices = missing_counts[missing_counts <= max_missing].index

filtered_df = final_df[final_df['device'].isin(valid_devices)].reset_index(drop=True)

numeric_cols = filtered_df.select_dtypes(include='number').columns.difference(['device'])

def iqr_outlier_to_nan(df, columns):
    df = df.copy()
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        df.loc[(df[col] < lower_bound) | (df[col] > upper_bound), col] = np.nan
    return df

filtered_df_iqr = iqr_outlier_to_nan(filtered_df, numeric_cols)

imputer = KNNImputer(n_neighbors=5, weights="uniform")
imputed_numeric_array = imputer.fit_transform(filtered_df_iqr[numeric_cols])
imputed_numeric_df = pd.DataFrame(imputed_numeric_array, columns=numeric_cols, index=filtered_df.index)

categorical_cols = filtered_df.select_dtypes(include=['object', 'category']).columns
imputed_categorical_df = (
    filtered_df[categorical_cols]
    .fillna(method='ffill')
    .fillna(method='bfill')
)

non_impute_cols = filtered_df.columns.difference(numeric_cols)
final_imputed_df = pd.concat([filtered_df_iqr[non_impute_cols], imputed_numeric_df], axis=1)
final_imputed_df = final_imputed_df[filtered_df.columns]  
final_imputed_df[categorical_cols] = imputed_categorical_df

final_imputed_df.to_parquet(f'{SAVE_PATH}')