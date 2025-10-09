import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score, calinski_harabasz_score
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, Birch
from kmodes.kprototypes import KPrototypes
from sklearn.utils import resample
import warnings
from sklearn.decomposition import PCA
import time

models = ['K-Means','GMM', 'Birch','Agglomerative', 'DBSCAN']

def map_onoff(op):
    if 'OFF' in op:
        return 0
    elif 'ON' in op or 'On' in op:
        return 1
    
def map_opmode(mode) :
    if '냉방' in mode :
        return 1
    else:
        return 0

def map_windmode(wind) :
    if '약풍' in wind:
        return 1
    elif '중약' in wind:
        return 2
    elif '중풍' in wind:
        return 3
    elif '중강' in wind:
        return 4
    elif '강풍' or '강풍' in wind:
        return 5
    elif '자동' in wind:
        return 0
    else:
        return 0


def map_categorical(df):
    df['airstate_operation'] = df['airstate_operation'].map(map_onoff)
    df['airstate_opmode'] = df['airstate_opmode'].map(map_opmode)
    df['airstate_windstrength'] = df['airstate_windstrength'].map(map_windmode)



# Dunn index 
def dunn_index(X, labels):
    unique_clusters = np.unique(labels)
    centroids = np.array([X[labels == c].mean(axis=0) for c in unique_clusters])
    
    inter = np.min([np.linalg.norm(centroids[i] - centroids[j]) 
                    for i in range(len(unique_clusters)) for j in range(i+1, len(unique_clusters))])
    
    intra = np.max([np.max(np.linalg.norm(X[labels==c] - X[labels==c].mean(axis=0), axis=1)) 
                    for c in unique_clusters])
    
    return inter / intra

# SSE
def sse_score(X, labels):
    clusters = np.unique(labels)
    sse = 0
    for k in clusters:
        cluster_points = X[labels == k]
        centroid = cluster_points.mean(axis=0)
        sse += np.sum((cluster_points - centroid) ** 2)
    return sse


def calculate_clustering_metrics(model_name, model, runtime, X, labels, params):

    sampled_X, sampled_labels = resample(
        X, labels, n_samples=min(sample_size, len(X)), random_state=42
    )

    
    sse = sse_score(sampled_X, sampled_labels)
    silhouette = silhouette_score(sampled_X, sampled_labels)
    davies_bouldin = davies_bouldin_score(sampled_X, sampled_labels)
    calinski_harabasz = calinski_harabasz_score(sampled_X, sampled_labels)
    dunn_score = dunn_index(sampled_X, sampled_labels)
    

    print(f"{model_name:<15}\t{params:<15}\t{silhouette:<8.4f}\t{davies_bouldin:<15.4f}\t{calinski_harabasz:<18.4f}\t{sse:<10.2f}\t{dunn_score}\t{runtime:<10.4f}") 


# 군집화 방법에 따라 군집화 진행
def evaluate_clustering_with_params(model_name, X):
    """
    Evaluates clustering models with varying parameters and returns evaluation metrics.

    Args:
        model_name (str): The name of the clustering model ('K-Means', 'Agglomerative', 'DBSCAN', 'GMM').
        X (np.ndarray): The input data for clustering.

    Returns:
        dict: A dictionary containing evaluation metrics for each parameter value.
    """
    results = {}
    
    if model_name in ['K-Means','Agglomerative', 'GMM']:
        # Iterate through a range of n_clusters (e.g., 2 to 15)
        for n_clusters in range(2, 16):
            start_time = time.time()
            if model_name == 'K-Means':
                model = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
                labels = model.fit(X).labels_

            elif model_name == 'Agglomerative':
                model = AgglomerativeClustering(n_clusters=n_clusters)
                labels = model.fit(X).labels_

            elif model_name == 'GMM': # GMM
                model = GaussianMixture(n_components=n_clusters, random_state=42)
                model.fit(X)
                labels = model.predict(X)
                

            runtime = time.time() - start_time
            
            calculate_clustering_metrics(model_name, model, runtime, X, labels, n_clusters)

    elif model_name == 'Birch':
        for threshold in np.linspace(0.1, 1.0, 10):
            start_time = time.time()
            model = Birch(threshold=threshold)
            labels = model.fit_predict(X)
            runtime = time.time() - start_time

            calculate_clustering_metrics(model_name, model, runtime, X, labels, threshold)

    elif model_name == 'DBSCAN':
        for eps in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            start_time = time.time()
            model = DBSCAN(eps=eps, min_samples=5)
            labels = model.fit_predict(X)
            runtime = time.time() - start_time
            
            # Remove noise points (label -1) and evaluate
            valid_indices = labels != -1
            X_valid = X[valid_indices]
            labels_valid = labels[valid_indices]

            calculate_clustering_metrics(model_name, model, runtime, X_valid, labels_valid, eps)

    return results




def evaluate_k_prototype(df):
    model_name='k-prototype'

    print(f"{'Model':<8}\t{'Params':<8}\t{'Silhouette':<8}\t{'Davies-Bouldin':<15}\t{'Calinski-Harabasz':<18}\t{'SSE':<10}\t{'Dunn':<10}\t{'Runtime (s)':<10}")

    num_features = ['airstate_humidity_current', 'airstate_tempstate_current', 'odu_air_temp', 'operationontime', 'target_low_pressure', 'current_high_pressure','airstate_tempstate_target', 'airstate_windstrength']
    cat_features = ['airstate_operation',  'airstate_opmode']

    X_num = df[num_features].values
    X_cat = df[cat_features].astype(str)

    std = MinMaxScaler()
    X_num_scaled = std.fit_transform(X_num)

    pca = PCA(n_components=2, random_state=42)
    X_num_pca = pca.fit_transform(X_num_scaled)

    sample_size = len(df)//100
    sample_size


    X = np.hstack([X_num_pca, X_cat])

    cat_idx = [X_num_pca.shape[1] + i for i in range(len(cat_features))]


    for k in range(2,16):
        start_time = time.time()
        kproto = KPrototypes(n_clusters=k, init='Cao', verbose=0, max_iter=20, random_state=42)
        labels = kproto.fit_predict(X, categorical=cat_idx)
        runtime = time.time() - start_time

        sampled_X, sampled_labels = resample(
            X_num_pca, labels, n_samples=min(sample_size, len(X)), random_state=42
        )


        if len(set(labels)) > 1:
            silhouette = silhouette_score(sampled_X, sampled_labels)
            davies_bouldin = davies_bouldin_score(sampled_X, sampled_labels)
            calinski_harabasz = calinski_harabasz_score(sampled_X, sampled_labels)
            dunn_score = dunn_index(sampled_X, sampled_labels)
            sse = sse_score(sampled_X, sampled_labels)
        else:
            silhouette, davies_bouldin, calinski_harabasz = np.nan, np.nan, np.nan

        print(f"{model_name:<15}\t{k:<15}\t{silhouette:<8.4f}\t{davies_bouldin:<15.4f}\t{calinski_harabasz:<18.4f}\t{sse:<10.2f}\t{dunn_score}\t{runtime:<10.4f}") 


# Table III result
def evaluate_clutering_methods(df):
    df_on = df[df['airstate_operation'] > 0]
    global sample_size
    sample_size = len(df_on)//100


    print(f"{'Model':<8}\t{'Params':<8}\t{'Silhouette':<8}\t{'Davies-Bouldin':<15}\t{'Calinski-Harabasz':<18}\t{'SSE':<10}\t{'Dunn':<10}\t{'Runtime (s)':<10}")

    std = MinMaxScaler()

    df_on = df[df['airstate_operation'] > 0]
    df_off = df[df['airstate_operation'] == 0]

    arr_df = np.array(df_on.iloc[:, 2:])
    scaled_df = std.fit_transform(arr_df)

    pca = PCA(n_components=2)
    X = pca.fit_transform(scaled_df).astype('float32')

    for name in models:
        evaluate_clustering_with_params(name, X)
    
    evaluate_k_prototype(df)

# =============================================================================================================================================================


def q1(x):
    return np.percentile(x, 25)

def q3(x):
    return np.percentile(x, 75)

def summarize_clusters(df, cluster_col="cluster", exclude_cols=None):
    if exclude_cols is None:
        exclude_cols = []
    
    # 분석 대상 컬럼 구분
    features = df.drop(columns=exclude_cols + [cluster_col])
    num_cols = features.select_dtypes(include=[np.number]).columns
    cat_cols = features.select_dtypes(exclude=[np.number]).columns
    
    summary = {}
    

    for col in num_cols:
        stats = (
            df.groupby(cluster_col)[col]
              .agg(["mean", "std", "median", q1, q3, "min", "max"])
        )

        formatted = pd.DataFrame()
        formatted["mean±std"] = stats["mean"].round(2).astype(str) + " ± " + stats["std"].round(2).astype(str)
        formatted["median"] = stats["median"].round(2)
        formatted["Q1/Q3"] = stats["q1"].round(2).astype(str) + " / " + stats["q3"].round(2).astype(str)
        formatted["Min/Max"] = stats["min"].round(2).astype(str) + " / " + stats["max"].round(2).astype(str)
        
        summary[col] = formatted.T 
    

    cat_summary = {}
    for col in cat_cols:
        counts = df.groupby([cluster_col, col]).size().unstack(fill_value=0)
        cat_summary[col] = counts
    
    return summary, cat_summary

# Table IV result
def overview_point_level_clustering_result(df):
    
    std = MinMaxScaler()

    df_on = df[df['airstate_operation'] > 0]
    df_off = df[df['airstate_operation'] == 0]

    arr_df = np.array(df_on.iloc[:, 2:])
    scaled_df = std.fit_transform(arr_df)

    pca = PCA(n_components=2)
    X = pca.fit_transform(scaled_df).astype('float32')


    model = KMeans(n_clusters=7, random_state=42, n_init='auto')
    df_on['cluster'] = model.fit(X).labels_
    df_off['cluster'] = -1
    result_df = pd.concat([df_on, df_off], ignore_index=True)

    summary_num, summary_cat = summarize_clusters(
        df_on, 
        cluster_col="cluster", 
        exclude_cols=["device_id_deidentification", "create_dt"]
    )


    for feature, table in summary_num.items():
        print(f"\nFeature: {feature}\n")
        print(table)
        
    for feature, table in summary_cat.items():
        print(f"\nCategorical Feature: {feature}\n")
        print(table)

    return result_df




