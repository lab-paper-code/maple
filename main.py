import pandas as pd
from CODE.step2_cluster_label_sequence_generation import evaluate_clutering_methods
from CODE.step2_cluster_label_sequence_generation import overview_point_level_clustering_result
from CODE.step3_segmenting_and_pseudo_labeling import segment_and_pseudo_label
from CODE.step4_classification import evaluate_dl_ml_models

DATA_PATH = 'Dataset/HVAC_data.parquet'
df = pd.read_parquet(DATA_PATH, engine='fastparquet')

# =====================================================
# step2 clustering

# evaluate_clutering_methods(df)
cluster_df = overview_point_level_clustering_result(df)

# =====================================================
# step3 segment and pseudo labeling

segment_df = segment_and_pseudo_label(cluster_df)

# =====================================================
# step4 classification

evaluate_dl_ml_models(segment_df)