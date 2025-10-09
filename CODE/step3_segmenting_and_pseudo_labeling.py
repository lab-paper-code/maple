import ruptures as rpt
import numpy as np
import pandas as pd
import networkx as nx
from tqdm import tqdm
import gower  

def normalize_sequence(seq, target_len=100):
    if len(seq) == target_len:
        return seq
    idx = np.linspace(0, len(seq) - 1, target_len).astype(int)
    return [seq[i] for i in idx]

def build_markov_transition_matrix(seq, n_states=10):
    seq = np.array(seq)
    if len(set(seq)) <= 1:
        return np.zeros((n_states, n_states))
    
    seq_scaled = (seq - np.min(seq)) / (np.max(seq) - np.min(seq) + 1e-8)
    seq_discrete = np.floor(seq_scaled * n_states).astype(int)
    seq_discrete = np.clip(seq_discrete, 0, n_states - 1)

    matrix = np.zeros((n_states, n_states))
    for i in range(len(seq_discrete) - 1):
        curr, next_ = seq_discrete[i], seq_discrete[i + 1]
        matrix[curr, next_] += 1

    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    matrix /= row_sums
    return matrix

def segment_and_pseudo_label(df):

    device_groups = df.groupby('device')
    sequences = []
    for _, group in device_groups:
        seq = group.sort_values('create_dt')['cluster'].to_numpy()
        if len(seq) == 288:
            _, counts = np.unique(seq, return_counts=True)
            dominant_ratio = counts.max() / len(seq)
            if dominant_ratio < 0.8:
                sequences.append(seq)

    sequence_array = np.array(sequences)  

    mean_sequence = sequence_array.mean(axis=0).reshape(-1, 1)  

    model = rpt.Binseg(model='rbf').fit(mean_sequence)

    n_bkps = 10
    change_points = model.predict(n_bkps=n_bkps)

    filtered_change_points = []
    prev_idx = 0
    threshold = 0.2

    for cp in change_points:
        segment_mean_before = mean_sequence[prev_idx:cp].mean()
        segment_mean_after = mean_sequence[cp:].mean()
        diff = abs(segment_mean_after - segment_mean_before)
        
        if diff >= threshold:
            filtered_change_points.append(cp)
        
        prev_idx = cp 

    change_stats = []

    for cp in filtered_change_points:
        change_count = 0
        total_count = 0

        for seq in sequence_array:  
            if cp >= 1 and cp < len(seq): 
                prev = seq[cp - 1]
                curr = seq[cp]
                total_count += 1
                if prev != curr:
                    change_count += 1

        change_ratio = change_count / total_count

        minutes = cp * 5
        hour = minutes // 60
        minute = minutes % 60
        time_str = f"{hour:02d}:{minute:02d}"

        change_stats.append({
            'change_point_index': cp,
            'change_time': time_str,
            'change_ratio': change_ratio,
            'num_changed': change_count,
            'num_total': total_count
        })

    change_stats_df = pd.DataFrame(change_stats)
    cpd_index = list(change_stats_df['change_point_index'])

    pivot_df = (
        df
        .sort_values(['device', 'create_dt'])  
        .groupby('device')['cluster']
        .apply(list)
        .apply(pd.Series)
        .reset_index()
    )

    pivot_df.columns = ['device'] + list(range(288))

    cut_points = sorted(change_stats_df['change_point_index'].tolist())
    cut_points = [0] + cut_points + [288] 

    segmented_data = []

    for _, row in pivot_df.iterrows():
        device_id = row['device']
        full_seq = row.iloc[1:].to_numpy()  
        
        segments = {}
        for i in range(len(cut_points) - 1):
            start = cut_points[i]
            end = cut_points[i + 1]
            segments[f'segment_{i}'] = full_seq[start:end].tolist()

        segments['device'] = device_id
        segmented_data.append(segments)

    segmented_df = pd.DataFrame(segmented_data)


    def gower_labeling(segmented_df, seg_col, threshold=0.3):
        sequences = []
        device_ids = []

        for _, row in segmented_df.iterrows():
            seq = row[seg_col]
            if isinstance(seq, list) and len(seq) >= 2 and set(seq) != {-1}:
                sequences.append(seq)
                device_ids.append(row['device'])

        print(f"[{seg_col}] : {len(sequences)} sequences")

        if len(sequences) == 0:
            segmented_df[f"{seg_col}_label"] = -1
            return segmented_df

        normalized_sequences = [normalize_sequence(seq, target_len=100) for seq in sequences]

        seq_df = pd.DataFrame(normalized_sequences)

        dist_matrix = gower.gower_matrix(seq_df)

        G = nx.Graph()
        for i, dev in enumerate(device_ids):
            G.add_node(dev)

        for i in tqdm(range(len(device_ids))):
            for j in range(i + 1, len(device_ids)):
                if dist_matrix[i, j] <= threshold:
                    G.add_edge(device_ids[i], device_ids[j])

        groups = list(nx.connected_components(G))
        device_to_group = {
            device: group_id
            for group_id, group in enumerate(groups)
            for device in group
        }

        label_col = f"{seg_col}_label"
        segmented_df[label_col] = segmented_df['device'].map(device_to_group).fillna(-1).astype(int)
        return segmented_df


    segment_cols = [col for col in df.columns if col.startswith("segment_") and not col.endswith('_label')]

    for seg_col in segment_cols:
        segmented_df = gower_labeling(segmented_df, seg_col, threshold=1)
    return segmented_df