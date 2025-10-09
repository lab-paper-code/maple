import os
import ast
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score
)
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
)
from sklearn.neighbors import KNeighborsClassifier

from catboost import CatBoostClassifier

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def filter_by_label_count(data, label_col, threshold=100):
    counts = data[label_col].value_counts()
    valid_labels = counts[counts >= threshold].index
    return data[data[label_col].isin(valid_labels)].copy()

class TimeSeriesDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = torch.tensor(self.sequences[idx], dtype=torch.float32).unsqueeze(-1)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return seq, label

def pad_collate(batch):
    sequences, labels = zip(*batch)
    lengths = [len(seq) for seq in sequences]
    padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    return padded, torch.tensor(labels), torch.tensor(lengths)

class GRUClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        return self.fc(h[-1])

class CNNClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x, lengths):
        x = x.permute(0, 2, 1)
        x = self.conv(x).squeeze(-1)
        return self.fc(x)

class BiLSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.rnn = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.rnn(packed)
        h_cat = torch.cat((h[0], h[1]), dim=-1)
        return self.fc(h_cat)

class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=input_dim, nhead=1)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x, lengths):
        x = x.permute(1, 0, 2)
        out = self.transformer(x).mean(dim=0)
        return self.fc(out)

class CNNLSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.conv = nn.Conv1d(input_dim, 32, kernel_size=3, padding=1)
        self.rnn = nn.LSTM(32, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, lengths):
        x = x.permute(0, 2, 1)
        x = torch.relu(self.conv(x)).permute(0, 2, 1)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.rnn(packed)
        return self.fc(h[-1])

class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=2, dilation=2),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)

class TCNClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.tcn = TCNBlock(input_dim, 64)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x, lengths):
        x = x.permute(0, 2, 1)
        x = self.tcn(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x)

class MALSTMFCN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, 64, batch_first=True)
        self.attn = nn.Sequential(
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
            nn.Softmax(dim=1)
        )
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        alpha = self.attn(out)
        context = (alpha * out).sum(dim=1)
        return self.fc(context)
    


def train_model(model, train_loader, test_loader, num_epochs=5):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for _ in range(num_epochs):
        model.train()
        for X_batch, y_batch, lengths in train_loader:
            X_batch, y_batch, lengths = X_batch.to(device), y_batch.to(device), lengths.to(device)
            pred = model(X_batch, lengths)
            loss = criterion(pred, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch, lengths in test_loader:
            X_batch, y_batch, lengths = X_batch.to(device), y_batch.to(device), lengths.to(device)
            preds = model(X_batch, lengths)

            assert y_batch.max() < preds.shape[1], f"ERROR: y_batch.max(): {y_batch.max()}, pred.shape: {preds.shape}"

            all_preds.extend(torch.argmax(preds, dim=1).cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)

    return acc, f1, precision, recall


def evaluate_dl_ml_models(df):


    segment_columns = [f'segment_{i}' for i in range(7)]
    label_columns = [f'segment_{i}_label' for i in range(7)]

    for col in segment_columns:
        df[col] = df[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

    

    all_results = []
    model_dict = {
        "GRU": GRUClassifier,
        "CNN": CNNClassifier,
        "BiLSTM": BiLSTMClassifier,
        "Transformer": TransformerClassifier,
        "CNN-LSTM": CNNLSTMClassifier,
        "TCN": TCNClassifier,
        "MALSTM-FCN": MALSTMFCN
    }

    for segment in range(7):
        segment_col = f'segment_{segment}'
        label_col = f'segment_{segment}_label'
        filtered_df = filter_by_label_count(df, label_col)

        X = filtered_df[segment_col].tolist()
        y = filtered_df[label_col].tolist()

        le = LabelEncoder()
        y_all = le.fit_transform(filtered_df[label_col])
        X_all = filtered_df[segment_col].tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=0.2, stratify=y_all, random_state=42
        )

        train_loader = DataLoader(
            TimeSeriesDataset(X_train, y_train),
            batch_size=64,
            shuffle=True,
            collate_fn=pad_collate
        )
        test_loader = DataLoader(
            TimeSeriesDataset(X_test, y_test),
            batch_size=64,
            shuffle=False,
            collate_fn=pad_collate
        )

        num_classes = len(le.classes_)

        for model_name, model_cls in model_dict.items():
            if 'hidden_dim' in model_cls.__init__.__code__.co_varnames:
                model = model_cls(input_dim=1, hidden_dim=64, num_classes=num_classes)
            else:
                model = model_cls(input_dim=1, num_classes=num_classes)

            acc, f1, precision, recall = train_model(model, train_loader, test_loader)
            all_results.append({
                "segment": segment,
                "model": model_name,
                "accuracy": acc,
                "f1_score": f1,
                "precision": precision,
                "recall": recall
            })
            print(f"[Segment {segment}] {model_name} -> "
                f"ACC: {acc:.4f}, F1: {f1:.4f}, "
                f"Precision: {precision:.4f}, Recall: {recall:.4f}")

    result_df = pd.DataFrame(all_results)
    print(result_df[[
            "segment","model","accuracy","f1_score","precision",
            "recall"]].to_string(index=False))





    num_seg = 7
    segment_names = [f"segment_{i}" for i in range(num_seg)]
    results = {}

    def safe_parse(x):
        if isinstance(x, str):
            return eval(x)
        return x

    for segment in segment_names:
        label_col = f"{segment}_label"

        segment_df = df[df[label_col] != -1].copy()

        minimum_num_label = 10

        label_counts = segment_df[label_col].value_counts()
        valid_labels = label_counts[label_counts > minimum_num_label].index
        segment_df = segment_df[segment_df[label_col].isin(valid_labels)]

        if segment_df.empty:
            print(f"{segment} LABEL X")
            continue

        X = segment_df[segment].apply(safe_parse).tolist()
        y = segment_df[label_col].values

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42)
        X_valid, X_test, y_valid, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

        catboost = CatBoostClassifier(verbose=0, random_state=42)
        rf = RandomForestClassifier(random_state=42)
        et = ExtraTreesClassifier(random_state=42)
        knn = KNeighborsClassifier()

        ensemble = VotingClassifier(
            estimators=[('cat', catboost), ('rf', rf), ('et', et), ('knn', knn)],
            voting='soft'
        )

        models = {
            "CatBoost": catboost,
            "RandomForest": rf,
            "ExtraTrees": et,
            "KNN": knn,
            "Ensemble": ensemble
        }

        segment_result = {}

        for name, model in models.items():
            print(f"MODEL: {name}")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            metrics = {
                "accuracy": accuracy_score(y_test, y_pred),
                "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
                "f1_macro": f1_score(y_test, y_pred, average='macro'),
                "f1_weighted": f1_score(y_test, y_pred, average='weighted'),
                "precision_macro": precision_score(y_test, y_pred, average='macro', zero_division=0),
                "precision_weighted": precision_score(y_test, y_pred, average='weighted', zero_division=0),
                "recall_macro": recall_score(y_test, y_pred, average='macro'),
                "recall_weighted": recall_score(y_test, y_pred, average='weighted'),
            }
            
            segment_result[name] = metrics

        results[segment] = segment_result

    import pprint
    for seg, model_metrics in results.items():
        print(f"\n=== RESULT: {seg} ===")
        pprint.pprint(model_metrics)



    all_rows = []

    for seg, model_metrics in results.items():
        for model_name, metric in model_metrics.items():
            row = {
                'segment': seg,
                'model': model_name,
                **metric
            }
            all_rows.append(row)

    result_df = pd.DataFrame(all_rows)
    print(result_df[['segment', 'model',"accuracy", "f1_macro", "precision_macro", "recall_macro"]])