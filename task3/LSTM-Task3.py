import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import confusion_matrix
import torch


tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
bert_model = AutoModel.from_pretrained('distilbert-base-uncased')
bert_model.eval()


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
bert_model.to(device)
def labels_to_binary(series):
    return series.str.lower().map({'positive': 1, 'negative': 0}).astype(int)

def get_bert_embeddings(texts, batch_size=32):
    embeddings = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):

            batch_texts = texts[i:i + batch_size].tolist()

            inputs = tokenizer(batch_texts, padding=True, truncation=True,
                               max_length=128, return_tensors='pt')

            inputs = {k: v.to(device) for k, v in inputs.items()}  
            outputs = bert_model(**inputs)
            batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.append(batch_embeddings)


    return np.vstack(embeddings)


pickle_path = "processed_reviews.pkl"
csv_path = "IMDB Dataset.csv"

df_pkl = pd.read_pickle(pickle_path)
df_csv = pd.read_csv(csv_path)

df_pkl['label'] = labels_to_binary(df_pkl['sentiment'])
df_csv['label'] = labels_to_binary(df_csv['sentiment'])


def prepare_dataset(df, dataset_name="dataset"):

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df['review'].astype(str).values,
        df['label'].values,
        test_size=0.2,
        random_state=42,
        stratify=df['label'].values
    )

    X_train_emb = get_bert_embeddings(X_train_raw)
    X_test_emb = get_bert_embeddings(X_test_raw)
    X_train_emb = X_train_emb.reshape(X_train_emb.shape[0], 1, X_train_emb.shape[1])
    X_test_emb = X_test_emb.reshape(X_test_emb.shape[0], 1, X_test_emb.shape[1])

    return {
        "X_train": X_train_emb, "X_test": X_test_emb,
        "y_train": y_train, "y_test": y_test
    }


data_pkl = prepare_dataset(df_pkl, "pickle")
data_csv = prepare_dataset(df_csv, "csv")


def build_lstm(input_dim=768):
    model = Sequential([
        LSTM(128, input_shape=(1, input_dim)),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


def train_and_eval(data, name):
    X_train = data['X_train'];
    X_test = data['X_test']
    y_train = data['y_train'];
    y_test = data['y_test']
    model = build_lstm()
    es = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True, verbose=1)
    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        batch_size=16,
        epochs=6,
        callbacks=[es],
        verbose=2
    )

    preds_proba = model.predict(X_test, batch_size=32).ravel()
    preds = (preds_proba >= 0.5).astype(int)
    acc = accuracy_score(y_test, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average='binary', zero_division=0)

    print(f"{name} test results -> acc: {acc:.4f}, prec: {prec:.4f}, rec: {rec:.4f}, f1: {f1:.4f}")
    return {
        "model": model, "history": history,
        "X_test": X_test, "y_test": y_test, "preds": preds,
        "metrics": {"acc": acc, "prec": prec, "rec": rec, "f1": f1}
    }


res_pkl = train_and_eval(data_pkl, "preprocessed_dataset")
res_csv = train_and_eval(data_csv, "raw_dataset")

print("preprocessed Data")
tn_pkl, fp_pkl, fn_pkl, tp_pkl = confusion_matrix(res_pkl['y_test'], res_pkl['preds']).ravel()
fpr_pkl = fp_pkl / (fp_pkl + tn_pkl)
fnr_pkl = fn_pkl / (fn_pkl + tp_pkl)
recall_pkl = tp_pkl / (tp_pkl + fn_pkl)
print(f"Precision: {res_pkl['metrics']['prec']:.4f}")
print(f"Recall: {recall_pkl:.4f}")
print(f"F1-Score: {res_pkl['metrics']['f1']:.4f}")
print(f"FPR: {fpr_pkl:.4f}")
print(f"FNR: {fnr_pkl:.4f}")

print("raw data")
tn_csv, fp_csv, fn_csv, tp_csv = confusion_matrix(res_csv['y_test'], res_csv['preds']).ravel()
fpr_csv = fp_csv / (fp_csv + tn_csv)
fnr_csv = fn_csv / (fn_csv + tp_csv)
recall_csv = tp_csv / (tp_csv + fn_csv)
print(f"Precision: {res_csv['metrics']['prec']:.4f}")
print(f"Recall: {recall_csv:.4f}")
print(f"F1-Score: {res_csv['metrics']['f1']:.4f}")
print(f"FPR: {fpr_csv:.4f}")
print(f"FNR: {fnr_csv:.4f}")
