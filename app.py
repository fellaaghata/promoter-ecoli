"""
Aplikasi web: Deteksi promoter E. coli (KNN vs Random Forest)

Cara menjalankan:
    pip install -r requirements.txt
    streamlit run app.py

Jika folder model/ (hasil Langkah 10 di notebook) tidak ada, aplikasi akan
melatih model dari data UCI secara otomatis dengan pengaturan yang sama.
"""
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

SEED = 42
BASES = "acgt"
SEQ_LEN = 57
POSITIONS = list(range(-50, 0)) + list(range(1, 8))  # -50..-1, +1..+7 (tanpa 0)
POS_NAMES = [f"{p:+d}" for p in POSITIONS]
URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
       "molecular-biology/promoter-gene-sequences/promoters.data")
MODEL_DIR = "model"


def encode(seqs):
    """One-hot encoding: tiap nukleotida menjadi 4 fitur (a, c, g, t)."""
    X = np.zeros((len(seqs), SEQ_LEN * 4), dtype=np.int8)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s.lower()):
            X[i, j * 4 + BASES.index(ch)] = 1
    return X


@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv(URL, header=None, names=["class", "name", "seq"],
                     skipinitialspace=True)
    df["class"] = df["class"].str.strip()
    df["seq"] = df["seq"].astype(str).str.replace(r"\s+", "", regex=True).str.lower()
    return df


@st.cache_resource(show_spinner="Menyiapkan model...")
def load_models():
    """Muat model dari folder model/, atau latih ulang dari data UCI."""
    knn_path = os.path.join(MODEL_DIR, "knn.joblib")
    rf_path = os.path.join(MODEL_DIR, "rf.joblib")
    if os.path.exists(knn_path) and os.path.exists(rf_path):
        return {"KNN": joblib.load(knn_path), "Random Forest": joblib.load(rf_path)}

    df = load_data()
    X = encode(df["seq"].tolist())
    y = (df["class"] == "+").astype(int).values
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    grids = {
        "KNN": (KNeighborsClassifier(),
                {"n_neighbors": [1, 3, 5, 7, 9, 11, 13, 15],
                 "weights": ["uniform", "distance"],
                 "metric": ["hamming", "euclidean", "manhattan"]}),
        "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1),
                          {"n_estimators": [200],
                           "max_features": ["sqrt", 0.3],
                           "max_depth": [None, 10],
                           "min_samples_leaf": [1, 2]}),
    }
    models = {}
    for name, (est, grid) in grids.items():
        gs = GridSearchCV(est, grid, cv=inner, scoring="f1", n_jobs=-1).fit(X, y)
        models[name] = gs.best_estimator_
    return models


def validate(seq):
    seq = "".join(seq.split()).lower()
    if len(seq) != SEQ_LEN:
        return None, f"Panjang sekuens harus {SEQ_LEN} nukleotida (sekarang {len(seq)})."
    if not set(seq) <= set(BASES):
        return None, "Sekuens hanya boleh berisi huruf A, C, G, T."
    return seq, None


# ------------------------------------------------------------------ tampilan
st.set_page_config(page_title="Deteksi Promoter E. coli", page_icon="🧬")
st.title("🧬 Deteksi Promoter *E. coli*")
st.write("Tempel sekuens DNA sepanjang **57 nukleotida** (posisi -50 sampai +7, "
         "huruf A/C/G/T), lalu bandingkan prediksi **KNN** dan **Random Forest**.")

try:
    models = load_models()
except Exception as e:  # mis. tidak ada internet dan folder model/ tidak ada
    st.error("Model tidak dapat dimuat. Pastikan komputer terhubung ke internet "
             "(untuk mengunduh data UCI) atau sediakan folder model/ dari notebook.")
    st.caption(f"Detail: {e}")
    st.stop()

# Contoh sekuens dari dataset (jika data dapat diunduh)
examples = {}
try:
    data = load_data()
    examples["Contoh promoter"] = data.loc[data["class"] == "+", "seq"].iloc[0]
    examples["Contoh non-promoter"] = data.loc[data["class"] == "-", "seq"].iloc[0]
except Exception:
    pass

if "seq_input" not in st.session_state:
    st.session_state["seq_input"] = ""
if examples:
    cols = st.columns(len(examples))
    for col, (label, s) in zip(cols, examples.items()):
        if col.button(label):
            st.session_state["seq_input"] = s.upper()

seq_text = st.text_area("Sekuens DNA (57 nt)", key="seq_input", height=80)

if st.button("Prediksi", type="primary"):
    seq, err = validate(seq_text)
    if err:
        st.error(err)
    else:
        x = encode([seq])
        rows = []
        for name, m in models.items():
            p = float(m.predict_proba(x)[0, 1])
            rows.append({"Model": name,
                         "P(promoter)": round(p, 3),
                         "Prediksi": "Promoter" if p >= 0.5 else "Non-promoter"})
        st.subheader("Hasil prediksi")
        st.dataframe(pd.DataFrame(rows), hide_index=True)

        rf = models["Random Forest"]
        imp = pd.Series(rf.feature_importances_.reshape(SEQ_LEN, 4).sum(axis=1),
                        index=POS_NAMES)
        st.subheader("Posisi penting menurut Random Forest")
        st.bar_chart(imp)
        st.caption("Posisi di sekitar -35 dan -10 biasanya paling berpengaruh, "
                   "sesuai motif konsensus promoter.")

st.divider()
st.caption("Data: UCI Molecular Biology (Promoter Gene Sequences). "
           "Aplikasi ini untuk keperluan pembelajaran, bukan diagnosis.")
