
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import math
import joblib
import json

st.set_page_config(page_title="HAR RandomForest", layout="wide")
RANDOM_STATE = 42
BASE_PATH = Path(__file__).resolve().parent.parent / "UCI HAR Dataset"
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_DIR.mkdir(exist_ok=True)


def make_unique_feature_names(features: pd.Series) -> list:
    feature_names_unique = []
    counts = {}
    for name in features:
        if name not in counts:
            counts[name] = 0
            feature_names_unique.append(name)
        else:
            counts[name] += 1
            feature_names_unique.append(f"{name}__{counts[name]}")
    return feature_names_unique


@st.cache_data(show_spinner=False)
def load_data():
    features = pd.read_csv(BASE_PATH / "features.txt", sep=r"\s+", header=None, names=["index", "feature_name"])
    activity_labels = pd.read_csv(BASE_PATH / "activity_labels.txt", sep=r"\s+", header=None, names=["activity_id", "activity_name"])
    label_map = dict(zip(activity_labels["activity_id"], activity_labels["activity_name"]))
    feature_names_unique = make_unique_feature_names(features["feature_name"])

    def load_split(split: str):
        X = pd.read_csv(BASE_PATH / split / f"X_{split}.txt", sep=r"\s+", header=None, names=feature_names_unique)
        y = pd.read_csv(BASE_PATH / split / f"y_{split}.txt", sep=r"\s+", header=None, names=["activity_id"])
        y["activity"] = y["activity_id"].map(label_map)
        return X, y["activity"], feature_names_unique

    X_train_raw, y_train_labels, feature_names_unique = load_split("train")
    X_test_raw, y_test_labels, _ = load_split("test")

    ranking_path = Path("feature_importance_rankings.csv")
    if ranking_path.exists():
        top_features = pd.read_csv(ranking_path)["feature"].head(30).tolist()
    else:
        top_features = [
            "fBodyAcc-mad()-X",
            "tGravityAcc-mean()-X",
            "tGravityAcc-min()-X",
            "tBodyAcc-max()-X",
            "fBodyAccMag-mad()",
            "tBodyAcc-mad()-X",
            "tGravityAccMag-max()",
            "tBodyAcc-std()-X",
            "fBodyAcc-std()-X",
            "fBodyAccJerk-entropy()-X",
            "fBodyAcc-max()-X",
            "tGravityAcc-max()-X",
            "tBodyAccMag-max()",
            "tGravityAcc-max()-Y",
            "tGravityAcc-min()-Y",
            "fBodyAccMag-entropy()",
            "tGravityAcc-mean()-Y",
            "angle(Y,gravityMean)",
            "fBodyAccJerk-bandsEnergy()-1,8",
            "fBodyAccJerk-bandsEnergy()-1,16",
            "tBodyAccMag-mean()",
            "angle(X,gravityMean)",
            "tGravityAcc-energy()-X",
            "tGravityAcc-max()-Z",
            "tGravityAcc-arCoeff()-Z,2",
            "tGravityAcc-arCoeff()-Z,1",
            "tGravityAcc-arCoeff()-Z,3",
            "fBodyAcc-entropy()-X",
            "fBodyAcc-mean()-X",
            "tBodyAccJerk-std()-X",
        ]
    existing_top = [f for f in top_features if f in X_train_raw.columns]

    return {
        "X_train_raw": X_train_raw,
        "y_train_labels": y_train_labels,
        "X_test_raw": X_test_raw,
        "y_test_labels": y_test_labels,
        "existing_top_features": existing_top,
    }


def evaluate_random_forest(
    name,
    X_train_raw,
    y_train_enc,
    X_test_raw,
    y_test_enc,
    label_encoder,
    feature_subset=None,
    n_estimators=300,
    val_size=0.2,
    **rf_kwargs,
):
    # Pilih subset fitur jika diberikan
    if feature_subset is not None:
        X_train_raw = X_train_raw[feature_subset]
        X_test_use = X_test_raw[feature_subset]
    else:
        X_test_use = X_test_raw

    # Split train menjadi train/val
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_raw, y_train_enc, test_size=val_size, random_state=RANDOM_STATE, stratify=y_train_enc
    )

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test_use)

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **rf_kwargs,
    )
    rf.fit(X_tr_s, y_tr)

    preds_train = rf.predict(X_tr_s)
    preds_val = rf.predict(X_val_s)
    preds_test = rf.predict(X_test_s)

    metrics = {
        "model": name,
        "n_features": X_train_raw.shape[1],
        "acc_train": accuracy_score(y_tr, preds_train),
        "acc_val": accuracy_score(y_val, preds_val),
        "acc_test": accuracy_score(y_test_enc, preds_test),
        "cm_test": confusion_matrix(y_test_enc, preds_test),
    }
    reports = {
        "val": classification_report(y_val, preds_val, output_dict=True),
        "test": classification_report(y_test_enc, preds_test, output_dict=True),
    }

    preds_test_labels = label_encoder.inverse_transform(preds_test)
    preds_val_labels = label_encoder.inverse_transform(preds_val)

    artifacts = {
        "model": rf,
        "scaler": scaler,
        "features_used": list(X_train_raw.columns),
        "preds_test": preds_test,
        "preds_test_labels": preds_test_labels,
        "preds_val_labels": preds_val_labels,
    }

    return metrics, reports, artifacts


def report_to_dataframe(rep_dict):
    df = pd.DataFrame(rep_dict).T
    df = df.rename_axis("class").reset_index()
    if "support" in df.columns:
        df["support"] = df["support"].astype(int)
    return df


def plot_confusion(cm, labels):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_radar(labels, values, title=""):
    # Pastikan tertutup
    angles = np.linspace(0, 2 * math.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    values += values[:1]

    fig, ax = plt.subplots(figsize=(3.2, 3.2), subplot_kw=dict(polar=True))
    ax.plot(angles, values, color="#0ea5e9", linewidth=1.5)
    ax.fill(angles, values, color="#0ea5e9", alpha=0.2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels([])
    ax.set_title(title, va="bottom", fontsize=10)
    fig.tight_layout()
    return fig


def build_label_encoder_from_classes(classes):
    le = LabelEncoder()
    le.fit(classes)
    return le


def predict_single(idx, artifacts, data, label_encoder):
    features = artifacts["features_used"]
    X_test_raw = data["X_test_raw"]
    X_use = X_test_raw[features] if features is not None else X_test_raw
    x = artifacts["scaler"].transform(X_use.iloc[[idx]])
    pred = artifacts["model"].predict(x)[0]
    return label_encoder.inverse_transform([pred])[0]


def generate_synthetic_sample(features, X_reference: pd.DataFrame, rng=None):
    """
    Membuat satu sampel sintetis dengan sampling normal per fitur
    berdasarkan mean & std pada data referensi (train).
    """
    if rng is None:
        rng = np.random.default_rng()
    ref = X_reference[features] if features is not None else X_reference
    means = ref.mean()
    stds = ref.std().replace(0, 1e-3)
    sample = rng.normal(loc=means, scale=stds)
    return pd.DataFrame([sample], columns=ref.columns)


def generate_synthetic_sequence(n_samples, features, X_reference: pd.DataFrame, rng=None):
    """
    Membuat banyak sampel sintetis (time series) dengan distribusi normal per fitur.
    """
    if rng is None:
        rng = np.random.default_rng()
    ref = X_reference[features] if features is not None else X_reference
    means = ref.mean().values
    stds = ref.std().replace(0, 1e-3).values
    samples = rng.normal(loc=means, scale=stds, size=(n_samples, len(features)))
    return pd.DataFrame(samples, columns=ref.columns)


@st.cache_resource(show_spinner=False)
def prepare_models():
    """
    Meload data, lalu meload model preset dari disk jika ada; jika belum, latih sekali,
    simpan ke disk, dan pakai seterusnya. Tujuannya agar tidak re-train setiap load.
    """
    data = load_data()
    base_label_encoder = LabelEncoder()
    base_label_encoder.fit(data["y_train_labels"])
    y_train_enc = base_label_encoder.transform(data["y_train_labels"])
    y_test_enc = base_label_encoder.transform(data["y_test_labels"])

    presets = [
        {
            "name": "Baseline 561 fitur",
            "feature_subset": None,
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_leaf": 1,
            "min_samples_split": 2,
            "max_features": "sqrt",
        },
        {
            "name": "Tuned 561 fitur",
            "feature_subset": None,
            "n_estimators": 500,
            "max_depth": 25,
            "min_samples_leaf": 2,
            "min_samples_split": 4,
            "max_features": "sqrt",
        },
        {
            "name": "Tuned 30 fitur",
            "feature_subset": data["existing_top_features"],
            "n_estimators": 600,
            "max_depth": 25,
            "min_samples_leaf": 2,
            "min_samples_split": 4,
            "max_features": "sqrt",
        },
    ]

    models = {}
    for cfg in presets:
        slug = cfg["name"].lower().replace(" ", "_").replace("-", "_")
        model_path = MODEL_DIR / f"{slug}.joblib"
        if model_path.exists():
            saved = joblib.load(model_path)
            artifacts = saved["artifacts"]
            metrics = saved["metrics"]
            reports = saved["reports"]
        else:
            metrics, reports, artifacts = evaluate_random_forest(
                name=cfg["name"],
                X_train_raw=data["X_train_raw"],
                y_train_enc=y_train_enc,
                X_test_raw=data["X_test_raw"],
                y_test_enc=y_test_enc,
                label_encoder=base_label_encoder,
                feature_subset=cfg["feature_subset"],
                n_estimators=cfg["n_estimators"],
                max_depth=cfg["max_depth"],
                min_samples_leaf=cfg["min_samples_leaf"],
                min_samples_split=cfg["min_samples_split"],
                max_features=cfg["max_features"],
            )
            joblib.dump(
                {
                    "artifacts": {**artifacts, "label_classes": list(base_label_encoder.classes_)},
                    "metrics": metrics,
                    "reports": reports,
                },
                model_path,
            )
        # Rebuild label encoder from stored classes to stay consistent
        le = build_label_encoder_from_classes(artifacts.get("label_classes", base_label_encoder.classes_))
        artifacts["label_classes"] = list(le.classes_)
        models[cfg["name"]] = {"metrics": metrics, "reports": reports, "artifacts": artifacts, "label_encoder": le}

    return data, models


def main():
    st.markdown(
        """
        <style>
        .hero {padding: 1rem 1.5rem; border-radius: 12px; background: linear-gradient(120deg,#0f172a,#1e293b); color: #e2e8f0;}
        .hero h1 {margin: 0; font-size: 1.6rem;}
        .section {padding: 0.8rem 1rem; border: 1px solid #e5e7eb; border-radius: 10px; background: #ffffff;}
        .metric-card {padding: 0.8rem; border-radius: 10px; background:#f8fafc; border:1px solid #e2e8f0;}
        .tab-title {font-weight: 700; color: #0f172a;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="hero"><h1>Lansiaku - Activity Detection</h1><p>Deteksi aktivitas harian lansia dengan model siap pakai.</p></div>', unsafe_allow_html=True)
    st.write("Atur konfigurasi di tab Pengaturan, lalu jalankan deteksi di tab Deteksi.")

    with st.spinner("Menyiapkan model..."):
        data, models = prepare_models()

    # default configs
    default_config = {
        "model_name": list(models.keys())[0],
        "seed_single_toggle": False,
        "seed_single": 42,
        "seed_series_toggle": False,
        "seed_series": 7,
        "n_points": 288,
        "interval_min": 5,
        "start_time": pd.Timestamp.now().normalize().to_pydatetime().replace(hour=6, minute=0).time(),
    }
    if "lansiaku_cfg" not in st.session_state:
        st.session_state["lansiaku_cfg"] = default_config

    tab_settings, tab_detect = st.tabs(["Pengaturan", "Deteksi"])

    with tab_settings:
        cfg = st.session_state["lansiaku_cfg"]
        cfg["model_name"] = st.selectbox("Pilih Model", list(models.keys()), index=list(models.keys()).index(cfg["model_name"]))
        cfg["seed_single_toggle"] = st.checkbox("Seed acak untuk sampel tunggal", value=cfg["seed_single_toggle"])
        cfg["seed_single"] = st.number_input("Seed sampel tunggal", min_value=0, value=cfg["seed_single"], step=1, disabled=not cfg["seed_single_toggle"])
        cfg["seed_series_toggle"] = st.checkbox("Seed acak untuk seri harian", value=cfg["seed_series_toggle"])
        cfg["seed_series"] = st.number_input("Seed seri harian", min_value=0, value=cfg["seed_series"], step=1, disabled=not cfg["seed_series_toggle"])
        cfg["n_points"] = st.slider("Jumlah titik waktu (per hari)", 50, 500, cfg["n_points"], 10, help="288 ≈ 5 menit selama 24 jam")
        cfg["interval_min"] = st.slider("Interval menit antar titik", 1, 60, cfg["interval_min"], 1)
        cfg["start_time"] = st.time_input("Waktu mulai hari", value=cfg["start_time"])
        st.session_state["lansiaku_cfg"] = cfg
        st.success("Pengaturan disimpan. Buka tab Deteksi untuk menjalankan.")

    with tab_detect:
        cfg = st.session_state["lansiaku_cfg"]
        model_name = cfg["model_name"]
        metrics = models[model_name]["metrics"]
        artifacts = models[model_name]["artifacts"]
        label_encoder = models[model_name]["label_encoder"]

        col1, col2, col3 = st.columns(3)
        col1.markdown(f"<div class='metric-card'><strong>Train Acc</strong><br>{metrics['acc_train']:.4f}</div>", unsafe_allow_html=True)
        col2.markdown(f"<div class='metric-card'><strong>Validasi Acc</strong><br>{metrics['acc_val']:.4f}</div>", unsafe_allow_html=True)
        col3.markdown(f"<div class='metric-card'><strong>Test Acc</strong><br>{metrics['acc_test']:.4f}</div>", unsafe_allow_html=True)

        st.markdown("### Deteksi Sampel Sintetis")
        st.caption("Membangun 1 sampel baru dari distribusi mean/std train, lalu memprediksi aktivitasnya.")
        if st.button("Generate & Prediksi", key="btn_single"):
            rng = np.random.default_rng(int(cfg["seed_single"])) if cfg["seed_single_toggle"] else np.random.default_rng()
            features_used = artifacts["features_used"] if artifacts["features_used"] else data["X_train_raw"].columns
            synth_df = generate_synthetic_sample(features_used, data["X_train_raw"], rng=rng)
            x_scaled = artifacts["scaler"].transform(synth_df[features_used])
            pred = artifacts["model"].predict(x_scaled)[0]
            pred_label = label_encoder.inverse_transform([pred])[0]

            st.success(f"Prediksi sintetis: **{pred_label}**")
            st.markdown(
                f"- Model: `{model_name}`  \n"
                f"- Jumlah fitur dipakai: {len(features_used)}  \n"
                f"- Seed: {'None (acak)' if not cfg['seed_single_toggle'] else cfg['seed_single']}"
            )
            st.write("Nilai fitur (10 pertama):")
            st.dataframe(synth_df[features_used].T.head(10), height=260)

        st.markdown("### Simulasi Aktivitas Harian (Synthetic Time Series)")
        st.caption("Bangun rangkaian sampel sintetis sepanjang hari, deteksi aktivitas per titik waktu, dan lihat ringkasannya.")
        if st.button("Generate & Deteksi Harian", key="btn_daily"):
            rng = np.random.default_rng(int(cfg["seed_series"])) if cfg["seed_series_toggle"] else np.random.default_rng()
            features_used = artifacts["features_used"] if artifacts["features_used"] else data["X_train_raw"].columns
            seq_df = generate_synthetic_sequence(cfg["n_points"], features_used, data["X_train_raw"], rng=rng)

            start_dt = pd.Timestamp.now().normalize().replace(hour=cfg["start_time"].hour, minute=cfg["start_time"].minute)
            timestamps = pd.date_range(start=start_dt, periods=cfg["n_points"], freq=f"{cfg['interval_min']}min")
            seq_df["timestamp"] = timestamps

            x_scaled = artifacts["scaler"].transform(seq_df[features_used])
            preds = artifacts["model"].predict(x_scaled)
            pred_labels = label_encoder.inverse_transform(preds)

            out_df = pd.DataFrame({"timestamp": timestamps, "predicted": pred_labels})
            counts = out_df["predicted"].value_counts().rename_axis("activity").reset_index(name="count")

            # Durasi menit per aktivitas
            duration_minutes = (counts.set_index("activity")["count"] * cfg["interval_min"]).rename("minutes").reset_index()
            dominant = duration_minutes.sort_values("minutes", ascending=False).iloc[0]

            # Deteksi streak terpanjang (aktivitas beruntun)
            streaks = []
            prev = None
            length = 0
            for act in out_df["predicted"]:
                if act == prev:
                    length += 1
                else:
                    if prev is not None:
                        streaks.append((prev, length))
                    prev = act
                    length = 1
            streaks.append((prev, length))
            best_streak = max(streaks, key=lambda x: x[1]) if streaks else ("-", 0)
            best_streak_minutes = best_streak[1] * cfg["interval_min"]

            st.success(f"Berhasil mendeteksi {cfg['n_points']} titik waktu sintetis.")
            st.markdown("**Ringkasan aktivitas (jumlah & durasi menit):**")
            st.dataframe(duration_minutes.merge(counts, on="activity"), height=280)
            st.markdown(
                f"- Aktivitas dominan: **{dominant['activity']}** (~{dominant['minutes']:.0f} menit)  \n"
                f"- Streak terpanjang: **{best_streak[0]}** selama ~{best_streak_minutes:.0f} menit  \n"
                f"- Total waktu simulasi: ~{cfg['n_points'] * cfg['interval_min']} menit"
            )

            st.markdown("**Aktivitas per jam (count):**")
            by_hour = out_df.copy()
            by_hour["hour"] = by_hour["timestamp"].dt.floor("h")
            pivot = by_hour.pivot_table(index="hour", columns="predicted", values="timestamp", aggfunc="count").fillna(0)
            st.bar_chart(pivot)

            # Radar chart untuk share aktivitas (dinormalisasi 0-1)
            if not counts.empty:
                labels = counts["activity"].tolist()
                max_count = counts["count"].max()
                norm_vals = (counts["count"] / max_count).tolist() if max_count > 0 else [0] * len(labels)
                radar_fig = plot_radar(labels, norm_vals, title="Proporsi Aktivitas (Radar)")
                st.pyplot(radar_fig)

            st.markdown("**Contoh timeline (20 baris pertama):**")
            st.dataframe(out_df.head(20))
            st.download_button(
                "Unduh hasil harian (CSV)",
                out_df.to_csv(index=False).encode("utf-8"),
                file_name="har_daily_synthetic_predictions.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
