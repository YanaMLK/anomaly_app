import os
import json
import pandas as pd
import streamlit as st
import requests
import numpy as np

st.title("Детекция аномалий потребления электроэнергии")
st.caption("Модель TCN (ONNX Runtime). Ручной ввод или загрузка CSV (с опциональной разметкой).")

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000/predict")
WINDOW_SIZE = 24

tab1, tab2 = st.tabs(["Ручной ввод", "Загрузка файлов"])

def analyze_windows(series_vals, step=24):
    results = []
    if len(series_vals) < WINDOW_SIZE:
        return pd.DataFrame()
    for start in range(0, len(series_vals) - WINDOW_SIZE + 1, step):
        window = [float(v) for v in series_vals[start:start + WINDOW_SIZE]]
        r = requests.post(BACKEND_URL, json={"values": window})
        if r.status_code == 200:
            d = r.json()
            results.append({
                "start_idx": start,
                "end_idx": start + WINDOW_SIZE - 1,
                "label": d["label"],
                "probability_anomaly": d["probability_anomaly"],
                "latency_ms": d["latency_ms"]
            })
    return pd.DataFrame(results)

def show_metrics(y_true_arr, y_pred_arr):
    tp = int(((y_true_arr == 1) & (y_pred_arr == 1)).sum())
    fp = int(((y_true_arr == 0) & (y_pred_arr == 1)).sum())
    fn = int(((y_true_arr == 1) & (y_pred_arr == 0)).sum())
    tn = int(((y_true_arr == 0) & (y_pred_arr == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    acc = (tp + tn) / len(y_true_arr) if len(y_true_arr) > 0 else 0.0

    st.subheader("Метрики на размеченном датасете")
    st.write(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    st.write(f"Accuracy: {acc:.3f}")
    st.write(f"Precision: {precision:.3f}")
    st.write(f"Recall: {recall:.3f}")
    st.write(f"F1-score: {f1:.3f}")

    if precision < 0.5 and recall > 0.8:
        st.warning(
            "Высокий Recall при низком Precision — признак сдвига распределения. "
            "Для исправления нужно калибровать scaler под новый домен и дообучить модель."
        )
    st.info(
        "Ограничения: модель обучена на одном домохозяйстве UCI; для ЖКХ нужно добавить "
        "число жильцов, температуру, сезон, праздники и пересчитывать scaler под каждый дом."
    )

# --- Вкладка 1: ручной ввод ---
with tab1:
    values = st.text_area(
        "Введите значения через запятую (кВт), минимум 24:",
        value=", ".join(["1.5"] * 24)
    )
    if st.button("Проверить (ручной ввод)"):
        try:
            vals = [float(v.strip()) for v in values.split(",") if v.strip()]
            if len(vals) < WINDOW_SIZE:
                st.error(f"Нужно минимум {WINDOW_SIZE} значений (сейчас {len(vals)}).")
            else:
                step = st.selectbox("Шаг окна:", options=[24, 12, 6, 1], index=0, key="manual_step")
                df_res = analyze_windows(vals, step=step)
                total = len(df_res)
                anom = (df_res["label"] == "Аномалия").sum()
                st.write(f"Проверено окон: {total}, аномальных: {anom}")
                if total == 1:
                    row = df_res.iloc[0]
                    st.success(f"Результат: **{row['label']}**")
                    st.write(f"Вероятность аномалии: {row['probability_anomaly']:.4f}")
                    st.write(f"Время инференса: {row['latency_ms']} мс")
                elif anom > 0:
                    st.dataframe(df_res[df_res["label"] == "Аномалия"].sort_values(
                        "probability_anomaly", ascending=False))
                else:
                    st.success("Аномальных окон не обнаружено.")
        except Exception as e:
            st.error(f"Ошибка ввода: {e}")

# --- Вкладка 2: загрузка файлов ---
with tab2:
    mode = st.radio(
        "Режим:",
        options=[
            "Обычный CSV (без разметки)",
            "Размеченный CSV (колонка anomaly 0/1)",
            "Размеченный CSV + JSON (NAB)"
        ],
        index=0
    )

    uploaded_csv = st.file_uploader("CSV с рядом", type=["csv"], key="csv_upload")
    uploaded_json = None
    if mode == "Размеченный CSV + JSON (NAB)":
        uploaded_json = st.file_uploader("JSON с разметкой (combined_windows.json)", type=["json"], key="json_upload")

    if uploaded_csv is not None:
        try:
            df = pd.read_csv(uploaded_csv)

            # Ищем временную колонку
            time_col = None
            for c in df.columns:
                if "time" in c.lower() or "date" in c.lower():
                    time_col = c
                    break

            if time_col:
                df[time_col] = pd.to_datetime(df[time_col])
                df = df.sort_values(time_col).set_index(time_col)

            num_cols = df.select_dtypes(include=["number"]).columns.tolist()
            if not num_cols:
                st.error("В CSV не найдено числовых колонок.")
            else:
                col = st.selectbox("Колонка с потреблением:", num_cols, key="value_col")
                series = df[col].dropna().astype(float).values
                labels = None

                # Режим с колонкой anomaly 0/1 внутри CSV
                if mode == "Размеченный CSV (колонка anomaly 0/1)":
                    label_col = None
                    for c in df.columns:
                        if c.lower() in ["anomaly", "label", "is_anomaly", "target"]:
                            label_col = c
                            break
                    if label_col is None:
                        st.error("В CSV не найдена колонка разметки (anomaly/label).")
                    else:
                        labels_full = df[label_col].fillna(0).astype(int).values
                        if time_col:
                            s_h = df[col].resample("h").mean().dropna()
                            l_h = pd.Series(labels_full, index=df.index).resample("h").max().fillna(0).astype(int)
                            l_h = l_h.loc[s_h.index]
                            series = s_h.values
                            labels_full = l_h.values
                        labels = labels_full

                # Режим NAB с JSON
                if mode == "Размеченный CSV + JSON (NAB)" and uploaded_json is not None:
                    try:
                        windows = json.load(uploaded_json)
                        key = next((k for k in windows.keys() if "jumpsup" in k.lower()), None)
                        if key is not None and time_col:
                            ts = pd.to_datetime(df.index)
                            labels_full = np.zeros(len(df), dtype=int)
                            for start, end in windows[key]:
                                mask = (ts >= pd.to_datetime(start)) & (ts <= pd.to_datetime(end))
                                labels_full[mask] = 1
                            s_h = df[col].resample("h").mean().dropna()
                            l_h = pd.Series(labels_full, index=df.index).resample("h").max().fillna(0).astype(int)
                            l_h = l_h.loc[s_h.index]
                            series = s_h.values
                            labels = l_h.values
                    except Exception as e:
                        st.warning(f"Не удалось разобрать JSON: {e}")

                if len(series) < WINDOW_SIZE:
                    st.error(f"В файле только {len(series)} значений, нужно минимум {WINDOW_SIZE}.")
                else:
                    step = st.selectbox("Шаг окна:", options=[24, 12, 6, 1], index=0, key="file_step")
                    if st.button("Проанализировать", key="analyze_btn"):
                        results, y_true = [], []
                        progress = st.progress(0)
                        n_windows = (len(series) - WINDOW_SIZE) // step + 1
                        for i, start in enumerate(range(0, len(series) - WINDOW_SIZE + 1, step)):
                            window = series[start:start + WINDOW_SIZE].tolist()
                            r = requests.post(BACKEND_URL, json={"values": window})
                            if r.status_code == 200:
                                d = r.json()
                                results.append({
                                    "start_idx": start,
                                    "end_idx": start + WINDOW_SIZE - 1,
                                    "label": d["label"],
                                    "probability_anomaly": d["probability_anomaly"],
                                    "latency_ms": d["latency_ms"]
                                })
                                if labels is not None:
                                    y_true.append(1 if labels[start:start + WINDOW_SIZE].sum() > 0 else 0)
                            progress.progress((i + 1) / n_windows)

                        df_res = pd.DataFrame(results)
                        total = len(df_res)
                        anom = (df_res["label"] == "Аномалия").sum()
                        st.write(f"Проверено окон: {total}, аномальных: {anom}")
                        if anom > 0:
                            st.dataframe(df_res[df_res["label"] == "Аномалия"].sort_values(
                                "probability_anomaly", ascending=False))

                        if labels is not None and len(y_true) == len(df_res):
                            y_true_arr = np.array(y_true)
                            y_pred_arr = (df_res["label"] == "Аномалия").astype(int).values
                            show_metrics(y_true_arr, y_pred_arr)
        except Exception as e:
            st.error(f"Ошибка чтения CSV: {e}")