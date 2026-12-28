# TCN Anomaly Detection for Electricity Consumption (ЖКХ)

## Описание задачи и результатов
Выявление аномалий в почасовом потреблении электроэнергии для ЖКХ. Модель TCN (PyTorch → ONNX), инференс через ONNX Runtime, веб-приложение FastAPI + Streamlit + Docker.

Результаты (синтетика UCI): TCN Accuracy 0.87, Precision 0.93, Recall 0.71, F1 0.81, ROC-AUC 0.909; ARIMA baseline F1 0.366 (улучшение ×2.21). ONNX: opset 17, dynamic batch, max abs diff 1.19e-07, размер 191 КБ, latency CPU p50 ≈ 24.5 мс.

## Данные и лицензия
UCI Individual Household Electric Power Consumption:
https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
Лицензия CC BY 4.0. Используется признак Global_active_power, агрегация до почасового ряда. Крупные CSV в репозиторий не добавляются.

## Установка и запуск

Локально:
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
streamlit run app/streamlit_app.py
```

Через Docker:

```bash
docker compose up --build -d
```

Адреса:

Swagger: http://localhost:8000/docs

Streamlit: http://localhost:8501