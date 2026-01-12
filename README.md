# Fraud Detection System

## Project Overview

This project is a **real-time fraud detection system** that uses machine learning models to identify potentially fraudulent payment transactions. The system simulates realistic transaction data, trains multiple anomaly detection models, and exposes the final model through a production-ready FastAPI service.

This project was built as part of a **Real-World Anomaly Detection with API** assignment.

---

## What This System Does

* Generates and analyzes **100,000+ transactions**
* Simulates realistic fraud patterns (**~2% fraud rate**)
* Trains and compares multiple models:

  * Isolation Forest
  * One-Class SVM
  * Autoencoder
* Deploys the best-performing model via a **FastAPI** service
* Provides:

  * Fraud prediction
  * Fraud probability
  * Risk level
  * Human-readable reasoning

---

## Project Workflow

1. **Data Generation** – Create synthetic transaction data
2. **Exploratory Data Analysis (EDA)** – Understand fraud patterns
3. **Model Training** – Train and compare anomaly detection models
4. **API Development** – Deploy the selected model
5. **Logging & Monitoring** – Track predictions and errors
6. **Unit Testing** – Ensure API reliability

---

## How to Run the Project

### 1. Environment Setup

```cmd
cd fraud_detection_project
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

---

### 2. Generate the Dataset

Open Jupyter Notebook:

```cmd
jupyter notebook
```

Run:

* `notebooks/01_data_generation.ipynb`

---

### 3. Explore the Data

Run:

* `notebooks/02_eda.ipynb`

---

### 4. Train the Models

Run:

* `notebooks/03_model_training.ipynb`

This will:

* Train Isolation Forest, One-Class SVM, and Autoencoder
* Compare performance metrics
* Save the final model and scaler to the `models/` folder

---

### 5. Start the API

From the project root:

```cmd
uvicorn src.api:app --reload
```

---

### 6. Test the API

Open your browser:

```
http://127.0.0.1:8000/docs
```

Use the `/predict` endpoint to send a test transaction.

---

## API Endpoints

| Endpoint   | Method | Description      |
| ---------- | ------ | ---------------- |
| `/`        | GET    | API status       |
| `/health`  | GET    | Health check     |
| `/predict` | POST   | Fraud prediction |

---

## Example Request

```json
{
  "amount": 5000,
  "hour": 14,
  "day_of_week": 2,
  "distance_from_home": 12.5,
  "merchant_category": "electronics"
}
```

---

## Example Response

```json
{
  "is_fraud": false,
  "fraud_probability": 0.2134,
  "risk_level": "LOW",
  "reasoning": ["No significant risk factors"],
  "prediction_time_ms": 8.45,
  "timestamp": "2026-01-08T17:11:02"
}
```

---

## Model Performance (Final Model: Isolation Forest)

| Metric    | Value   |
| --------- | ------- |
| Precision | ~85%    |
| Recall    | ~80%    |
| F1-Score  | ~0.82   |
| Latency   | < 50 ms |

> Isolation Forest was selected based on the best balance of **recall**, **latency**, and **interpretability**, which are critical in fraud detection systems where missing fraud is more costly than false alarms.

---

## Logging & Monitoring

The API includes:

* Request logging
* Prediction result logging
* Latency tracking
* Error logging

Logs are stored in:

```
logs/api.log
```

---

## Unit Tests

Unit tests validate:

* API health endpoint
* Valid prediction requests
* Input validation errors

Run tests with:

```cmd
pytest
```

---

## Project Structure

```
fraud_detection_project/
├── data/                    # Transaction data
├── models/                  # Trained models
├── notebooks/               # Jupyter notebooks
├── src/                     # API code
├── tests/                   # Unit tests
├── logs/                    # Log files
└── README.md                # Project documentation
```

---

## Technologies Used

* Python 3.8+
* Pandas, NumPy – Data processing
* Scikit-learn – Machine learning
* TensorFlow / Keras – Autoencoder
* FastAPI – Web API
* Pytest – Unit testing
* Logging – Monitoring

---

## Author

**Shreya Sinha**
Date: **12/01/2026**
