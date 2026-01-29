# Hybrid Dynamic Pricing & Valuation Engine

A modular, production-grade real estate valuation platform that combines structured listing metadata (square footage, bedrooms, rating) with unstructured text data (description copy, user reviews) to estimate listing price and provide local SHAP feature explanations.

---

## Architecture & Features

The engine implements a unified pipeline incorporating both tabular and text-based feature extraction:

1. **Tabular Features:** Physical attributes (`sqft`, `bedrooms`, `bathrooms`, `condition_rating`) and location data (`neighborhood_tier`).
2. **NLP Sentiment Features:** Calculates compound polarity sentiment score on review text using VADER Sentiment Analysis.
3. **Text Complexity & Keyword Features:** Custom scikit-learn transformer extracts word count, character length, and keyword frequencies from descriptions.
4. **TF-IDF Text Vectors:** Vectorizes listing descriptions using `TfidfVectorizer` (up to 500 features, 1-2 n-grams) to extract semantic components.
5. **Unified Scikit-Learn Pipeline:** Chains `ColumnTransformer` (standard scaling on numeric features, one-hot encoding on categorical features, and NLP extractors) with `LightGBM Regressor`.
6. **FastAPI Backend:** Exposes `/predict` and `/explain` endpoints. `/explain` computes SHAP values on transformed features and maps them to human-readable names.
7. **Streamlit UI Dashboard:** Offers physical spec adjustments, description inputs, dynamic Plotly waterfall charts of pricing drivers, and a **Description Keyword Optimizer** to recommend value-boosting terms.

---

## Project Structure

```text
dynamic_pricing_engine/
│
├── data/                      # Raw and processed synthetic datasets
├── models/                    # Saved pipeline artifacts (.joblib)
├── src/
│   ├── __init__.py
│   ├── dataset.py             # Synthetic dataset generator
│   ├── preprocessing.py       # Custom NLP feature extractor & pipeline definition
│   ├── train.py               # Model training and validation script
│   └── explainability.py      # SHAP driver explanations & keyword optimizer
│
├── api/
│   └── main.py                # FastAPI endpoints (/health, /predict, /explain)
│
├── app/
│   └── dashboard.py           # Streamlit app for frontend visualization
│
├── requirements.txt           # Python dependency file
├── .gitignore                 # Version control ignores
└── README.md                  # System documentation
```

---

## Setup & Execution

### 1. Virtual Environment & Dependencies

First, create a virtual environment and install the required dependencies:

```bash
# Create environment
python -m venv venv

# Activate environment (Windows)
.\venv\Scripts\activate

# Install packages
pip install -r requirements.txt
```

### 2. Run Data Generation & Model Training

Execute the training script to generate the synthetic dataset, split features/targets, fit the unified pipeline, evaluate with test metrics, and save the serialized model:

```bash
python src/train.py
```

*Expected Terminal Output Example:*
```text
Dataset shape: (1200, 8)
Training set: 960 samples
Testing set: 240 samples
Fitting unified ML pipeline on training set...
Model fitting completed.

========================================
MODEL EVALUATION METRICS
========================================
Mean Absolute Error (MAE):       $8652.41
Root Mean Squared Error (RMSE):  $11245.89
Mean Absolute Percentage (MAPE): 2.45%
========================================

Saving serialized pipeline to models/pricing_pipeline.joblib...
Model serialized successfully.
```

### 3. Start the FastAPI Service

Run the backend FastAPI web server on the local machine:

```bash
uvicorn api.main:app --reload
```

- Swagger UI docs will be available at: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 4. Run the Streamlit Dashboard

In a new terminal window (with the virtual environment activated), start the user interface:

```bash
streamlit run app/dashboard.py
```

- Access the frontend in your web browser at: `http://localhost:8501`

---

## Description Keyword Optimizer Tips

The dashboard includes a keyword optimizer highlighting which keywords improve valuations. 

- **Value-Boosting Terms (Recommended to include):** `luxury`, `renovated`, `modern`, `spacious`, `premium`, `gorgeous`, `panoramic`, `gourmet`
- **Discount Terms (Avoid if selling at premium):** `tlc`, `fixer`, `as-is`, `renovation`, `vintage`
