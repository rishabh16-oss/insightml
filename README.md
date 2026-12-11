# InsightML: End-to-End Laptop Price Prediction System

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Ensemble-EB5424?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

An end-to-end Machine Learning system that predicts laptop market prices in Indian Rupees (INR) from raw hardware specifications. 

Built from scratch: from exploratory data analysis and leak-free feature pipelines to cross-validated model benchmarking, SHAP explainability, a containerized FastAPI backend with database audit logging, and a modern React dashboard.

---

## 📑 Table of Contents
- [System Architecture](#-system-architecture)
- [Key Engineering & Modeling Highlights](#-key-engineering--modeling-highlights)
- [Exploratory Data Analysis (EDA) Insights](#-exploratory-data-analysis-eda-insights)
- [Feature Engineering & Preprocessing](#-feature-engineering--preprocessing)
- [Model Comparison & Evaluation](#-model-comparison--evaluation)
- [Explainable AI (SHAP Analysis)](#-explainable-ai-shap-analysis)
- [API Design & Database Schema](#-api-design--database-schema)
- [Frontend Dashboard](#-frontend-dashboard)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Production Considerations & Limitations](#-production-considerations--limitations)

---

## 🏛 System Architecture

```mermaid
flowchart TD
    subgraph Client ["Client Layer"]
        UI["React 19 Dashboard (Vite + Lucide)<br>Port 5173"]
    end

    subgraph API ["Serving Layer (FastAPI)"]
        GW["FastAPI REST API (Uvicorn)<br>Port 8000"]
        VAL["Pydantic Data Validation"]
        GW --> VAL
    end

    subgraph ML ["ML Inference Engine"]
        PIPE["scikit-learn Pipeline<br>(laptop_price_model.joblib)"]
        TRANS["ColumnTransformer<br>(StandardScaler + OneHotEncoder)"]
        MODEL["Trained XGBoost Regressor"]
        TRANS --> MODEL
        PIPE --- TRANS
    end

    subgraph Data ["Storage & Persistence"]
        DB[("PostgreSQL / SQLite<br>prediction_logs table")]
    end

    UI -->|"POST /predict (JSON)"| GW
    VAL --> PIPE
    MODEL -->|"log(price) -> expm1"| GW
    GW -->|"Log Audit Trail"| DB
    GW -->|"Return INR Price (₹)"| UI
    UI -->|"GET /history"| GW
    GW -->|"Fetch Recent Runs"| DB
```

---

## ⚡ Key Engineering & Modeling Highlights

* **Leakage-Free MLOps Pipeline:** Train/test split was performed *strictly before* fitting scalers or encoders. Preprocessing logic is serialized inside a single scikit-learn `Pipeline` object with the regressor, completely eliminating **Training-Serving Skew**.
* **Target Normalization:** Raw laptop prices showed extreme right-skewness ($2.71$). We trained on $\log(1 + y)$ (skewness $0.41$), satisfying homoscedasticity assumptions for linear baselines and stabilizing tree splits. Predictions are inverted back to INR with $\text{expm1}(x)$.
* **Multicollinearity Elimination:** Identified high collinearity between `resolution_width` and `resolution_height` ($r = 0.98$) and collapsed them into an engineered `total_pixels` interaction feature.
* **Dimensionality Management:** Mapped 184 high-cardinality raw processor strings into 10 structured architectural tiers (`Core i3/i5/i7/i9`, `Ryzen 3/5/7/9`, `Apple M-Series`, `Other/Budget`) to avoid the curse of dimensionality during one-hot encoding.
* **Explainability with SHAP:** Integrated TreeExplainer beeswarm and waterfall plots to deliver both global driver rankings and local sample-level attribution.
* **Production Deployment:** Multi-container orchestration ready via Docker and Docker Compose (PostgreSQL + FastAPI + Nginx React).

---

## 🔍 Exploratory Data Analysis (EDA) Insights

The raw dataset contains **893 laptops** across **18 columns** with zero missing values. Key statistical discoveries:

1. **Price Skewness:**
   * Raw price ranged from **₹9,999** to **₹4,50,039** with a median of **₹61,990** and a mean of **₹79,907**.
   * The heavy right tail caused a raw skewness of **$2.71$**.
   * Log transformation ($\log_{1p}$) brought skewness to **$0.41$** (well within the normal range of $[-0.5, 0.5]$).

2. **Top Hardware Drivers of Price:**
   * `ram_gb` had the highest single linear correlation with price ($r \approx 0.74$).
   * Laptops with dedicated GPUs showed an average price premium of **₹35,000–₹90,000+** across equivalent processor tiers.
   * `processor_tier` exhibited strong hierarchical pricing: Intel Core i9 (median ₹2.20L) > AMD Ryzen 9 (median ₹1.89L) > Apple M-Series (median ₹1.80L) > Core i7 (median ₹1.10L) > Core i5 (median ₹63K) > Core i3 (median ₹37K).

3. **Data Quality & Anomaly Handling:**
   * 20 rows exhibited inverted screen dimensions (width < height, e.g., $1080 \times 1920$). These were corrected by swapping axes before downstream feature calculation.
   * Zero duplicate rows existed across full records.

---

## 🛠 Feature Engineering & Preprocessing

| Feature Name | Type | Processing Applied | Rationale |
| :--- | :--- | :--- | :--- |
| `ram_gb` | Numerical | Parsed `"16GB"` $\rightarrow$ `16`, `StandardScaler` | Core price driver ($r = 0.74$) |
| `rom_gb` | Numerical | Standardized TB/GB to GB, `StandardScaler` | Handles heterogeneous unit notation |
| `total_pixels` | Numerical | `resolution_width * resolution_height`, `StandardScaler` | Resolves multicollinearity ($r=0.98$) |
| `display_size` | Numerical | Continuous float, `StandardScaler` | Captures screen form-factor |
| `warranty` | Numerical | Discrete integer (0–3 yrs), `StandardScaler` | Manufacturer warranty period |
| `brand` | Categorical | `OneHotEncoder(handle_unknown='ignore')` | Captures brand equity (Apple, Asus, HP...) |
| `processor_tier` | Categorical | Regex tier extraction, `OneHotEncoder` | Reduces 184 categories to 10 clean tiers |
| `is_dedicated_gpu` | Boolean | Binary flag (`True` / `False`), `OneHotEncoder` | Dedicated gaming/workstation cards vs iGPU |
| `Ram_type` | Categorical | `OneHotEncoder` | DDR4, DDR5, LPDDR4, LPDDR5 |
| `ROM_type` | Categorical | `OneHotEncoder` | SSD vs Hard-Disk |
| `OS` | Categorical | `OneHotEncoder` | Windows 11, Mac OS, DOS, etc. |

> **Note on `spec_rating`:** The dataset contained a pre-imputed composite column `spec_rating`. It was intentionally excluded from the final training features to avoid target-derived leakage and ensure real-world end-users don't need to guess synthetic scores.

---

## 📊 Model Comparison & Evaluation

Models were evaluated on a **held-out 20% test set (179 laptops)**, followed by **5-Fold Cross-Validation** on the training set to verify generalization stability. All metrics are converted back to real Indian Rupees (INR) using $\text{expm1}$.

### 1. Held-out Test Set Performance

| Model | $R^2$ Score | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) |
| :--- | :---: | :---: | :---: |
| **Linear Regression (Baseline)** | 0.8470 | **₹12,101.72** | ₹22,898.73 |
| **Random Forest Regressor** | 0.8195 | ₹13,788.59 | ₹24,868.95 |
| **XGBoost Regressor (Selected)** | **0.8543** | ₹12,814.48 | **₹22,344.10** |

* **Why Linear Regression won on MAE:** MAE penalizes errors linearly, and the linear model fit the dense mid-range laptop cluster smoothly on the log-transformed scale.
* **Why XGBoost won on $R^2$ & RMSE:** RMSE squares large penalties. XGBoost effectively captured complex non-linear interactions (e.g., Apple M-Series premiums and high-end RTX 4090 combinations) that linear models underpredict.

### 2. 5-Fold Cross-Validation ($R^2$ Stability)

$$\text{CV } R^2 \text{ across 5 stratified folds on } X_{\text{train}}$$

| Model | Mean CV $R^2$ | Standard Deviation ($\sigma$) |
| :--- | :---: | :---: |
| **Linear Regression** | 0.8588 | $\pm 0.0156$ |
| **Random Forest** | 0.8243 | $\pm 0.0166$ |
| **XGBoost** | **0.8438** | $\pm 0.0164$ |

Low standard deviations ($\approx 1.6\%$) across all folds confirm the models are stable and not overfitting to idiosyncratic data splits.

---

## 🧠 Explainable AI (SHAP Analysis)

We utilized **TreeExplainer** from the `shap` library on the trained XGBoost model to unpack its decision process:

* **Global Feature Importance (Beeswarm Plot):**
  1. `ram_gb`: The dominant feature across all laptops. High values (red) strongly shift SHAP values positive.
  2. `is_dedicated_gpu_True`: Consistently introduces a high positive price delta.
  3. `processor_tier`: Core i3 / Celeron categories pull predictions to the left of the baseline, while Core i9 / Ryzen 9 / Apple M-series push predictions strongly to the right.
  4. `total_pixels` & `rom_gb`: Secondary drivers that account for display quality and storage tiering.

* **Local Inference Attribution (Waterfall Plot):**
  * Deconstructs every individual prediction starting from the base value $E[f(X)]$ (dataset average log price) to the final output $f(X)$, highlighting exactly which hardware components increased or decreased the quote.

---

## 🔌 API Design & Database Schema

FastAPI serves model predictions over HTTP with complete request validation via **Pydantic**:

### Endpoints
* `GET /`: Health check and model readiness state.
* `POST /predict`: Accepts raw laptop specifications, computes interaction features, feeds the input to the saved pipeline, logs to the database, and returns the predicted INR price.
* `GET /history?limit=10`: Returns the most recent prediction audit records.

### Database Schema (`prediction_logs`)
Each inference event is persisted via **SQLAlchemy**:

```sql
CREATE TABLE prediction_logs (
    id SERIAL PRIMARY KEY,
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    brand VARCHAR,
    processor_tier VARCHAR,
    ram_gb INTEGER,
    rom_gb INTEGER,
    display_size FLOAT,
    is_dedicated_gpu BOOLEAN,
    predicted_price FLOAT
);
```

---

## 💻 Frontend Dashboard

Built with **React 19**, **Vite**, and **Lucide Icons**:
* **Hardware Configurator:** Real-time form controls for brand, processor tier, RAM, storage type, screen resolution, and dedicated GPU toggle.
* **Valuation Display:** Real-time estimated price formatted with Indian currency numbering (`en-IN`), with sub-25ms inference badge.
* **Live Audit Log:** Real-time table consuming `GET /history` to display previous predictions directly from the database.

---

## 📂 Project Structure

```
insightml/
├── api/
│   ├── database.py         # SQLAlchemy engine & session management
│   ├── db_models.py        # Database table schema (prediction_logs)
│   └── main.py             # FastAPI endpoints, CORS, inference logic
├── data/
│   └── laptop_price.csv    # Raw dataset (893 records)
├── frontend/
│   ├── src/
│   │   ├── App.jsx         # React valuation dashboard & history viewer
│   │   ├── App.css         # Dark theme styling
│   │   └── main.jsx        # React entrypoint
│   ├── package.json
│   ├── Dockerfile          # Multi-stage React + Nginx build
│   └── vite.config.js
├── models/
│   └── laptop_price_model.joblib # Serialized scikit-learn pipeline (XGBoost)
├── notebooks/
│   ├── 01_eda.ipynb        # Data discovery, distributions, correlations
│   └── 02_modeling.ipynb   # Benchmarking, cross-validation, SHAP analysis
├── .dockerignore
├── .gitignore
├── docker-compose.yml      # Orchestration for DB + API + Frontend
├── Dockerfile.api          # Container definition for FastAPI backend
├── requirements.txt        # Python dependency manifest
└── README.md
```

---

## 🚀 Getting Started

### Local Setup (Without Docker)

#### 1. Clone Repository & Setup Virtual Environment
```bash
git clone https://github.com/your-username/insightml.git
cd insightml

python -m venv venv
# Windows:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
pip install fastapi uvicorn pydantic sqlalchemy shap
```

#### 2. Start FastAPI Backend
```bash
uvicorn api.main:app --reload
```
API runs at `http://127.0.0.1:8000`. Interactive docs are available at `http://127.0.0.1:8000/docs`.

#### 3. Start React Frontend
```bash
cd frontend
npm install
npm run dev
```
Dashboard runs at `http://localhost:5173`.

---

### Docker Deployment (Full Stack)

To run the entire system (PostgreSQL + FastAPI + React in Nginx) with a single command:

```bash
docker compose up --build
```

---

## ⚠️ Production Considerations & Limitations

1. **Sample Size & Niche Hardware:**
   * With 893 rows, mainstream configs (Intel Core i5, 8GB/16GB RAM) generalize with high confidence. 
   * High-end gaming laptops (RTX 4090, Ryzen 9) have smaller representation in the data ($< 15$ examples), resulting in higher prediction variance in luxury tiers.
2. **Temporal Market Drift:**
   * Component pricing drops as newer generations release. A model trained on 12th/13th Gen Intel data will overestimate prices as 14th Gen and Intel Core Ultra become mainstream.
   * *Mitigation:* Implement automated periodic web scrapers to ingest updated pricing and trigger automated retraining pipelines.
3. **Cold Starts for Novel Hardware:**
   * `OneHotEncoder(handle_unknown='ignore')` safely prevents production server crashes when new processors or brands are submitted, defaulting those components to baseline coefficients while allowing other features to drive the estimate.

---

## 👤 Author
Developed as an end-to-end Machine Learning Engineering & Data Science portfolio project.

