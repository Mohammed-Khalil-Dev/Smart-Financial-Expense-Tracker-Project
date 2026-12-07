# Smart Financial Expense Tracker

An interactive Python **AI Data Processing and Exploration Platform** built with **Pandas**, **Matplotlib/Seaborn**, **PyTorch**, and **Streamlit**.

Users upload personal expense transaction CSV files to automatically validate, clean, explore, visualize, analyze spending patterns and anomalies using a CPU-friendly PyTorch MLP, and export cleaned datasets, summary reports, and high-DPI charts—all locally without external banking APIs.

---

## Key Features & Workflow

The application implements the complete end-to-end data and AI pipeline:

1. **Load & Validate (`src/cleaning/`)**: Ingests UTF-8 CSV files, checks for empty/corrupt inputs, and validates mandatory schema columns (`date`, `category`, `amount`) against `config.json`.
2. **Automated Cleaning (`src/cleaning/`)**: Removes duplicate rows, standardizes text labels and dates, parses currency strings into numeric amounts, resolves missing values, filters extreme amount outliers using the configured IQR multiplier, and saves processed CSV output to `data/processed/`.
3. **Exploratory Data Analysis & Visualization (`src/visualization/`)**: Computes summary KPIs (Total Spending, Mean, Median, Record Count, Top Category) and generates a 2×2 EDA dashboard:
   - Spending by Category (Bar Chart)
   - Spending Trend Over Time (Line Chart)
   - Transaction Amount Distribution (Histogram + KDE)
   - Feature Correlation Heatmap
4. **Feature Engineering & PyTorch Pipelines (`src/pipelines/`)**: Builds cyclical date encodings, one-hot categorical features, and leak-free (train-only) feature scaling wrapped in reproducible PyTorch `Dataset` and `DataLoader` objects (`random_seed = 42`).
5. **AI Modeling & Anomaly Detection (`src/models/`)**: Trains a 3-layer CPU PyTorch MLP (`D -> 64 -> 32 -> 1`) with Huber loss, evaluates performance with **MAE**, **RMSE**, and **R²**, flags high-residual anomalous transactions, and exports `metrics_summary.json`, `model_weights.pt`, and `feature_artifacts.json`.
6. **Interactive Dashboard & Exports (`src/ui/`, `src/utils/`)**: Provides sidebar category/amount filters, four organized tabs (**Overview & Data**, **Visual Analytics (EDA)**, **AI Insights**, **Export**), and downloadable CSVs, plain-text summary reports, and 300-DPI PNG charts.

---

## Project Structure

```text
Smart-Financial-Expense-Tracker/
├── config.json                     # Centralized paths, schema, cleaning, viz, and ML settings
├── requirements.txt                # Project dependencies
├── README.md                       # Project documentation
├── data/
│   ├── raw/
│   │   └── personal_finance.csv    # Public Kaggle personal expense dataset
│   └── processed/                  # Cleaned dataset output (cleaned_expenses.csv)
├── outputs/                        # Exported charts, CSVs, summary reports, and ML artifacts
├── logs/                           # Runtime and error logs (logs/app.log)
├── src/
│   ├── main.py                     # Application entry point (launches Streamlit)
│   ├── cleaning/                   # CSV loading, schema validation, and data cleaning
│   ├── visualization/              # KPIs, EDA plots, correlation heatmap, and figure exporter
│   ├── pipelines/                  # Feature engineering and PyTorch Dataset/DataLoader
│   ├── models/                     # PyTorch MLP architecture, trainer/evaluator, anomaly detection
│   ├── ui/                         # Streamlit app (app.py, sidebar.py, state.py, tabs.py)
│   └── utils/                      # Config loader, logger, and in-memory export helpers
└── tests/                          # Automated pytest unit and integration test suites
    ├── conftest.py
    ├── test_utils.py
    ├── test_cleaning.py
    ├── test_viz.py
    ├── test_pipelines.py
    ├── test_fixtures_smoke.py
    └── test_ui_integration.py