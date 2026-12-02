# Student Retention & Predictive Dropout Intelligence Platform

An interactive Python & Streamlit web application that converts a Google Sheets Apps Script macro workflow into a production-ready analytics, financial collections, and dual-engine (Rule-Based + Machine Learning) dropout prediction platform.

## What This App Demonstrates
- **End-to-End Automation Migration:** Translates static spreadsheet macros into modular, testable Python (`pandas`, `numpy`, `plotly`, `scikit-learn`, `streamlit`).
- **100-Point Rule-Based Risk Scoring Engine:** Evaluates 4,105 active learners across 4 weighted behavioral and financial red flags—with a **live What-If Simulator** in the sidebar to stress-test weights and counselor capacity.
- **Predictive ML Lab (Zero API Tokens):** Trains **Logistic Regression** and **Random Forest** models locally on CPU via `scikit-learn` (80/20 stratified split, strict target-leakage prevention), displays ROC-AUC & Feature Importance charts, and surfaces **"Hidden-Risk"** students missed by rigid rules.
- **Actionable Counselor Queue:** Maps every High and Medium Risk student to a driver-specific intervention playbook with 1-click CSV export.
- **Financial Collections Intelligence:** Tracks ₹102.09 Cr scheduled vs. ₹95.96 Cr collected (94.0% efficiency) with Indian currency formatting (`₹ Cr / ₹ L`).
- **AI-Driven Executive Strategy:** Includes both an instant, data-bound executive brief (works with zero API keys) and an optional live **Google Gemini API** strategy generator.

---

## Project Structure
```text
student_retention_app/
├── app.py                  # Main Streamlit dashboard & 6-tab navigation
├── src/
│   ├── data_loader.py      # CSV/Excel/Public Google Sheet loader + INR formatting
│   ├── risk_engine.py      # 100-point Risk Scoring Engine + KPI aggregators
│   ├── ml_models.py        # Local scikit-learn Logistic Regression & Random Forest
│   ├── charts.py           # Interactive Plotly visualizations
│   └── ai_insights.py      # Deterministic brief + optional live Gemini API integration
├── data/
│   └── raw_data.csv        # Anonymized 6,118-row portfolio-safe student dataset
├── .streamlit/config.toml  # Custom executive navy theme (#2B3674)
├── .vscode/launch.json     # One-click F5 run configuration for VS Code
└── requirements.txt        # Pinned dependencies for Streamlit Cloud
```

---

## 1. Run Locally in VS Code

1. **Unzip** the project folder and open `student_retention_app/` in **VS Code** (`File -> Open Folder...`).
2. Open the VS Code integrated terminal (`Ctrl + ~` or `Cmd + ~`) and create a virtual environment:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch the app (or press **F5** using the included `.vscode/launch.json`):
   ```bash
   streamlit run app.py
   ```
   The app will open automatically at `http://localhost:8501`.

---

## 2. Deploy Free to Streamlit Community Cloud (for Your Portfolio)

1. **Portfolio-Safe Anonymized Data:** `data/raw_data.csv` is already anonymized (synthetic student IDs `STU-100001+`, anonymized campus/partner labels, and scrubbed exit notes) while preserving 100% of the underlying KPIs and distributions—ready for a public GitHub repository.
2. Push this folder to a GitHub repository:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Student Retention & Dropout Intelligence App"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo-name>.git
   git push -u origin main
   ```
3. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
4. Click **Create app** → select your repository, branch `main`, and main file path `app.py` → click **Deploy**.
5. *(Optional)* To enable the live Gemini AI Strategy button without asking visitors for a key, go to your deployed app's **Settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your-google-ai-studio-api-key"
   ```
   *(Note: The Rule-Based Risk Engine, Predictive ML Lab, and Instant Executive Brief all run 100% free with zero API tokens.)*
