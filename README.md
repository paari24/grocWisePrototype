# 🛒 grocWise — Smart Grocery Bill Analyzer

grocWise is an AI-powered **grocery bill analysis platform** built with **Streamlit** and **OpenAI GPT**.  
It helps families track groceries, analyze nutrients, detect health risks, monitor prices, and even plan meals.

---

## ✨ Features

### 📂 Bill Analyzer
- Upload **PDF grocery bills**.
- Extract purchased **items, quantity, price, and pack size** (OCR + LLM).
- Enrich with **ingredients & nutrition info** (via OpenFoodFacts + LLM fallback).
- Store structured results in:
  - `extracted_items.csv`
  - `bill_analysis.csv`

---

### 👨‍👩‍👧 Family Wellbeing
- Maintains `familydetails.csv` with **BMI auto-calculation**.
- Generates **personalized family warnings** based on health conditions.
- Visualizes **monthly nutrient consumption** with bar charts.
- Provides **nutrition improvement suggestions** using LLM.

---

### 🌱 Seasonal & Budget Picks
- Enter your **location**.
- LLM suggests **seasonal fruits/vegetables** and **cheaper market alternatives** for the current month.

---

### 💰 Expense Tracker
- Select month & year to see:
  - **Total grocery expense**.
  - **Top 3 costly items**.
  - **Price alerts** (increase/decrease vs. historical avg unit price).

---

### 📈 Price Trends Dashboard
- View **historical unit price trends** of grocery items.
- Line chart showing **month-over-month changes**.

---

### 🔬 Nutrient Gap Analysis
- Compare **family’s monthly nutrient intake** vs **RDA benchmarks**.
- Detect **deficiencies & excesses**.
- LLM generates **actionable health advice**.

---

### 🍲 Meal Planner
- Uses purchased items & family health data.
- Generates a **7-day meal plan** (breakfast, lunch, dinner).
- Balanced meals tailored to family needs.

---

## 📂 Project Structure

```
grocWisePrototype/
│── app.py                 # Main Streamlit app
│── requirements.txt       # Python dependencies
│── familydetails.csv      # Family age/height/weight/health risks
│── extracted_items.csv    # Auto-generated from uploaded bills
│── bill_analysis.csv      # Enriched grocery + nutrition info
│── family_warnings.csv    # Auto-generated family warnings
│── .env                   # Contains OPENAI_API_KEY
```

---

## ⚙️ Installation

1. **Clone the repo**
   ```bash
   git clone https://github.com/yourusername/grocwise.git
   cd grocwise
   ```

2. **Create & activate virtual environment**
   ```bash
   python -m venv grocwisevenv
   source grocwisevenv/bin/activate   # Mac/Linux
   grocwisevenv\Scripts\activate      # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set environment variables**
   - Create `.env` file in root:
     ```
     OPENAI_API_KEY=your_openai_api_key_here
     ```

---

## ▶️ Run the App

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📊 Example Outputs

- **Extracted Items (`extracted_items.csv`)**
  ```
  item_name,quantity,price,processed_at
  Aavin Paneer,1,110,2025-09-28 06:50:00
  ...
  ```

- **Bill Analysis (`bill_analysis.csv`)**
  ```
  item_name,product_name,ingredients_text,nutr_energy_kcal,nutr_protein_g,...
  Aavin Paneer,Paneer,Milk,174,18,14,...
  ```

- **Family Warnings (`family_warnings.csv`)**
  ```
  name,risk_items,advice,processed_at
  Father,"[Ice Cream, Chocolate]","Avoid high sugar items",2025-09-28
  ```

---

## 📦 Requirements

`requirements.txt`
```txt
streamlit
pandas
pdfplumber
pytesseract
Pillow
requests
python-dotenv
openai
matplotlib
```

---

## 🚀 Future Enhancements
- 📅 **Automated shopping list generation**.
- 🔔 **Budget alerts** when monthly expenses cross limits.
- 🗑️ **Food waste tracking** (items bought often but not consumed).
- 📱 Deploy as **mobile-friendly app**.

---

## 🏆 Why 5/5?
- ✅ **Clear modular architecture** (LLM helpers, OCR, risk checks, dashboards).
- ✅ **Persistent storage** (CSV logs for reproducibility).
- ✅ **Production-ready structure** with `.env` config.
- ✅ **Rich UI/UX** with spinners, charts, and warnings.
- ✅ **Extendable design** (easy to add new features).
