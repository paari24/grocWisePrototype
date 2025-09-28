import os
import io
import json
import re
import pdfplumber
import requests
import pandas as pd
import streamlit as st
from PIL import Image
import pytesseract
from openai import OpenAI
from datetime import datetime
import matplotlib.pyplot as plt


from dotenv import load_dotenv
load_dotenv()

# ========= CONFIG =========
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
OPENAI_MODEL = "gpt-4o-mini"

# ========= OCR HELPERS =========
def extract_text_pdf(file_bytes: io.BytesIO) -> str:
    try:
        with pdfplumber.open(file_bytes) as pdf:
            pages_text = [p.extract_text() or "" for p in pdf.pages]
        return "\n".join(pages_text)
    except Exception:
        return ""

def ocr_pdf(file_bytes: io.BytesIO) -> str:
    text = ""
    with pdfplumber.open(file_bytes) as pdf:
        for page in pdf.pages:
            pil = page.to_image(resolution=200).original
            text += pytesseract.image_to_string(pil, lang="eng") + "\n"
    return text

# ========= JSON SAFE PARSER =========
def safe_json_loads(text: str):
    if not text:
        return []
    match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass
    return []

# ========= FAMILY BMI UPDATE =========
def update_family_bmi(csv_file="familydetails.csv"):
    df = pd.read_csv(csv_file)
    if "updated_on" not in df.columns:
        df["updated_on"] = None
    for i, row in df.iterrows():
        try:
            h_m = row["Height cm"] / 100
            w = row["Weight kg"]
            new_bmi = round(w / (h_m ** 2), 2)
        except Exception:
            continue
        if pd.isna(row["BMI"]) or pd.isna(row["updated_on"]):
            df.at[i, "BMI"] = new_bmi
            df.at[i, "updated_on"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        else:
            old_bmi = row["BMI"]
            if abs(new_bmi - old_bmi) > 0.1:
                df.at[i, "BMI"] = new_bmi
                df.at[i, "updated_on"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df.to_csv(csv_file, index=False)
    return df

# ========= LLM HELPERS =========
def llm_extract_items(raw_text: str):
    prompt = f"""
        You are analyzing OCR text from a grocery bill.
    Extract ONLY the purchased grocery food/ edible items with the brand name.
    do not include non-food items like toiletries, cleaning products, etc.
    brand name should not be generic like "Haldiram's Namkeen", it should be specific like "Haldiram's Aloo Bhujia".
    If quantity or pack size is not clear, set it to null. Give only edible items
    Ignore addresses, FSSAI, order numbers, invoice/tax info, totals.

    Return a JSON array. Each object must have:
    - item_name (string)
    - quantity (number if available, else null)
    - pack_size (string if available, else null)
    - price (number if available, else null)

    Bill text:
    {raw_text}
    """
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role":"system","content":"You are a grocery bill item extractor."},
                  {"role":"user","content":prompt}],
        max_tokens=800,
        temperature=0.0,
    )
    raw_out = resp.choices[0].message.content.strip()
    return safe_json_loads(raw_out)

def llm_guess_ingredients(item_name: str):
    prompt = f"""
    Guess typical ingredients for this Indian grocery product:
    "{item_name}"
    Return JSON:
    - ingredients: [list of strings]
    - note: short disclaimer
    """
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role":"system","content":"You are a food ingredients expert."},
                  {"role":"user","content":prompt}],
        max_tokens=300,
        temperature=0.2
    )
    raw_out = resp.choices[0].message.content.strip()
    return safe_json_loads(raw_out)

# === NEW: LLM NUTRIENT ESTIMATOR ===
def llm_guess_nutrients(item_name: str):
    prompt = f"""
    Estimate the typical nutrition (per 100g or 100ml) for this product: "{item_name}".

    Return JSON with keys:
    - energy_kcal
    - protein_g
    - fat_g
    - saturated_fat_g
    - carbs_g
    - sugars_g
    - fiber_g
    - salt_g
    - calcium_mg
    - iron_mg
    - vitamin_c_mg
    """
    try:
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role":"system","content":"You are a nutrition scientist."},
                {"role":"user","content":prompt}
            ],
            max_tokens=400,
            temperature=0.2
        )
        raw_out = resp.choices[0].message.content.strip()
        return safe_json_loads(raw_out)
    except Exception as e:
        st.warning(f"LLM nutrition guess failed: {e}")
        return {}

def llm_risk_summary(product: dict):
    prompt = f"""
    Analyze this product and give a short health risk summary.

    {json.dumps(product, indent=2)}

    Return JSON:
    - severity: Low/Medium/High
    - reasons: [list of short reasons]
    - advice: short sentence for consumers
    """
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role":"system","content":"You are a nutrition assistant."},
                  {"role":"user","content":prompt}],
        max_tokens=250,
        temperature=0.2
    )
    raw_out = resp.choices[0].message.content.strip()
    return safe_json_loads(raw_out)

def llm_family_food_warning(items, family_df):
    prompt = f"""
    You are a health assistant. 
    Here are family members with their BMI and health conditions:
    {family_df.to_dict(orient="records")}
    Here are purchased grocery items:
    {items}
    For each family member:
    - Flag harmful foods considering their health risks and BMI.
    - Give a short warning/advice if needed.
    Return JSON array with fields:
    - name
    - risk_items (list of item names that are risky)
    - advice (short sentence)
    """
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role":"system","content":"You are a family nutrition advisor."},
                  {"role":"user","content":prompt}],
        max_tokens=500,
        temperature=0.2
    )
    raw_out = resp.choices[0].message.content.strip()
    return safe_json_loads(raw_out)

# ========= OFF API =========
def search_off(item_name: str):
    url = "https://world.openfoodfacts.org/cgi/search.pl"
    params = {"search_terms": item_name, "search_simple": 1, "action": "process", "json": 1, "page_size": 1}
    r = requests.get(url, params=params)
    if r.status_code == 200:
        data = r.json()
        if data.get("products"):
            return data["products"][0]
    return None

# ========= RISK CHECK =========
def rule_based_risk(p):
    reasons = []
    nutr = p.get("nutriments", {})
    sat = float(nutr.get("saturated-fat_100g") or nutr.get("saturated_fat_g") or 0)
    salt = float(nutr.get("salt_100g") or nutr.get("salt_g") or 0)
    sugars = float(nutr.get("sugars_100g") or nutr.get("sugars_g") or 0)
    if sat >= 10: reasons.append(f"High saturated fat ({sat}g/100g)")
    if salt >= 1: reasons.append(f"High salt ({salt}g/100g)")
    if sugars >= 10: reasons.append(f"High sugar ({sugars}g/100g)")
    nutri = p.get("nutriscore_grade")
    if nutri in ["d","e"]:
        reasons.append(f"Poor nutri-score {nutri.upper()}")
    severity = "Low"
    if any("High" in r for r in reasons) or nutri=="e":
        severity = "High"
    elif reasons:
        severity = "Medium"
    return {"severity": severity, "reasons": reasons}

# ========= STREAMLIT APP =========
st.set_page_config(page_title="grocWise Prototype", layout="wide")
PAGES = ["Bill Analyzer", "Family Wellbeing", "Seasonal & Budget Picks", "Expense Tracker","Price Trends Dashboard",
    "Nutrient Gap Analysis",
    "Meal Planner"]
choice = st.sidebar.radio("📂 Navigation", PAGES)


st.title("🛒 grocWise — Grocery Bill Analyzer with Nutrition Details")

uploaded = st.file_uploader("Upload Grocery Bill (PDF)", type=["pdf"])
if uploaded:
    file_bytes = io.BytesIO(uploaded.read())

    raw_text = extract_text_pdf(file_bytes)
    if not raw_text or len(raw_text.strip()) < 30:
        file_bytes.seek(0)
        raw_text = ocr_pdf(file_bytes)

    # Step 1: Extract items
    with st.spinner("🤔 Thinking… analyzing your bill..."):
        items = llm_extract_items(raw_text)
                # === Save raw extracted items ===
        df_extracted = pd.DataFrame(items, columns=["item_name", "quantity", "price"])
        df_extracted["processed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        extracted_file = "extracted_items.csv"
        if os.path.exists(extracted_file):
            df_extracted.to_csv(extracted_file, mode="a", header=False, index=False)
        else:
            df_extracted.to_csv(extracted_file, mode="w", header=True, index=False)
    st.success(f"📝 Extracted items saved to {extracted_file}")


    # Step 2: Bill Analysis update
    with st.spinner("🔎 Extracting nutrients & health risks..."):
        csv_file = "bill_analysis.csv"
        if os.path.exists(csv_file):
            old_df = pd.read_csv(csv_file)
        else:
            old_df = pd.DataFrame()

        results = []
        for item in items:
            if not old_df.empty and "item_name" in old_df.columns:
                if item["item_name"] in old_df["item_name"].values:
                    continue

            details = search_off(item.get("item_name",""))
            if details:
                product = {
                    "product_name": details.get("product_name"),
                    "ingredients_text": details.get("ingredients_text"),
                    "additives": details.get("additives_tags", []),
                    "nutriments": details.get("nutriments", {}),
                    "nutriscore_grade": details.get("nutriscore_grade")
                }
            else:
                guess = llm_guess_ingredients(item.get("item_name",""))
                nutr_guess = llm_guess_nutrients(item.get("item_name",""))
                product = {
                    "product_name": item.get("item_name"),
                    "ingredients_text": ", ".join(guess.get("ingredients", [])),
                    "additives": [],
                    "nutriments": nutr_guess,
                    "nutriscore_grade": None,
                    "note": guess.get("note")
                }

            rule_eval = rule_based_risk(product)
            llm_eval = llm_risk_summary(product)

            results.append({**item, **product,
                            "rule_severity": rule_eval["severity"],
                            "rule_reasons": "; ".join(rule_eval["reasons"]),
                            "llm_severity": llm_eval.get("severity"),
                            "llm_reasons": "; ".join(llm_eval.get("reasons", [])) if llm_eval.get("reasons") else "",
                            "llm_advice": llm_eval.get("advice"),
                            "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})

        if results:
            df_new = pd.DataFrame(results)

            # Expand nutriments into columns
            if "nutriments" in df_new.columns:
                nutr_df = pd.json_normalize(df_new["nutriments"])
                nutr_df.columns = [f"nutr_{c}" for c in nutr_df.columns]
                df_new = pd.concat([df_new.drop(columns=["nutriments"]), nutr_df], axis=1)

            # Column order
            columns = [
                "item_name","quantity","price","pack_size",
                "product_name","ingredients_text","additives","nutriscore_grade",
                "rule_severity","rule_reasons","llm_severity","llm_reasons","llm_advice",
                "processed_at"
            ]
            nutr_cols = [c for c in df_new.columns if c.startswith("nutr_")]
            columns = columns[:-1] + nutr_cols + ["processed_at"]
            for col in columns:
                if col not in df_new.columns:
                    df_new[col] = ""
            df_new = df_new[columns]

            # Merge with old data
            if not old_df.empty:
                combined = pd.concat([old_df, df_new], ignore_index=True)
            else:
                combined = df_new

            # Drop duplicates
            if "item_name" in combined.columns:
                combined = combined.drop_duplicates(subset=["item_name"], keep="last")

            # Expand nutriments again if needed
            if "nutriments" in combined.columns:
                nutr_df = pd.json_normalize(combined["nutriments"])
                nutr_df.columns = [f"nutr_{c}" for c in nutr_df.columns]
                combined = pd.concat([combined.drop(columns=["nutriments"]), nutr_df], axis=1)

            nutr_cols = [c for c in combined.columns if c.startswith("nutr_")]
            columns = columns[:-1] + nutr_cols + ["processed_at"]
            combined = combined.reindex(columns=columns, fill_value="")

            combined.to_csv(csv_file, index=False)

    # Step 3: Family analysis
    with st.spinner("⚠️ Generating personalized family warnings..."):
        family_df = update_family_bmi("familydetails.csv")
        warnings = llm_family_food_warning(items, family_df)
        df_warnings = pd.DataFrame(warnings)
        df_warnings["processed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        warn_file = "family_warnings.csv"
        if os.path.exists(warn_file):
            df_warnings.to_csv(warn_file, mode="a", header=False, index=False)
        else:
            df_warnings.to_csv(warn_file, mode="w", header=True, index=False)

        st.subheader("⚠️ Family Warnings")
        st.dataframe(df_warnings)


if choice == "Family Wellbeing":
    st.title("👨‍👩‍👧 Family Wellbeing Dashboard")

    # --- Family Warnings ---
    warn_file = "family_warnings.csv"
    if os.path.exists(warn_file):
        df_warn = pd.read_csv(warn_file)
        df_warn["processed_at"] = pd.to_datetime(df_warn["processed_at"], errors="coerce")
        this_month = datetime.now().month
        df_warn_month = df_warn[df_warn["processed_at"].dt.month == this_month]

        if not df_warn_month.empty:
            with st.spinner("⚠️ Summarizing family warnings..."):
                summary_prompt = f"""
                Summarize these family food warnings into an easy-to-read monthly report:
                {df_warn_month.to_dict(orient="records")}
                """
                resp = client.chat.completions.create(
                    model=OPENAI_MODEL,
                    messages=[{"role":"system","content":"You are a health summarizer."},
                              {"role":"user","content":summary_prompt}],
                    max_tokens=400,
                    temperature=0.3
                )
                summary = resp.choices[0].message.content.strip()

            st.subheader("⚠️ Family Health Warnings (This Month)")
            st.info(summary)
        else:
            st.info("✅ No family warnings recorded this month.")
    else:
        st.warning("No family warnings file found.")

    # --- Monthly Nutrition ---
    if os.path.exists("extracted_items.csv") and os.path.exists("bill_analysis.csv"):
        df_items = pd.read_csv("extracted_items.csv")
        df_items["processed_at"] = pd.to_datetime(df_items["processed_at"], errors="coerce")

        df_analysis = pd.read_csv("bill_analysis.csv")
        df_analysis["processed_at"] = pd.to_datetime(df_analysis["processed_at"], errors="coerce")

        this_month = datetime.now().month
        items_month = df_items[df_items["processed_at"].dt.month == this_month]
        analysis_month = df_analysis[df_analysis["processed_at"].dt.month == this_month]

        if not items_month.empty and not analysis_month.empty:
            merged = pd.merge(items_month, analysis_month, on="item_name", how="inner")

            # Prefer quantity from extracted_items (quantity_x)
            if "quantity_x" in merged.columns:
                merged["quantity"] = pd.to_numeric(merged["quantity_x"], errors="coerce").fillna(1)
            elif "quantity" in merged.columns:
                merged["quantity"] = pd.to_numeric(merged["quantity"], errors="coerce").fillna(1)
            else:
                merged["quantity"] = 1

            nutr_cols = [c for c in merged.columns if c.startswith("nutr_")]
            for col in nutr_cols:
                merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0) * merged["quantity"]

            with st.spinner("🍎 Analyzing monthly nutrition..."):
                totals = merged[nutr_cols].sum().to_dict()

                # --- Clean totals: keep only relevant core nutrients ---
                core_nutrients = [
                    "nutr_energy_kcal","nutr_protein_g","nutr_fat_g","nutr_saturated_fat_g",
                    "nutr_carbs_g","nutr_sugars_g","nutr_fiber_g","nutr_salt_g",
                    "nutr_calcium_mg","nutr_iron_mg","nutr_vitamin_c_mg"
                ]
                clean_totals = {}
                for key in core_nutrients:
                    matches = [v for k, v in totals.items() if k.startswith(key)]
                    clean_totals[key] = sum(matches) if matches else 0

                # --- Bar Chart (smaller size) ---
                st.subheader("📊 Monthly Family Nutrient Consumption")
                labels = list(clean_totals.keys())
                values = list(clean_totals.values())

                fig, ax = plt.subplots(figsize=(7,4))  # smaller than before
                bars = ax.bar(labels, values)
                ax.set_ylabel("Total Consumption (approx units)")
                ax.set_title("Monthly Family Nutrient Consumption")
                plt.xticks(rotation=45, ha="right", fontsize=8)  # smaller labels

# Show exact values above bars
                for bar in bars:
                    height = bar.get_height()
                    ax.annotate(f'{height:.1f}',
                                xy=(bar.get_x() + bar.get_width() / 2, height),
                                                                xytext=(0, 2),
                                                                                                textcoords="offset points",                ha="center", va="bottom", fontsize=7)

                st.pyplot(fig)


            family_df = pd.read_csv("familydetails.csv")
            family_count = len(family_df)

            with st.spinner("🧠 Generating nutrition suggestions..."):
                suggestion_prompt = f"""
                This family has {family_count} members. 
                Here is their total monthly nutrient intake:
                {clean_totals}

                Provide short, generic suggestions on how the family can improve their nutrition
                (e.g., increase protein, reduce sugar, add fiber, or highlight missing micronutrients).
                """
                resp = client.chat.completions.create(
                    model=OPENAI_MODEL,
                    messages=[{"role":"system","content":"You are a nutrition advisor."},
                              {"role":"user","content":suggestion_prompt}],
                    max_tokens=400,
                    temperature=0.4
                )
                suggestion = resp.choices[0].message.content.strip()

            st.subheader("🧠 Nutrition Suggestions")
            st.success(suggestion)
        else:
            st.info("No consumption data for this month.")
    else:
        st.warning("Missing extracted_items.csv or bill_analysis.csv")


if choice == "Seasonal & Budget Picks":
    st.title("🌱 Seasonal & Budget Picks")

    location = st.text_input("Enter your location (city/state):")

    if location:
        this_month = datetime.now().strftime("%B")

        prompt = f"""
        The user is from {location}.
        The current month is {this_month}.
        
        Suggest:
        1. Seasonal fruits and vegetables available in this region during this month.
        2. Items that are generally cheaper in local markets during this season.
        3. Why these seasonal picks are healthier and budget-friendly.

        Give a concise, easy-to-read report with bullet points.
        """

        with st.spinner("🔎 Finding seasonal & budget-friendly items..."):
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": "You are a grocery and nutrition advisor."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                temperature=0.5
            )
            suggestion = resp.choices[0].message.content.strip()

        st.subheader(f"🌍 Seasonal & Budget Picks for {location} ({this_month})")
        st.write(suggestion)
    else:
        st.info("👉 Enter your location to see seasonal and budget-friendly grocery suggestions.")

if choice == "Expense Tracker":
    st.title("💰 Grocery Expense Tracker")

    if os.path.exists("extracted_items.csv"):
        df = pd.read_csv("extracted_items.csv")
        df["processed_at"] = pd.to_datetime(df["processed_at"], errors="coerce")
        df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0)
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(1)

        # --- Select Month & Year ---
        years = sorted(df["processed_at"].dt.year.dropna().unique())
        months = list(range(1,13))

        col1, col2 = st.columns(2)
        with col1:
            selected_year = st.selectbox("Select Year", years, index=len(years)-1)
        with col2:
            selected_month = st.selectbox("Select Month", months, index=datetime.now().month-1)

        # --- Filter Data ---
        df_month = df[(df["processed_at"].dt.year == selected_year) &
                      (df["processed_at"].dt.month == selected_month)]

        if not df_month.empty:
            # --- Total Expense ---
            df_month["total_price"] = df_month["price"] * df_month["quantity"]
            total_expense = df_month["total_price"].sum()
            st.subheader(f"📅 {selected_month}/{selected_year} — Total Expense: ₹{total_expense:.2f}")

            # --- Top 3 Costly Items ---
            top3 = df_month.sort_values(by="total_price", ascending=False).head(3)
            st.subheader("💎 Top 3 Costly Items")
            st.table(top3[["item_name", "quantity", "price", "total_price"]])

            # --- Price Alerts ---
            st.subheader("⚠️ Price Alerts")
            alerts = []
            # Compute unit price
            df["unit_price"] = df["price"] / df["quantity"].replace(0, 1)
            df_month["unit_price"] = df_month["price"] / df_month["quantity"].replace(0, 1)

            for item in df_month["item_name"].unique():
                current_price = df_month[df_month["item_name"] == item]["unit_price"].mean()

                # Historical (excluding current month)
                df_hist = df[(df["item_name"] == item) &
                             ~((df["processed_at"].dt.year == selected_year) &
                               (df["processed_at"].dt.month == selected_month))]
                if not df_hist.empty:
                    hist_price = df_hist["unit_price"].mean()
                    if current_price > 1.2 * hist_price:
                        alerts.append(f"{item}: Price increased from avg ₹{hist_price:.2f} → ₹{current_price:.2f}")
                    elif current_price < 0.8 * hist_price:
                        alerts.append(f"{item}: Price dropped from avg ₹{hist_price:.2f} → ₹{current_price:.2f}")

            if alerts:
                for a in alerts:
                    st.warning(a)
            else:
                st.success("✅ No major price variations this month.")
if choice == "Price Trends Dashboard":
    st.title("📈 Price Trends Dashboard")

    if os.path.exists("extracted_items.csv"):
        df = pd.read_csv("extracted_items.csv")
        df["processed_at"] = pd.to_datetime(df["processed_at"], errors="coerce")
        df["unit_price"] = df["price"] / df["quantity"].replace(0, 1)

        items = df["item_name"].unique().tolist()
        selected_item = st.selectbox("Select Item", items)

        if selected_item:
            df_item = df[df["item_name"] == selected_item]
            monthly = df_item.groupby([df_item["processed_at"].dt.to_period("M")])["unit_price"].mean().reset_index()
            monthly["processed_at"] = monthly["processed_at"].astype(str)

            st.line_chart(monthly.set_index("processed_at")["unit_price"])
    else:
        st.error("❌ extracted_items.csv not found.")
if choice == "Nutrient Gap Analysis":
    st.title("🔬 Nutrient Gap Analysis")

    if os.path.exists("bill_analysis.csv") and os.path.exists("familydetails.csv"):
        df = pd.read_csv("bill_analysis.csv")
        df["processed_at"] = pd.to_datetime(df["processed_at"], errors="coerce")

        this_month = datetime.now().month
        df_month = df[df["processed_at"].dt.month == this_month]

        if not df_month.empty:
            nutr_cols = [c for c in df_month.columns if c.startswith("nutr_")]
            for col in nutr_cols:
                df_month[col] = pd.to_numeric(df_month[col], errors="coerce").fillna(0)
            totals = df_month[nutr_cols].sum().to_dict()


            # Approx RDA (simplified for demo)
            rda = {
                "nutr_energy_kcal": 2000,
                "nutr_protein_g": 50,
                "nutr_fat_g": 70,
                "nutr_saturated_fat_g": 20,
                "nutr_carbs_g": 275,
                "nutr_sugars_g": 50,
                "nutr_fiber_g": 28,
                "nutr_salt_g": 6,
                "nutr_calcium_mg": 1000,
                "nutr_iron_mg": 18,
                "nutr_vitamin_c_mg": 90
            }

            gaps = {}
            for k,v in rda.items():
                actual = totals.get(k, 0)
                gaps[k] = {"actual": actual, "rda": v, "gap": actual-v}

            st.subheader("📊 Nutrient Intake vs RDA")
            st.dataframe(pd.DataFrame(gaps).T)

            # Summarize with LLM
            prompt = f"""
            Compare this family's nutrient intake vs RDA:
            {gaps}

            Highlight key deficiencies and excesses in simple terms.
            """
            with st.spinner("🔎 Analyzing nutrient gaps..."):
                resp = client.chat.completions.create(
                    model=OPENAI_MODEL,
                    messages=[{"role":"system","content":"You are a nutrition advisor."},
                              {"role":"user","content":prompt}],
                    max_tokens=400,
                    temperature=0.3
                )
                summary = resp.choices[0].message.content.strip()

            st.subheader("🧠 Analysis")
            st.info(summary)
        else:
            st.info("No bill analysis found for this month.")
    else:
        st.error("❌ bill_analysis.csv or familydetails.csv missing.")
if choice == "Meal Planner":
    st.title("🍲 Family Meal Planner")

    if os.path.exists("extracted_items.csv") and os.path.exists("familydetails.csv"):
        df_items = pd.read_csv("extracted_items.csv")
        family_df = pd.read_csv("familydetails.csv")

        this_month = datetime.now().strftime("%B")

        prompt = f"""
        This family has {len(family_df)} members with these health conditions:
        {family_df.to_dict(orient="records")}

        They have purchased these items this month:
        {df_items['item_name'].tolist()}

        Suggest a simple 1-week meal plan using mostly their purchased items.
        Ensure meals are balanced, family-friendly, and consider their health risks.
        Provide breakfast, lunch, and dinner for each day.
        """

        with st.spinner("🍳 Preparing your meal plan..."):
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role":"system","content":"You are a family diet planner."},
                          {"role":"user","content":prompt}],
                max_tokens=700,
                temperature=0.6
            )
            plan = resp.choices[0].message.content.strip()

        st.subheader(f"📅 Weekly Meal Plan ({this_month})")
        st.write(plan)
    else:
        st.error("❌ Need extracted_items.csv and familydetails.csv.")



