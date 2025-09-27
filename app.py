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
from dotenv import load_dotenv
load_dotenv()

# ========= CONFIG =========
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
OPENAI_MODEL = "gpt-4o-mini"  # fast + cheap

# ========= OCR HELPERS =========
def extract_text_pdf(file_bytes: io.BytesIO) -> str:
    """Try pdfplumber selectable text first"""
    try:
        with pdfplumber.open(file_bytes) as pdf:
            pages_text = [p.extract_text() or "" for p in pdf.pages]
        return "\n".join(pages_text)
    except Exception:
        return ""

def ocr_pdf(file_bytes: io.BytesIO) -> str:
    """Fallback OCR with Tesseract"""
    text = ""
    with pdfplumber.open(file_bytes) as pdf:
        for page in pdf.pages:
            pil = page.to_image(resolution=200).original
            text += pytesseract.image_to_string(pil, lang="eng") + "\n"
    return text

# ========= JSON SAFE PARSER =========
def safe_json_loads(text: str):
    """Extract JSON block from LLM output safely."""
    if not text:
        return []
    # Match JSON array or object
    match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass
    # fallback: return empty
    return []

# ========= LLM HELPERS =========
def llm_extract_items(raw_text: str):
    prompt = f"""
    You are analyzing OCR text from a grocery bill.
    Extract ONLY the purchased grocery items.
    Ignore addresses, FSSAI, order numbers, invoice/tax info, totals.

    Return a JSON array. Each object must have:
    - item_name (string)
    - quantity (number if available, else null)
    - pack_size (string if available, else null)

    Bill text:
    {raw_text}
    """
    try:
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You are a grocery bill item extractor."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=800,
            temperature=0.0,
        )
        raw_out = resp.choices[0].message.content.strip()
        return safe_json_loads(raw_out)
    except Exception as e:
        st.error(f"LLM extraction failed: {e}")
        return []

def llm_guess_ingredients(item_name: str):
    prompt = f"""
    Guess typical ingredients for this Indian grocery product:
    "{item_name}"

    Return JSON:
    - ingredients: [list of strings]
    - note: short disclaimer
    """
    try:
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role":"system","content":"You are a food ingredients expert."},
                {"role":"user","content":prompt}
            ],
            max_tokens=300,
            temperature=0.2
        )
        raw_out = resp.choices[0].message.content.strip()
        return safe_json_loads(raw_out)
    except Exception as e:
        st.warning(f"LLM ingredient guess failed: {e}")
        return {"ingredients": [], "note": "LLM estimation failed"}

def llm_risk_summary(product: dict):
    prompt = f"""
    Analyze this product and give a short health risk summary.

    {json.dumps(product, indent=2)}

    Return JSON:
    - severity: Low/Medium/High
    - reasons: [list of short reasons]
    - advice: short sentence for consumers
    """
    try:
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role":"system","content":"You are a nutrition assistant."},
                {"role":"user","content":prompt}
            ],
            max_tokens=250,
            temperature=0.2
        )
        raw_out = resp.choices[0].message.content.strip()
        return safe_json_loads(raw_out)
    except Exception as e:
        st.warning(f"LLM risk summary failed: {e}")
        return {"severity":"Unknown","reasons":["LLM failed"],"advice":"-"}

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
    try:
        sat = float(nutr.get("saturated-fat_100g") or 0)
    except: sat = 0
    try:
        salt = float(nutr.get("salt_100g") or 0)
    except: salt = 0
    try:
        sugars = float(nutr.get("sugars_100g") or 0)
    except: sugars = 0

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
st.set_page_config(page_title="NutriBill Prototype", layout="wide")
st.title("🛒 NutriBill — Grocery Bill Analyzer")

uploaded = st.file_uploader("Upload Grocery Bill (PDF)", type=["pdf"])
if uploaded:
    file_bytes = io.BytesIO(uploaded.read())

    # Step 1: OCR
    raw_text = extract_text_pdf(file_bytes)
    if not raw_text or len(raw_text.strip()) < 30:
        file_bytes.seek(0)
        raw_text = ocr_pdf(file_bytes)

    st.subheader("Raw OCR Preview")
    st.text(raw_text[:1000])

    # Step 2: LLM Extract Items
    st.subheader("LLM Extracted Items")
    items = llm_extract_items(raw_text)
    df_items = pd.DataFrame(items)
    st.dataframe(df_items)

    # Step 3: OFF Lookup + Analysis
    results = []
    for item in items:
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
            product = {
                "product_name": item.get("item_name"),
                "ingredients_text": ", ".join(guess.get("ingredients", [])),
                "additives": [],
                "nutriments": {},
                "nutriscore_grade": None,
                "note": guess.get("note")
            }

        # Risk evaluations
        rule_eval = rule_based_risk(product)
        llm_eval = llm_risk_summary(product)

        results.append({**item, **product,
                        "rule_severity": rule_eval["severity"],
                        "rule_reasons": "; ".join(rule_eval["reasons"]),
                        "llm_severity": llm_eval.get("severity"),
                        "llm_reasons": "; ".join(llm_eval.get("reasons", [])) if llm_eval.get("reasons") else "",
                        "llm_advice": llm_eval.get("advice")})

    df_results = pd.DataFrame(results)
    st.subheader("Final Analysis")
    st.dataframe(df_results)

    # Save
    df_results.to_csv("bill_analysis.csv", index=False)
    st.success("Saved to bill_analysis.csv")
