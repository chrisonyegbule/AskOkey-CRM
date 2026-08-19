import json
import pandas as pd
import numpy as np
import streamlit as st
import altair as alt
import base64
from pathlib import Path
from datetime import datetime, date
from typing import Any, Dict, List, Optional, Tuple, Set
from itertools import combinations
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import urllib.parse

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False

PROPENSITY_HORIZON_DAYS = 60
MIN_PROPENSITY_TRAINING_ROWS = 50
MIN_PROPENSITY_POSITIVES = 10

# -----------------------------
# Configuration & Constants
# -----------------------------
APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"  # New Data Directory

# Safety check: Create data dir if missing
if not DATA_DIR.exists():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

APP_TITLE = "AskOkey — Bespoke CRM"
LOGO_PATH = DATA_DIR / "askokey_logo.png"
FAVICON = DATA_DIR / "askokey_favicon.png"
INTERACTION_FILE = DATA_DIR / "askokey_interactions.csv"
NOTES_FILE = DATA_DIR / "askokey_notes.json"

# BRAND COLORS
COLOR_BUTTON = "#E6AF2E"   # Yellow (Primary)
COLOR_TEXT = "#28261B"     # Black
COLOR_CREAM = "#FFFEF4"    # Background
COLOR_GREY_DARK = "#3F3C30" 
COLOR_SECONDARY = "#3F3C30" # Dark border color

# STATUS COLORS
COLOR_SUCCESS = "#3B9B5E" # Green
COLOR_WARNING = "#FFAF31" # Yellow
COLOR_ERROR = "#C3181A"   # Red
COLOR_INFO = "#1761C0"    # Blue

# HARDCODED EXCLUSIONS
DEFAULT_EXCLUDE_CUSTOMERS = {
    "61e59f177bfaee0016617cc4","63aa6e4b09495100167538cf","63f6bf1dbf4c4100144bc5a7",
    "6426cc274356c000145be21b","6444425a20968a0014e5d125","6454e3aec7f48a0014cef92f",
    "646d4404e6902900146b12d9","65e602408b014800153e298e","678d1576304a3400157b8df4",
    "67c1401c22dcf70015cef6c5","61dfb708dd397200166893b3","67e940ed30bdce0015a0a0e2",
    "67d9f653ce4d3500153d3751","61e50f712e5a8000164f8c37",
}

# PRODUCT HIERARCHY
BESPOKE_CATEGORIES: Set[str] = {"Suits", "Jackets", "Trousers", "Three Piece Suits", "Shirts", "Coats", "Waistcoats"}
MTM_CATEGORIES: Set[str] = {"MTM Suits", "MTM Jackets", "MTM Trousers", "MTM Three Piece Suits", "MTM Waistcoats"}
ACCESSORIES_CATEGORIES: Set[str] = {"Braces", "Ties", "Socks", "Pocket Squares", "Accessories", "Neckties"}

# -----------------------------
# Utilities
# -----------------------------
def get_base64_image(image_path):
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except Exception:
        return ""

def _try_parse_oid(x: Any) -> Optional[str]:
    if isinstance(x, dict) and "$oid" in x: return str(x["$oid"])
    if x is None: return None
    return str(x)

def _try_parse_date(x: Any) -> Optional[pd.Timestamp]:
    if isinstance(x, dict) and "$date" in x:
        try: return pd.to_datetime(x["$date"], utc=True)
        except: return None
    try: return pd.to_datetime(x, utc=True)
    except: return None

def safe_get(d: Any, path: str, default=None):
    cur = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur: return default
        cur = cur[k]
    return cur

def normalize_email(x: Any) -> str:
    return (str(x).strip().lower()) if x is not None else ""

def normalize_name(first: Any, last: Any) -> str:
    f, l = str(first).strip() if first else "", str(last).strip() if last else ""
    full = (f + " " + l).strip()
    return full if full else "(No Name)"

def money(x: Any) -> float:
    try: return float(x)
    except: return 0.0

# -----------------------------
# CRM Functions
# -----------------------------
def load_interactions() -> pd.DataFrame:
    if INTERACTION_FILE.exists():
        try:
            df = pd.read_csv(INTERACTION_FILE)
            df['date'] = pd.to_datetime(df['date'])
            return df
        except Exception:
            return pd.DataFrame(columns=["customer_key", "date", "type", "note"])
    return pd.DataFrame(columns=["customer_key", "date", "type", "note"])

def log_interaction(customer_key: str, interaction_type: str, note: str, interaction_date: date):
    dt_str = interaction_date.strftime("%Y-%m-%d %H:%M:%S")
    new_row = pd.DataFrame([{
        "customer_key": customer_key,
        "date": dt_str,
        "type": interaction_type,
        "note": note
    }])
    if INTERACTION_FILE.exists():
        new_row.to_csv(INTERACTION_FILE, mode='a', header=False, index=False)
    else:
        new_row.to_csv(INTERACTION_FILE, mode='w', header=True, index=False)

def get_last_contact(interactions_df: pd.DataFrame, customer_key: str) -> float:
    if interactions_df.empty: return 9999.0
    cust_int = interactions_df[interactions_df["customer_key"] == customer_key]
    if cust_int.empty: return 9999.0
    last_date = cust_int["date"].max()
    return (pd.Timestamp.now() - last_date).total_seconds() / 86400.0

# --- NOTE HANDLING (DOSSIER) ---
def load_notes() -> Dict[str, Any]:
    if NOTES_FILE.exists():
        try:
            data = json.loads(NOTES_FILE.read_text(encoding='utf-8'))
            return data
        except: return {}
    return {}

def save_client_data(customer_key: str, field: str, value: Any):
    notes = load_notes()
    if customer_key not in notes: notes[customer_key] = {}
    if not isinstance(notes[customer_key], dict): notes[customer_key] = {} 
    
    if isinstance(value, date):
        notes[customer_key][field] = value.isoformat()
    else:
        notes[customer_key][field] = value
        
    NOTES_FILE.write_text(json.dumps(notes, indent=2), encoding='utf-8')

def get_client_data(customer_key: str, field: str, default: Any = ""):
    notes = load_notes()
    client_data = notes.get(customer_key, {})
    if isinstance(client_data, dict):
        return client_data.get(field, default)
    return default

# -----------------------------
# Data Loading
# -----------------------------
@st.cache_data(show_spinner=False)
def load_fabrics_df() -> Tuple[pd.DataFrame, str]:
    candidates = [
        DATA_DIR / "prod-db.fabrics.json",
        APP_DIR / "prod-db.fabrics.json",
    ]
    p = next((c for c in candidates if c.exists()), None)
    if not p: return pd.DataFrame(), "Fabrics file not found."
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "data" in raw: raw = raw["data"]
        df = pd.json_normalize(raw)
        
        if "_id.$oid" in df.columns: df["fabric_id"] = df["_id.$oid"].astype(str)
        elif "_id" in df.columns: df["fabric_id"] = df["_id"].apply(lambda x: _try_parse_oid(x) or str(x))
        elif "id" in df.columns: df["fabric_id"] = df["id"].astype(str)
        
        brand_col = next((c for c in df.columns if c.lower() in {"millname", "mill_name", "brand", "brandname", "mill"}), None)
        if not brand_col: brand_col = next((c for c in df.columns if c.lower().endswith(".brand") or c.lower().endswith(".millname")), None)
        df["brand"] = df[brand_col].astype(str) if brand_col else ""
        
        name_col = next((c for c in df.columns if c.lower() in {"name", "title", "displayname"}), None)
        df["fabric_name"] = df[name_col].astype(str) if name_col else ""
        
        img_col = next((c for c in df.columns if c.lower() in {"imageurl", "image", "swatch"}), None)
        df["image_url"] = df[img_col].astype(str) if img_col else ""
        df["price_val"] = pd.to_numeric(df["price"], errors='coerce').fillna(0)

        keep = [c for c in ["fabric_id", "fabric_name", "brand", "price_val", "image_url"] if c in df.columns]
        return df[keep].drop_duplicates() if keep else df, f"Loaded: {p.name}"
    except Exception as e:
        return pd.DataFrame(), f"Error: {e}"

@st.cache_data(show_spinner=True)
def load_orders_from_upload(uploaded) -> List[Dict[str, Any]]:
    raw = json.loads(uploaded.getvalue().decode("utf-8"))
    return raw["data"] if isinstance(raw, dict) and "data" in raw else raw

def explode_orders_to_lineitems(orders: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for o in orders:
        c_id = _try_parse_oid(safe_get(o, "customer_id")) or safe_get(o, "customer_id.$oid") or ""
        c_email = normalize_email(safe_get(o, "customerEmail"))
        if c_id in DEFAULT_EXCLUDE_CUSTOMERS or c_email in DEFAULT_EXCLUDE_CUSTOMERS: continue
        
        oid = _try_parse_oid(safe_get(o, "_id")) or safe_get(o, "_id.$oid") or ""
        onum = safe_get(o, "orderNumber", "")
        odt = _try_parse_date(safe_get(o, "orderedAt")) or _try_parse_date(safe_get(o, "createdAt"))
        c_name = normalize_name(safe_get(o, "customerFirstName"), safe_get(o, "customerLastName"))
        
        # EXTRACT LOCATION & MOBILE
        city = safe_get(o, "shippingAddress.city") or safe_get(o, "billingAddress.city") or ""
        country = safe_get(o, "shippingAddress.country") or safe_get(o, "billingAddress.country") or ""
        phone = safe_get(o, "shippingAddress.mobileNumber") or safe_get(o, "billingAddress.mobileNumber") or safe_get(o, "customerPhone") or ""
        
        items = safe_get(o, "lineItems", []) or []
        if not items:
            rows.append({
                "order_id": oid, "order_number": onum, "ordered_at": odt,
                "customer_id": c_id, "customer_email": c_email, "customer_name": c_name,
                "primary_category": "", "product_name": "", "fabric_id": "", "fabric_name_order": "",
                "quantity": 0, "price": 0.0, "line_total": 0.0,
                "product_image_url": "", "city": city, "country": country, "phone": phone
            })
            continue
            
        for li in items:
            qty = int(money(safe_get(li, "quantity")))
            price = money(safe_get(li, "price")) # This is the total price for the line (Price * Qty is already done in JSON)
            fab_name = safe_get(li, "fabricName", "")
            
            raw_imgs = safe_get(li, "productImageURLs", [])
            prod_img = ""
            if isinstance(raw_imgs, list) and len(raw_imgs) > 0:
                prod_img = raw_imgs[0]
            elif isinstance(raw_imgs, str):
                prod_img = raw_imgs

            rows.append({
                "order_id": oid, "order_number": onum, "ordered_at": odt,
                "customer_id": c_id, "customer_email": c_email, "customer_name": c_name,
                "lineitem_id": _try_parse_oid(safe_get(li, "_id")) or "",
                "primary_category": safe_get(li, "primaryCategoryName", ""),
                "product_name": safe_get(li, "productName", ""),
                "fabric_id": _try_parse_oid(safe_get(li, "fabric_id")) or "",
                "fabric_name_order": fab_name,
                "quantity": qty, 
                "price": price, 
                "line_total": price, # <--- FIX: Use price directly (User confirmed price is total)
                "product_image_url": prod_img,
                "city": city, "country": country, "phone": phone 
            })
    df = pd.DataFrame(rows)
    if "ordered_at" in df.columns:
        df["ordered_at"] = pd.to_datetime(df["ordered_at"], utc=True, errors="coerce")
    return df

def enrich_with_fabrics(df_li: pd.DataFrame, fabrics_df: pd.DataFrame) -> pd.DataFrame:
    df_li["fabric_brand"] = ""
    df_li["fabric_name"] = df_li["fabric_name_order"]
    df_li["swatch_img"] = ""

    if not fabrics_df.empty and "fabric_id" in fabrics_df.columns:
        f = fabrics_df[["fabric_id", "fabric_name", "brand", "image_url"]].drop_duplicates(subset=["fabric_id"])
        df_merged = df_li.merge(f, on="fabric_id", how="left", suffixes=("", "_db"))
        
        if "brand" in df_merged.columns: df_li["fabric_brand"] = df_merged["brand"].fillna("")
        if "fabric_name_db" in df_merged.columns:
             df_li["fabric_name"] = df_li["fabric_name_order"].where(
                 df_li["fabric_name_order"].str.len() > 0, df_merged["fabric_name_db"])
        if "image_url" in df_merged.columns: df_li["swatch_img"] = df_merged["image_url"].fillna("")

    condition = (df_li["primary_category"].isin(ACCESSORIES_CATEGORIES)) & (df_li["swatch_img"] == "")
    df_li.loc[condition, "swatch_img"] = df_li.loc[condition, "product_image_url"]
    return df_li.fillna("")

# -----------------------------
# CRM Intelligence Helpers
# -----------------------------
def safe_parse_date(date_val: Any) -> Optional[date]:
    if not date_val: return None
    if isinstance(date_val, date): return date_val
    try: return datetime.strptime(str(date_val)[:10], "%Y-%m-%d").date()
    except: return None

def map_display_category(cat: str) -> str:
    if not cat: return "Other"
    if cat in MTM_CATEGORIES: return cat.replace("MTM ", "")
    if cat in ACCESSORIES_CATEGORIES: return "Accessories"
    return cat

def build_daily_concierge_queue(meta_df: pd.DataFrame, today: date, notes: dict) -> pd.DataFrame:
    records = []
    for cust_key, row in meta_df.iterrows():
        follow_str = notes.get(cust_key, {}).get("follow_up_date")
        follow_date = safe_parse_date(follow_str)
        is_overdue = (follow_date and follow_date <= today)
        
        first_order = row.get("first_order_date")
        anniv = (pd.notnull(first_order) and first_order.month == today.month)
            
        avg_gap = row.get("avg_gap", 0)
        recency = row.get("recency_days", 0)
        segment = str(row.get("Segment", ""))
        lapsed = ("Off Rhythm" in segment or (avg_gap > 0 and recency > avg_gap * 1.25))
        high_value = ("Elite" in segment or "Top" in segment)
        contact_days = row.get("days_since_contact", 9999)
        no_contact = (contact_days > 30)
        no_follow = (follow_date is None)
        
        score = 0
        reasons = []
        if is_overdue:
            score += 40
            reasons.append("Follow-up overdue")
        if lapsed:
            score += 25
            reasons.append("Past usual reorder window" if recency > avg_gap * 1.25 else "Off Rhythm")
        if high_value:
            score += 20
            reasons.append("High-value client")
        if anniv:
            score += 10
            reasons.append("Anniversary month")
        if no_contact:
            score += 10
            reasons.append(f"No contact in {int(contact_days) if contact_days < 9999 else 'many'} days")
        if no_follow:
            score += 5
            reasons.append("No follow-up scheduled")
            
        score = min(score, 100)
        action = "Personal wardrobe check-in"
        if is_overdue: action = "Complete scheduled follow-up"
        elif anniv: action = "Send anniversary wardrobe check-in"
        elif lapsed: action = "Re-engage with seasonal recommendation"
        elif row.get("frequency", 0) < 3: action = "Nurture next commission"
            
        records.append({
            "customer_key": cust_key,
            "Priority": score,
            "Why now": " · ".join(reasons) if reasons else "Routine check-in",
            "Suggested action": action,
            "Next follow-up": follow_date,
            "is_overdue": bool(is_overdue)
        })
    return pd.DataFrame(records) if records else pd.DataFrame(columns=["customer_key", "Priority", "Why now", "Suggested action", "Next follow-up", "is_overdue"])

def calc_reorder_timing(recency, avg_gap, freq):
    if freq < 2 or avg_gap <= 0:
        return "Building purchase history — reorder timing will improve after another order.", COLOR_INFO
    if recency >= avg_gap * 1.25:
        return "Past usual reorder window", COLOR_ERROR
    if recency >= avg_gap * 0.80:
        return "Approaching usual reorder window", COLOR_WARNING
    return "Within usual purchase rhythm", COLOR_SUCCESS

def build_wardrobe_coverage(cust_li: pd.DataFrame):
    cats = ["Suits", "Jackets", "Trousers", "Three Piece Suits", "Shirts", "Coats", "Waistcoats", "Accessories"]
    if cust_li.empty:
        return pd.DataFrame([{"Category": c, "Status": "Not yet purchased", "Items": 0, "Most Recent": ""} for c in cats])
    cust_li = cust_li.copy()
    cust_li["display_cat"] = cust_li["primary_category"].apply(map_display_category)
    records = []
    for c in cats:
        c_items = cust_li[cust_li["display_cat"] == c]
        if not c_items.empty:
            recent_item = c_items.sort_values("ordered_at", ascending=False).iloc[0]["product_name"]
            records.append({"Category": c, "Status": "Owned", "Items": len(c_items), "Most Recent": recent_item})
        else:
            records.append({"Category": c, "Status": "Not yet purchased", "Items": 0, "Most Recent": ""})
    return pd.DataFrame(records)

def get_next_best_product(coverage_df: pd.DataFrame, basket_df: pd.DataFrame, tier: str):
    owned = coverage_df[coverage_df["Status"] == "Owned"]["Category"].tolist()
    missing = coverage_df[coverage_df["Status"] == "Not yet purchased"]["Category"].tolist()
    if not missing: return "Complete Collection", "Client owns items across all core categories."
    candidates = {}
    if not basket_df.empty:
        basket_mapped = basket_df.copy()
        basket_mapped["Item A"] = basket_mapped["Item A"].apply(map_display_category)
        basket_mapped["Item B"] = basket_mapped["Item B"].apply(map_display_category)
        for _, row in basket_mapped.iterrows():
            a, b, freq = row["Item A"], row["Item B"], row["frequency"]
            if a in owned and b in missing: candidates[b] = candidates.get(b, 0) + freq
            if b in owned and a in missing: candidates[a] = candidates.get(a, 0) + freq
    if candidates:
        best_cat = max(candidates.items(), key=lambda x: x[1])[0]
        owned_disp = ', '.join(owned[:2]) if owned else 'similar items'
        return best_cat, f"Similar clients who own {owned_disp} often add {best_cat.lower()}."
    fallback_priority = ["Shirts", "Trousers", "Jackets", "Accessories"]
    if "Bespoke" in tier or "MTM" in tier: fallback_priority = ["Shirts", "Trousers", "Jackets", "Coats", "Accessories"]
    for p in fallback_priority:
        if p in missing: return p, "Suggested progression based on client tier and current wardrobe."
    return missing[0], "Suggested next category."

def build_winback_list(meta_df: pd.DataFrame):
    if meta_df.empty: return pd.DataFrame(columns=["customer_key", "Suggested message angle"])
    median_spend = meta_df["monetary"].median()
    mask = pd.Series(False, index=meta_df.index)
    for cust_key, row in meta_df.iterrows():
        segment = str(row.get("Segment", ""))
        spend = row.get("monetary", 0)
        if "Elite" in segment or "Top" in segment or spend > median_spend:
            avg_gap, recency = row.get("avg_gap", 0), row.get("recency_days", 0)
            if "Off Rhythm" in segment or (avg_gap > 0 and recency > avg_gap * 1.25) or recency > 90:
                mask[cust_key] = True
    winback = meta_df[mask].copy()
    if winback.empty: return pd.DataFrame(columns=["customer_key", "Suggested message angle"])
    def get_msg(row):
        anniv = pd.notnull(row.get("first_order_date")) and row["first_order_date"].month == date.today().month
        rec, gap, sp = row.get("recency_days", 0), row.get("avg_gap", 0), row.get("monetary", 0)
        if anniv: return "Anniversary wardrobe review"
        if gap > 0 and rec > gap * 1.25: return "Seasonal wardrobe refresh"
        if sp > median_spend and rec > 180: return "Private fabric preview"
        return "Personal check-in"
    winback["Suggested message angle"] = winback.apply(get_msg, axis=1)
    return winback

# -----------------------------
# Segmentation
# -----------------------------
def determine_client_tier(categories: pd.Series) -> str:
    unique_cats = set(categories.dropna().unique())
    if not unique_cats.isdisjoint(BESPOKE_CATEGORIES): return "Bespoke"
    elif not unique_cats.isdisjoint(MTM_CATEGORIES): return "MTM"
    else: return "Accessory/Standard"

def build_advanced_features(df_li: pd.DataFrame, now: pd.Timestamp) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df_li.copy()
    g = df.groupby("customer_key", dropna=False)
    
    last_order = g["ordered_at"].max()
    first_order = g["ordered_at"].min()
    recency_days = (now - last_order).dt.total_seconds() / 86400.0
    frequency = g["order_id"].nunique()
    monetary = g["line_total"].sum()
    client_tier = df.groupby("customer_key")["primary_category"].apply(determine_client_tier)

    # Get Latest Location/Phone
    latest_contact_info = df.sort_values("ordered_at").groupby("customer_key")[["city", "country", "phone"]].last()

    def calc_avg_gap(sub):
        if len(sub) < 2: return 0
        dates = sub["ordered_at"].sort_values().dropna()
        if len(dates) < 2: return 0
        return dates.diff().mean().total_seconds() / 86400.0

    avg_purchase_gap = df.groupby("customer_key").apply(calc_avg_gap)
    
    meta = pd.DataFrame({
        "recency_days": recency_days.fillna(9999),
        "frequency": frequency,
        "monetary": monetary,
        "Client_Tier": client_tier,
        "avg_gap": avg_purchase_gap,
        "first_order_date": first_order
    })

    meta = meta.join(latest_contact_info)
    
    interactions = load_interactions()
    meta["days_since_contact"] = meta.index.map(lambda x: get_last_contact(interactions, x))

    if len(meta) > 5:
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        monetary_log = np.log1p(meta[["monetary"]]) 
        meta["cluster_id"] = kmeans.fit_predict(monetary_log)
        cluster_map = meta.groupby("cluster_id")["monetary"].mean().sort_values().index
        rank_map = {old: new for new, old in enumerate(cluster_map)}
        meta["Spend_Score"] = meta["cluster_id"].map(rank_map) 
    else:
        meta["Spend_Score"] = 0 

    def get_segment(row):
        score = row["Spend_Score"]
        tier = row["Client_Tier"]
        recency = row["recency_days"]
        freq = row["frequency"]
        gap = row["avg_gap"]
        
        prefix = "🌱"
        if score == 3: prefix = "🏆 Elite"
        elif score == 2: prefix = "💎 Top"
        elif score == 1: prefix = "🚀 Rising"

        if freq < 3:
            if recency > 75: return f"⚠️ Needs Nurturing {tier}"
            else: return f"{prefix} New {tier}"

        if freq >= 3:
            risk_threshold = max(gap * 1.5, 90) 
            if recency > risk_threshold: return f"⚠️ Off Rhythm {tier}"
        return f"{prefix} {tier}"

    meta["Segment"] = meta.apply(get_segment, axis=1)
    recency_score = 1.0 / (1.0 + meta["recency_days"])
    feats_num = pd.DataFrame({
        "recency": recency_score,
        "freq": meta["frequency"],
        "monetary": np.log1p(meta["monetary"]) 
    })
    cat_pivot = df.pivot_table(index="customer_key", columns="primary_category", values="line_total", aggfunc="sum", fill_value=0)
    cat_share = cat_pivot.div(cat_pivot.sum(axis=1), axis=0).fillna(0)
    scaler = StandardScaler()
    feats_scaled = pd.DataFrame(scaler.fit_transform(feats_num), index=feats_num.index, columns=feats_num.columns)
    X_final = pd.concat([cat_share, feats_scaled], axis=1).fillna(0)
    return X_final, meta

# -----------------------------
# Market Basket & Email
# -----------------------------
@st.cache_data(show_spinner=False)
def get_frequently_bought_together(_df_li: pd.DataFrame, min_support: int = 2) -> pd.DataFrame:
    df = _df_li.copy()
    df = df[df['primary_category'].str.len() > 1]
    transactions = df.groupby("order_id")['primary_category'].apply(lambda x: sorted(list(set(x)))).tolist()
    pair_counts = Counter()
    for trans in transactions:
        if len(trans) < 2: continue
        for pair in combinations(trans, 2):
            pair_counts[pair] += 1
    if not pair_counts: return pd.DataFrame()
    res = pd.DataFrame.from_dict(pair_counts, orient='index').reset_index()
    res.columns = ['pair', 'frequency']
    res['Item A'] = res['pair'].apply(lambda x: x[0])
    res['Item B'] = res['pair'].apply(lambda x: x[1])
    return res[res['frequency'] >= min_support].sort_values("frequency", ascending=False)

def generate_sartorial_email(client_name, tier, segment, recommendations, fabric_brands):
    first_name = client_name.split(" ")[0].title() if client_name else "Sir"
    fabric_mention = ""
    if fabric_brands and len(fabric_brands) > 0:
        main_brand = fabric_brands[0]
        if main_brand:
            fabric_mention = f" I thought the texture of this specific {main_brand} cloth might appeal to your taste."

    rec_text = "our latest commissions"
    if recommendations:
        rec_text = f"a classic {recommendations[0]}"
    
    subject = ""
    body = ""
    
    if "Elite" in segment:
        subject = f"For your collection, {first_name}"
        body = f"""Dear {first_name},

I trust you are keeping well.

I was reviewing your profile and reflecting on how your wardrobe has evolved with us. Given the commissions we’ve crafted for you, I came across something that I felt belonged in your rotation.

We have access to {rec_text} that pairs exceptionally well with your existing pieces.{fabric_mention}

It is a rare length, so I wanted to share it with you privately before it goes to the general floor.

Would you be open to seeing a swatch?

Warmly,
[Your Name]"""

    elif "New" in segment or "Nurturing" in segment:
        subject = f"Thinking of your next commission, {first_name}"
        body = f"""Dear {first_name},

I hope you have been enjoying your recent commission. 

It takes time to build a truly versatile wardrobe, and I wanted to offer a thought on what might come next. Based on your start with us, {rec_text} would be the natural progression to expand your options.{fabric_mention}

We are currently cutting some beautiful lengths for the upcoming season. Shall I set one aside for you to look at?

Best regards,
[Your Name]"""

    elif "Off Rhythm" in segment:
        subject = f"A thought for the season, {first_name}"
        body = f"""Dear {first_name},

It has been a little while since we last spoke, and I wanted to personally check in.

I was looking through our new arrivals and saw {rec_text} that immediately brought you to mind.{fabric_mention} It has the kind of character I know you appreciate.

I would love to welcome you back to the atelier to see it in person. Are you around this week?

Kind regards,
[Your Name]"""

    else:
        subject = f"A sartorial suggestion, {first_name}"
        body = f"""Dear {first_name},

I wanted to share a quick thought for your wardrobe.

We have just received some exceptional cloth that I think you would value. Specifically, {rec_text} would integrate perfectly with what you already own.

Would you like me to send over some images?

Best,
[Your Name]"""

    return subject, body

# -----------------------------
# Propensity Model
# -----------------------------
@st.cache_data(show_spinner=False)
def build_propensity_training_data(dfli: pd.DataFrame, horizon_days: int) -> Tuple[pd.DataFrame, List[str], dict]:
    snapshots = []
    
    orders_df = dfli.groupby(['customer_key', 'order_id', 'ordered_at']).agg(
        order_total=('line_total', 'sum')
    ).reset_index()
    orders_df = orders_df.sort_values('ordered_at')
    
    max_date = dfli['ordered_at'].max()
    if pd.isna(max_date):
        return pd.DataFrame(), [], {"error": "No valid dates"}
    censor_limit = max_date - pd.Timedelta(days=horizon_days)
    
    interactions = load_interactions()
    dfli_grouped = dict(tuple(dfli.groupby('customer_key')))
    interactions_grouped = dict(tuple(interactions.groupby('customer_key'))) if not interactions.empty else {}
    
    for cust, group in orders_df.groupby('customer_key'):
        cust_li = dfli_grouped.get(cust, pd.DataFrame())
        cust_ints = interactions_grouped.get(cust, pd.DataFrame())
        
        valid_dates = group['ordered_at'].unique()
        for snap_date in valid_dates:
            snap_date = pd.Timestamp(snap_date)
            if pd.isna(snap_date) or snap_date > censor_limit:
                continue
                
            future_orders = group[(group['ordered_at'] > snap_date) & 
                                  (group['ordered_at'] <= snap_date + pd.Timedelta(days=horizon_days))]
            target = 1 if len(future_orders) > 0 else 0
            
            past_orders = group[group['ordered_at'] <= snap_date]
            past_li = cust_li[cust_li['ordered_at'] <= snap_date]
            past_ints = cust_ints[cust_ints['date'] <= snap_date.tz_localize(None) if snap_date.tz else snap_date] if not cust_ints.empty else pd.DataFrame()
            
            if len(past_orders) == 0: continue
            
            last_order = past_orders['ordered_at'].max()
            recency_days = (snap_date - last_order).total_seconds() / 86400.0
            
            frequency = past_orders['order_id'].nunique()
            monetary = past_orders['order_total'].sum()
            log_monetary = np.log1p(monetary)
            
            dates = past_orders['ordered_at'].sort_values()
            avg_purchase_gap = 0.0
            if len(dates) >= 2:
                avg_purchase_gap = dates.diff().mean().total_seconds() / 86400.0
            
            client_tier = determine_client_tier(past_li['primary_category'])
            
            cat_totals = past_li.groupby('primary_category')['line_total'].sum()
            total_spend = cat_totals.sum()
            cat_shares = (cat_totals / total_spend).to_dict() if total_spend > 0 else {}
            
            if not past_ints.empty:
                last_contact_date = past_ints['date'].max()
                if last_contact_date.tzinfo is None and snap_date.tzinfo is not None:
                    last_contact_date = last_contact_date.tz_localize('UTC')
                days_since_contact = (snap_date - last_contact_date).total_seconds() / 86400.0
            else:
                days_since_contact = 9999.0
            
            snapshot_record = {
                'customer_key': cust,
                'snapshot_date': snap_date,
                'target': target,
                'recency_days': recency_days,
                'frequency': frequency,
                'monetary': monetary,
                'log_monetary': log_monetary,
                'avg_purchase_gap': avg_purchase_gap,
                'tier_Bespoke': 1 if client_tier == 'Bespoke' else 0,
                'tier_MTM': 1 if client_tier == 'MTM' else 0,
                'tier_Accessory': 1 if client_tier == 'Accessory/Standard' else 0,
                'days_since_contact': days_since_contact,
                'interaction_count': len(past_ints)
            }
            for cat, share in cat_shares.items():
                if cat: snapshot_record[f'cat_share_{cat}'] = share
                
            snapshots.append(snapshot_record)

    if not snapshots:
        return pd.DataFrame(), [], {"error": "No valid snapshots"}

    df_snapshots = pd.DataFrame(snapshots)
    df_snapshots.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_snapshots.fillna(0, inplace=True)
    
    feature_cols = [c for c in df_snapshots.columns if c not in ['customer_key', 'snapshot_date', 'target']]
    feature_cols = sorted(feature_cols)
    
    meta = {
        'row_count': len(df_snapshots),
        'positive_count': int(df_snapshots['target'].sum()),
        'date_min': df_snapshots['snapshot_date'].min().strftime('%Y-%m-%d') if not df_snapshots.empty else "",
        'date_max': df_snapshots['snapshot_date'].max().strftime('%Y-%m-%d') if not df_snapshots.empty else "",
        'num_customers': df_snapshots['customer_key'].nunique()
    }
    
    return df_snapshots, feature_cols, meta

@st.cache_resource(show_spinner=False)
def train_purchase_propensity_model(training_df: pd.DataFrame, feature_cols: List[str]) -> Tuple[Optional[Any], dict]:
    if training_df.empty or len(training_df) < MIN_PROPENSITY_TRAINING_ROWS:
        return None, {"error": "Insufficient training rows"}
    if training_df['target'].sum() < MIN_PROPENSITY_POSITIVES:
        return None, {"error": "Insufficient positive labels"}
        
    training_df = training_df.sort_values('snapshot_date')
    split_idx = int(len(training_df) * 0.8)
    train_set = training_df.iloc[:split_idx]
    val_set = training_df.iloc[split_idx:]
    
    if len(train_set['target'].unique()) < 2 or len(val_set['target'].unique()) < 2:
        return None, {"error": "Missing classes in train/val splits"}
        
    pos_count = train_set['target'].sum()
    neg_count = len(train_set) - pos_count
    scale_pos_weight = float(neg_count / pos_count) if pos_count > 0 else 1.0
    
    if not XGBOOST_AVAILABLE:
        return None, {"error": "XGBoost not installed"}
        
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=200,
        max_depth=2,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=42,
        scale_pos_weight=scale_pos_weight,
        n_jobs=1
    )
    
    X_train = train_set[feature_cols]
    y_train = train_set['target']
    X_val = val_set[feature_cols]
    y_val = val_set['target']
    
    model.fit(X_train, y_train)
    preds_prob = model.predict_proba(X_val)[:, 1]
    
    metrics = {}
    try:
        metrics['roc_auc'] = float(roc_auc_score(y_val, preds_prob))
        metrics['pr_auc'] = float(average_precision_score(y_val, preds_prob))
        metrics['brier'] = float(brier_score_loss(y_val, preds_prob))
        
        val_res = pd.DataFrame({'y': y_val, 'p': preds_prob}).sort_values('p', ascending=False)
        top_10_count = max(1, int(len(val_res) * 0.1))
        metrics['precision_top10'] = float(val_res.head(top_10_count)['y'].mean())
    except Exception as e:
        metrics['eval_error'] = str(e)
        
    if hasattr(model, 'feature_importances_'):
        fi = pd.DataFrame({
            'Feature': feature_cols,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)
        metrics['feature_importances'] = fi
        
    return model, metrics

def build_current_propensity_features(dfli: pd.DataFrame, feature_cols: List[str], now: pd.Timestamp) -> pd.DataFrame:
    snapshots = []
    orders_df = dfli.groupby(['customer_key', 'order_id', 'ordered_at']).agg(
        order_total=('line_total', 'sum')
    ).reset_index()
    
    interactions = load_interactions()
    dfli_grouped = dict(tuple(dfli.groupby('customer_key')))
    interactions_grouped = dict(tuple(interactions.groupby('customer_key'))) if not interactions.empty else {}
    
    for cust, group in orders_df.groupby('customer_key'):
        cust_li = dfli_grouped.get(cust, pd.DataFrame())
        cust_ints = interactions_grouped.get(cust, pd.DataFrame())
        
        past_orders = group[group['ordered_at'] <= now]
        past_li = cust_li[cust_li['ordered_at'] <= now]
        past_ints = cust_ints[cust_ints['date'] <= now.tz_localize(None) if now.tz else now] if not cust_ints.empty else pd.DataFrame()
        
        if len(past_orders) == 0: continue
        
        last_order = past_orders['ordered_at'].max()
        recency_days = (now - last_order).total_seconds() / 86400.0
        
        frequency = past_orders['order_id'].nunique()
        monetary = past_orders['order_total'].sum()
        log_monetary = np.log1p(monetary)
        
        dates = past_orders['ordered_at'].sort_values()
        avg_purchase_gap = 0.0
        if len(dates) >= 2:
            avg_purchase_gap = dates.diff().mean().total_seconds() / 86400.0
            
        client_tier = determine_client_tier(past_li['primary_category'])
        cat_totals = past_li.groupby('primary_category')['line_total'].sum()
        total_spend = cat_totals.sum()
        cat_shares = (cat_totals / total_spend).to_dict() if total_spend > 0 else {}
        
        if not past_ints.empty:
            last_contact_date = past_ints['date'].max()
            if last_contact_date.tzinfo is None and now.tzinfo is not None:
                last_contact_date = last_contact_date.tz_localize('UTC')
            days_since_contact = (now - last_contact_date).total_seconds() / 86400.0
        else:
            days_since_contact = 9999.0
            
        snapshot_record = {
            'customer_key': cust,
            'recency_days': recency_days,
            'frequency': frequency,
            'monetary': monetary,
            'log_monetary': log_monetary,
            'avg_purchase_gap': avg_purchase_gap,
            'tier_Bespoke': 1 if client_tier == 'Bespoke' else 0,
            'tier_MTM': 1 if client_tier == 'MTM' else 0,
            'tier_Accessory': 1 if client_tier == 'Accessory/Standard' else 0,
            'days_since_contact': days_since_contact,
            'interaction_count': len(past_ints)
        }
        for cat, share in cat_shares.items():
            if cat: snapshot_record[f'cat_share_{cat}'] = share
            
        snapshots.append(snapshot_record)
        
    df_curr = pd.DataFrame(snapshots)
    if df_curr.empty:
        df_empty = pd.DataFrame(columns=['customer_key'] + feature_cols)
        df_empty.set_index('customer_key', inplace=True)
        return df_empty
        
    df_curr.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_curr.fillna(0, inplace=True)
    
    for col in feature_cols:
        if col not in df_curr.columns:
            df_curr[col] = 0.0
            
    df_curr.set_index('customer_key', inplace=True)
    return df_curr[feature_cols]

# -----------------------------
# Main App
# -----------------------------
def main():
    st.set_page_config(page_title=APP_TITLE, page_icon=str(FAVICON), layout="wide")
    favicon_b64 = get_base64_image(FAVICON)

    if "log_type" not in st.session_state: st.session_state.log_type = "Call"
    if "log_note" not in st.session_state: st.session_state.log_note = ""

    st.markdown(f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Lato:wght@400;700&display=swap');
        
        html, body, [class*="css"]  {{ font-family: 'Lato', sans-serif; color: {COLOR_TEXT}; }}
        h1, h2, h3 {{ font-family: 'Amiri', serif; color: {COLOR_TEXT} !important; font-weight: 700; }}
        .stButton > button {{ border-radius: 8px; font-weight: 700; background-color: {COLOR_BUTTON} !important; color: {COLOR_TEXT} !important; border: 1px solid {COLOR_BUTTON}; }}
        [data-testid="stSidebar"] {{ background-color: {COLOR_CREAM}; }}
        [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] label {{ color: {COLOR_TEXT} !important; }}
        .stTextInput input, .stTextArea textarea {{ background-color: #FFFFFF !important; border: 1px solid {COLOR_SECONDARY} !important; color: {COLOR_TEXT} !important; }}
        [data-testid="stSidebar"] .stTextInput input, [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] {{ background-color: #FFFFFF !important; border: 1px solid {COLOR_TEXT} !important; color: {COLOR_TEXT} !important; }}
        [data-testid="stFileUploader"] svg {{ fill: {COLOR_SECONDARY} !important; }}
        [data-testid="stFileUploaderDropzone"] svg {{ display: none !important; }}
        [data-testid="stFileUploaderDropzone"] > div:first-child {{ background-image: url('data:image/jpeg;base64,{favicon_b64}'); background-repeat: no-repeat; background-position: center top 20px; background-size: 60px; padding-top: 90px; }}
        [data-testid="stFileUploaderDropzone"] small {{ color: {COLOR_TEXT} !important; }}
        div[data-testid="metric-container"] {{ background-color: #FFFFFF; padding: 15px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); border: 1px solid #E0E0E0; }}
        </style>
    """, unsafe_allow_html=True)
    
    with st.sidebar:
        if LOGO_PATH.exists(): st.image(str(LOGO_PATH), use_container_width=True)
        st.header("1. Data & Config")
        
        fabrics_df, f_msg = load_fabrics_df()
        
        if not fabrics_df.empty:
            st.markdown(f"""<div style="background-color: {COLOR_BUTTON}; color: {COLOR_TEXT}; padding: 10px; border-radius: 8px; font-weight: 700; text-align: center; margin-bottom: 10px;">Fabrics: {len(fabrics_df)}</div>""", unsafe_allow_html=True)
        else:
            st.warning(f_msg)
            
        uploaded = st.file_uploader("Orders JSON", type=["json"])
        st.divider()
        st.header("2. Search Profile")
        profile_container = st.container()

    if not uploaded:
        st.info("👋 Welcome to AskOkey CRM. Please upload the **Orders JSON** file to begin.")
        st.stop()

    raw_orders = load_orders_from_upload(uploaded)
    df_li = explode_orders_to_lineitems(raw_orders)
    df_li = enrich_with_fabrics(df_li, fabrics_df)
    
    df_li["customer_key"] = df_li["customer_email"].where(df_li["customer_email"]!="", df_li["customer_id"])
    df_li["customer_key"] = df_li["customer_key"].where(df_li["customer_key"]!="", df_li["customer_name"])
    
    if "interactions_updated" not in st.session_state: st.session_state.interactions_updated = 0
    X_numeric, meta_df = build_advanced_features(df_li, pd.Timestamp.now(tz="UTC"))
    display_map = df_li[["customer_key", "customer_name", "customer_email"]].drop_duplicates("customer_key")
    display_map["label"] = display_map["customer_name"] + " (" + display_map["customer_email"] + ")"
    valid_customers = display_map[display_map["customer_key"].isin(meta_df.index)].sort_values("label")
    basket_df = get_frequently_bought_together(_df_li=df_li, min_support=2)

    now = pd.Timestamp.now(tz="UTC")
    train_df, feature_cols, train_meta = build_propensity_training_data(df_li, PROPENSITY_HORIZON_DAYS)
    propensity_model, prop_metrics = train_purchase_propensity_model(train_df, feature_cols)
    
    if propensity_model is not None:
        curr_features = build_current_propensity_features(df_li, feature_cols, now)
        curr_features = curr_features.loc[curr_features.index.intersection(meta_df.index)]
        if not curr_features.empty:
            preds = propensity_model.predict_proba(curr_features[feature_cols])[:, 1]
            meta_df.loc[curr_features.index, 'purchase_propensity_60d'] = preds
            
            def get_band(p):
                if pd.isna(p): return "Not Available"
                if p >= 0.65: return "High"
                if p >= 0.35: return "Medium"
                return "Low"
                
            meta_df['propensity_band'] = meta_df['purchase_propensity_60d'].apply(get_band)
    else:
        meta_df['purchase_propensity_60d'] = np.nan
        meta_df['propensity_band'] = "Not Available"

    with profile_container:
        if valid_customers.empty:
            st.warning("No customers available.")
            st.stop()
        sel_label = st.selectbox("Find Client:", valid_customers["label"].unique())
        sel_key = valid_customers.loc[valid_customers["label"] == sel_label, "customer_key"].iloc[0]
        cust_data = meta_df.loc[sel_key]
        seg_label = cust_data["Segment"]
        
        st.markdown("---")
        if "Elite" in seg_label: 
            st.markdown(f'<div style="background-color:{COLOR_SUCCESS};padding:10px;border-radius:5px;color:white;text-align:center;"><b>{seg_label}</b></div>', unsafe_allow_html=True)
        elif "Off Rhythm" in seg_label or "Nurturing" in seg_label: 
            st.markdown(f'<div style="background-color:{COLOR_WARNING};padding:10px;border-radius:5px;color:black;text-align:center;"><b>{seg_label}</b></div>', unsafe_allow_html=True)
        else: 
            st.markdown(f'<div style="background-color:{COLOR_INFO};padding:10px;border-radius:5px;color:white;text-align:center;"><b>{seg_label}</b></div>', unsafe_allow_html=True)
        
        col_s1, col_s2 = st.columns(2)
        col_s1.metric("Spend", f"${cust_data['monetary']:,.0f}")
        col_s2.metric("Orders", int(cust_data['frequency']))
        st.metric("Last Seen", f"{int(cust_data['recency_days'])} days ago")
        
        prop_score = cust_data.get('purchase_propensity_60d', np.nan)
        prop_band = cust_data.get('propensity_band', 'Not Available')
        
        if pd.notna(prop_score):
            st.metric("60-Day Purchase Propensity", f"{prop_score * 100:.1f}%")
            if prop_band == 'High':
                st.markdown(f'<div style="color:{COLOR_SUCCESS}; font-weight:bold;">Band: {prop_band}</div>', unsafe_allow_html=True)
            elif prop_band == 'Medium':
                st.markdown(f'<div style="color:{COLOR_WARNING}; font-weight:bold;">Band: {prop_band}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div style="color:{COLOR_ERROR}; font-weight:bold;">Band: {prop_band}</div>', unsafe_allow_html=True)
        else:
            st.metric("60-Day Purchase Propensity", "Not Available")
            st.caption(f"Model unavailable: {prop_metrics.get('error', 'Insufficient data')} ")
        
        if pd.notnull(cust_data["first_order_date"]):
            if cust_data["first_order_date"].month == datetime.now().month:
                st.markdown(f"""<div style="border: 1px solid {COLOR_BUTTON}; background-color: {COLOR_CREAM}; color: {COLOR_TEXT}; padding: 8px; border-radius: 5px; text-align: center; margin-top: 10px; font-weight: bold;">👔 Anniversary Month</div>""", unsafe_allow_html=True)
        
        # REORDER WINDOW
        st.markdown("### ⏱️ Reorder Timing")
        r_status, r_color = calc_reorder_timing(cust_data['recency_days'], cust_data['avg_gap'], cust_data['frequency'])
        st.markdown(f"<div style='color:{r_color}; font-weight:bold;'>{r_status}</div>", unsafe_allow_html=True)
        if cust_data['frequency'] >= 2 and cust_data['avg_gap'] > 0:
            st.caption(f"Last purchase: {int(cust_data['recency_days'])} days ago | Typical interval: {int(cust_data['avg_gap'])} days")
            if r_status != "Within usual purchase rhythm":
                st.caption("Action: Client may be due for a wardrobe check-in.")
        
        # FABRIC PREFERENCES
        st.markdown("### 🧵 Fabric Preferences")
        hist = df_li[df_li["customer_key"] == sel_key].copy()
        if not hist.empty:
            f_brands = hist[hist["fabric_brand"] != ""]["fabric_brand"]
            if not f_brands.empty:
                top_brands = f_brands.value_counts().head(3).index.tolist()
                last_brand = hist.sort_values("ordered_at", ascending=False)["fabric_brand"].replace("", pd.NA).dropna()
                last_brand = last_brand.iloc[0] if not last_brand.empty else "None"
                st.markdown(f"**Top Brands:** {', '.join(top_brands)}")
                st.markdown(f"**Last Purchased:** {last_brand}")
            else:
                st.caption("No fabric brand data available.")
        else:
            st.caption("No purchase history.")

        # --- NEW LOCATION & PHONE DISPLAY ---
        loc_str = f"{cust_data.get('city', '')}, {cust_data.get('country', '')}".strip(', ')
        phone_str = cust_data.get('phone', '')
        
        if loc_str:
            st.markdown(f"**📍 Location:** {loc_str}")
        if phone_str:
            st.markdown(f"**📞 Mobile:** {phone_str}")
        # ------------------------------------

        st.markdown("### 📒 Client Dossier")
        
        occ_val = get_client_data(sel_key, "occupation")
        new_occ = st.text_input("💼 Occupation", value=occ_val, key=f"occ_{sel_key}")
        if new_occ != occ_val: save_client_data(sel_key, "occupation", new_occ)

        part_val = get_client_data(sel_key, "partner")
        new_part = st.text_input("❤️ Partner/Spouse", value=part_val, key=f"part_{sel_key}")
        if new_part != part_val: save_client_data(sel_key, "partner", new_part)

        style_val = get_client_data(sel_key, "style")
        new_style = st.text_input("🎗️ Style Persona", value=style_val, key=f"style_{sel_key}")
        if new_style != style_val: save_client_data(sel_key, "style", new_style)

        st.markdown("#### 🚀 Next Action")
        follow_val_str = get_client_data(sel_key, "follow_up_date")
        
        default_date = None
        if follow_val_str:
            try: default_date = datetime.strptime(follow_val_str, "%Y-%m-%d").date()
            except: pass
            
        new_follow = st.date_input("📅 Next Follow-up", value=default_date, key=f"date_{sel_key}")
        
        if new_follow:
            save_client_data(sel_key, "follow_up_date", new_follow)
            if new_follow <= date.today():
                 st.markdown(f'<div style="background-color:{COLOR_ERROR};color:white;padding:5px;border-radius:5px;text-align:center;">⚠️ Follow-up Due!</div>', unsafe_allow_html=True)

        with st.expander("📝 Log Interaction", expanded=False):
            c1, c2, c3 = st.columns(3)
            if c1.button("📞 Call"):
                st.session_state.log_type = "Call"
                st.session_state.log_note = "Called client to check in on latest commission."
            if c2.button("💬 WhatsApp"):
                st.session_state.log_type = "WhatsApp"
                st.session_state.log_note = "Sent WhatsApp regarding fabric ideas."
            if c3.button("📧 Email"):
                st.session_state.log_type = "Email"
                st.session_state.log_note = "Sent email with seasonal suggestions."

            with st.form("log_form", clear_on_submit=True):
                i_date = st.date_input("Date", value=datetime.now())
                i_type = st.selectbox("Type", ["Call", "Email", "WhatsApp", "Meeting"], index=["Call", "Email", "WhatsApp", "Meeting"].index(st.session_state.log_type) if st.session_state.log_type in ["Call", "Email", "WhatsApp", "Meeting"] else 0)
                i_note = st.text_area("Note", value=st.session_state.log_note)
                
                if st.form_submit_button("Save Log"):
                    log_interaction(sel_key, i_type, i_note, i_date)
                    st.success("Saved!")
                    st.session_state.interactions_updated += 1 
                    st.session_state.log_type = "Call"
                    st.session_state.log_note = ""
                    st.rerun()

    st.title(APP_TITLE)
    tab1, tab2, tab3 = st.tabs(["👤 Client Profile", "🧠 Strategy & Health", "📋 Opportunities & Lists"])

    with tab1:
        st.subheader("Customer Journey Map")
        hist = df_li[df_li["customer_key"] == sel_key].copy()
        if not hist.empty:
            orders_plot = hist.groupby(["ordered_at", "order_number"]).agg(Total=('line_total', 'sum'), Items=('quantity', 'sum')).reset_index()
            chart = alt.Chart(orders_plot).mark_circle().encode(
                x=alt.X('ordered_at:T', title='Date', axis=alt.Axis(format='%Y-%m-%d')),
                y=alt.Y('Total', title='Order Value ($)'),
                size=alt.Size('Total', legend=None),
                color=alt.value(COLOR_GREY_DARK),
                tooltip=[alt.Tooltip('ordered_at:T', title='Date', format='%Y-%m-%d'), 'order_number', 'Total', 'Items']
            ).properties(height=200).interactive()
            
            st.altair_chart(chart, use_container_width=True)
            with st.expander("View Purchase Details", expanded=False):
                cols = ["swatch_img", "ordered_at", "primary_category", "product_name", "fabric_name", "fabric_brand", "quantity", "price", "line_total"]
                
                st.dataframe(
                    hist.sort_values("ordered_at", ascending=False)[cols].style.format({
                        "ordered_at": lambda t: t.strftime("%d %B, %Y") if pd.notnull(t) else "",
                        "price": "${:,.2f}", 
                        "line_total": "${:,.2f}"
                    }), 
                    column_config={
                        "swatch_img": st.column_config.ImageColumn("Visual", help="Fabric/Product Image")
                    },
                    use_container_width=True
                )
            
            with st.expander("Wardrobe Coverage & Next Best Product", expanded=False):
                cov_df = build_wardrobe_coverage(hist)
                st.dataframe(cov_df, hide_index=True, use_container_width=True)
                next_cat, next_reason = get_next_best_product(cov_df, basket_df, cust_data["Client_Tier"])
                st.markdown("#### ✨ Recommended next commission")
                st.markdown(f"**{next_cat}**")
                st.caption(next_reason)
                if next_cat:
                    cat_items = df_li[df_li["primary_category"].apply(map_display_category) == next_cat]
                    if not cat_items.empty:
                        avg_p = cat_items["price"].mean()
                        top_b = cat_items[cat_items["fabric_brand"] != ""]["fabric_brand"].mode()
                        top_b_str = top_b.iloc[0] if not top_b.empty else "N/A"
                        st.caption(f"Avg category price: ${avg_p:,.2f} | Most popular brand: {top_b_str}")

        st.divider()
        st.subheader("📜 Interaction History")
        all_logs = load_interactions()
        my_logs = all_logs[all_logs["customer_key"] == sel_key].sort_values("date", ascending=False)
        if not my_logs.empty:
            for _, row in my_logs.iterrows():
                st.caption(f"📅 **{str(row['date'])[:10]}** | {row['type']}: {row['note']}")
        else:
            st.caption("No interactions logged yet.")

        st.divider()
        ac1, ac2 = st.columns([1.5, 1])
        ai_recommendations = []
        ai_brands = []
        
        with ac1:
            st.subheader("🤖 AI Suggestions")
            if sel_key in X_numeric.index:
                vec = X_numeric.loc[sel_key].values.reshape(1, -1)
                sims = cosine_similarity(X_numeric, vec).flatten()
                sim_idxs = np.argsort(-sims)[1:15]
                neighbor_keys = X_numeric.index[sim_idxs]
                n_tx = df_li[df_li["customer_key"].isin(neighbor_keys)]
                user_items = set(hist["product_name"].unique())
                recs = n_tx[~n_tx["product_name"].isin(user_items)]
                if not recs.empty:
                    agg = recs.groupby(["product_name", "fabric_brand"]).agg(freq=("order_id", "nunique"), avg_price=("price", "mean")).reset_index().sort_values("freq", ascending=False).head(5)
                    st.dataframe(agg.style.format({"avg_price": "${:,.2f}"}), hide_index=True, use_container_width=True)
                    ai_recommendations = agg["product_name"].tolist()
                    ai_brands = [b for b in agg["fabric_brand"].tolist() if b]
                else:
                    st.info("No unique items found from similar clients.")
        
        with ac2:
            st.subheader("✉️ Action")
            st.markdown("Generate a tailored, sartorial message.")
            if st.button("Generate Email Draft"):
                subj, body = generate_sartorial_email(sel_label.split(" (")[0], cust_data['Client_Tier'], seg_label, ai_recommendations, ai_brands)
                st.text_input("Subject", value=subj)
                st.text_area("Body", value=body, height=300)
                encoded_body = urllib.parse.quote(body)
                st.markdown(f"""<a href="https://wa.me/?text={encoded_body}" target="_blank"><button style="background-color:#25D366; color:white; border:none; padding:10px 20px; border-radius:5px; font-weight:bold; cursor:pointer;">📲 Open in WhatsApp</button></a>""", unsafe_allow_html=True)

    with tab2:
        st.header("Follow-Up Compliance")
        all_notes = load_notes()
        today = date.today()
        
        due_today, overdue, upcoming, unscheduled = [], [], [], 0
        
        for k in meta_df.index:
            f_str = all_notes.get(k, {}).get("follow_up_date")
            f_date = safe_parse_date(f_str)
            if not f_date:
                unscheduled += 1
                continue
            delta = (f_date - today).days
            client_lbl = valid_customers.loc[valid_customers["customer_key"]==k, "label"].iloc[0] if not valid_customers[valid_customers["customer_key"]==k].empty else k
            seg = meta_df.loc[k, "Segment"]
            last_c = meta_df.loc[k, "days_since_contact"]
            rec = {"Client": client_lbl, "Segment": seg, "Next follow-up": f_date, "Days overdue": max(0, -delta), "Last contact (Days)": int(last_c) if last_c < 9999 else "None", "Suggested action": "Check-in"}
            
            if delta < 0: overdue.append(rec)
            elif delta == 0: due_today.append(rec)
            elif 0 < delta <= 7: upcoming.append(rec)
            
        fc1, fc2, fc3, fc4 = st.columns(4)
        fc1.metric("Overdue", len(overdue))
        fc2.metric("Due Today", len(due_today))
        fc3.metric("Upcoming (7d)", len(upcoming))
        fc4.metric("Unscheduled", unscheduled)
        
        ov_df = pd.DataFrame(overdue + due_today)
        if not ov_df.empty:
            ov_df = ov_df.sort_values(["Days overdue"], ascending=False)
            st.markdown("**Overdue and Due Today**")
            st.dataframe(ov_df, hide_index=True, use_container_width=True)
        else:
            st.info("No follow-ups overdue or due today.")
            
        with st.expander("Upcoming next 7 days", expanded=False):
            up_df = pd.DataFrame(upcoming)
            if not up_df.empty:
                up_df = up_df.sort_values("Next follow-up")
                st.dataframe(up_df, hide_index=True, use_container_width=True)
            else:
                st.info("No follow-ups upcoming in the next 7 days.")
                
        st.divider()
        st.header("Strategic Overview")
        avg_order_val = meta_df["monetary"].sum() / meta_df["frequency"].sum()
        avg_recency = meta_df["recency_days"].mean()
        k1, k2, k3 = st.columns(3)
        k1.metric("Global AOV", f"${avg_order_val:,.2f}")
        k2.metric("Global Pulse", f"{int(avg_recency)} days")
        k3.metric("Total Clients", len(meta_df))
        st.divider()
        seg_stats = meta_df.groupby("Segment").agg(
            Count=("monetary", "count"),
            Avg_AOV=("monetary", lambda x: x.sum() / len(x)), 
            Avg_Recency=("recency_days", "mean")
        ).reset_index()
        c1, c2 = st.columns(2)
        with c1: 
            chart_aov = alt.Chart(seg_stats).mark_bar(color=COLOR_GREY_DARK).encode(x=alt.X('Segment', sort='-y'), y='Avg_AOV', tooltip=['Segment', 'Avg_AOV'])
            st.altair_chart(chart_aov, use_container_width=True)
        with c2: 
            chart_rec = alt.Chart(seg_stats).mark_bar(color=COLOR_GREY_DARK).encode(x=alt.X('Segment', sort='-y'), y='Avg_Recency', tooltip=['Segment', 'Avg_Recency'])
            st.altair_chart(chart_rec, use_container_width=True)
        st.dataframe(
            seg_stats[["Segment", "Count", "Avg_AOV", "Avg_Recency"]]
            .style.format({"Avg_AOV": "${:,.0f}", "Avg_Recency": "{:.0f} days"})
            .background_gradient(subset=["Avg_AOV"], cmap="Greens")
            .background_gradient(subset=["Avg_Recency"], cmap="Reds"),
            use_container_width=True
        )

        st.divider()
        with st.expander("Propensity Model Health", expanded=False):
            if not XGBOOST_AVAILABLE:
                st.warning("⚠️ XGBoost is not installed. Add `xgboost` to your requirements to enable propensity modeling.")
            elif propensity_model is None:
                st.info(f"Model not trained. Reason: {prop_metrics.get('error', 'Unknown')}")
            else:
                st.markdown("**Training Data Statistics**")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Training Snapshots", train_meta.get('row_count', 0))
                c2.metric("Positive Examples", train_meta.get('positive_count', 0))
                c3.metric("Date Range Start", train_meta.get('date_min', ''))
                c4.metric("Date Range End", train_meta.get('date_max', ''))
                
                st.markdown("**Validation Metrics**")
                v1, v2, v3, v4 = st.columns(4)
                v1.metric("ROC-AUC", f"{prop_metrics.get('roc_auc', 0):.3f}")
                v2.metric("PR-AUC", f"{prop_metrics.get('pr_auc', 0):.3f}")
                v3.metric("Brier Score", f"{prop_metrics.get('brier', 0):.3f}")
                v4.metric("Precision @ Top 10%", f"{prop_metrics.get('precision_top10', 0):.3f}")
                
                st.caption("Scores are predictions based on historical purchase patterns and may be unreliable with limited data. The score is an estimated 60-day purchase probability, not a guarantee.")
                
                if 'feature_importances' in prop_metrics:
                    st.markdown("**Top 10 Predictive Features**")
                    fi_df = prop_metrics['feature_importances'].head(10).copy()
                    
                    readable_names = {
                        'recency_days': 'Days since last order',
                        'frequency': 'Number of previous orders',
                        'monetary': 'Total amount spent',
                        'log_monetary': 'Log of amount spent',
                        'avg_purchase_gap': 'Average days between orders',
                        'days_since_contact': 'Days since last contact',
                        'interaction_count': 'Total interactions',
                        'tier_Bespoke': 'Is Bespoke Client',
                        'tier_MTM': 'Is MTM Client',
                        'tier_Accessory': 'Is Accessory Client'
                    }
                    fi_df['Feature'] = fi_df['Feature'].apply(lambda x: readable_names.get(x, x.replace('cat_share_', 'Category Share: ')))
                    
                    chart = alt.Chart(fi_df).mark_bar(color=COLOR_BUTTON).encode(
                        x=alt.X('Importance', title='Importance'),
                        y=alt.Y('Feature', sort='-x', title='')
                    ).properties(height=300)
                    st.altair_chart(chart, use_container_width=True)

    with tab3:
        st.header("Opportunities & Lists")
        
        # DAILY CONCIERGE QUEUE
        st.subheader("Daily Concierge Queue")
        all_notes_list = load_notes()
        concierge_df = build_daily_concierge_queue(meta_df, date.today(), all_notes_list)
        if not concierge_df.empty:
            c_col1, c_col2 = st.columns(2)
            min_prio = c_col1.slider("Minimum Priority Score", 0, 100, 30)
            only_overdue = c_col2.checkbox("Show only overdue follow-ups")
            
            cq = concierge_df[concierge_df["Priority"] >= min_prio]
            if only_overdue: cq = cq[cq["is_overdue"]]
            
            if not cq.empty:
                cq = cq.join(meta_df[["Segment", "monetary", "recency_days", "days_since_contact"]], on="customer_key")
                cq = cq.join(display_map.set_index("customer_key")[["label"]], on="customer_key")
                cq = cq.sort_values(["Priority", "days_since_contact", "monetary"], ascending=[False, False, False])
                
                disp_cq = cq[["Priority", "label", "Segment", "recency_days", "days_since_contact", "Next follow-up", "Why now", "Suggested action"]].rename(columns={
                    "label": "Client", "recency_days": "Last order (Days)", "days_since_contact": "Last contact (Days)"
                })
                disp_cq["Last order (Days)"] = disp_cq["Last order (Days)"].apply(lambda x: int(x) if pd.notnull(x) else "")
                disp_cq["Last contact (Days)"] = disp_cq["Last contact (Days)"].apply(lambda x: int(x) if pd.notnull(x) and x < 9999 else "None")
                
                st.dataframe(disp_cq, hide_index=True, use_container_width=True)
                st.download_button("Download CSV", disp_cq.to_csv(index=False).encode("utf-8"), "daily_concierge_queue.csv", "text/csv", key="dl_cq")
            else:
                st.info("No clients meet the current concierge criteria.")
        else:
            st.info("Concierge queue is empty.")
            
        st.divider()
        
        # WIN-BACK
        st.subheader("Win-Back Opportunities")
        winback_df = build_winback_list(meta_df)
        if not winback_df.empty:
            include_recent = st.checkbox("Include clients contacted in the last 30 days")
            wb = winback_df.copy()
            if not include_recent:
                wb = wb[wb.index.map(lambda k: meta_df.loc[k, "days_since_contact"] if k in meta_df.index else 9999) > 30]
            
            if not wb.empty:
                wb = wb.join(display_map.set_index("customer_key")[["label"]], how="inner")
                wb = wb.sort_values(["monetary", "recency_days"], ascending=[False, False])
                disp_wb = wb[["label", "Segment", "monetary", "frequency", "recency_days", "days_since_contact", "avg_gap", "Suggested message angle"]].rename(columns={
                    "label": "Client", "monetary": "Lifetime spend", "frequency": "Orders", 
                    "recency_days": "Last order (Days)", "days_since_contact": "Last contact (Days)", "avg_gap": "Typical order gap (Days)"
                })
                disp_wb["Last order (Days)"] = disp_wb["Last order (Days)"].apply(lambda x: int(x) if pd.notnull(x) else "")
                disp_wb["Last contact (Days)"] = disp_wb["Last contact (Days)"].apply(lambda x: int(x) if pd.notnull(x) and x < 9999 else "None")
                disp_wb["Typical order gap (Days)"] = disp_wb["Typical order gap (Days)"].apply(lambda x: int(x) if pd.notnull(x) and x > 0 else "Unknown")
                
                st.dataframe(disp_wb.style.format({"Lifetime spend": "${:,.0f}"}), hide_index=True, use_container_width=True)
                st.download_button("Download CSV", disp_wb.to_csv(index=False).encode("utf-8"), "win_back_opportunities.csv", "text/csv", key="dl_wb")
            else:
                st.info("No win-back opportunities found with current filters.")
        else:
            st.info("No win-back opportunities currently.")
            
        st.divider()

        search_mode = st.radio("Mode", ["👥 Find Clients (Standard)", "🧶 The Curator (Match Fabric to Client)"], horizontal=True)
        res_keys = []
        
        if "Standard" in search_mode:
            f1, f2, f3, f4 = st.columns(4)
            with f1: 
                all_tiers = sorted(meta_df["Client_Tier"].unique())
                ft_tier = st.multiselect("Filter Tier", all_tiers)
            with f2: 
                if ft_tier:
                    available_segments = sorted(meta_df[meta_df["Client_Tier"].isin(ft_tier)]["Segment"].unique())
                else:
                    available_segments = sorted(meta_df["Segment"].unique())
                ft_seg = st.multiselect("Filter Segment", available_segments)
            with f3: hide_recent = st.checkbox("Hide contacted (<30 days)", value=True)
            with f4: show_anniv = st.checkbox("🎂 Show Anniversaries (This Month)")
            
            p_filter = st.selectbox("Minimum Purchase Propensity", ["Any", "High (>=65%)", "Medium+ (>=35%)"])
            
            mask = pd.Series(True, index=meta_df.index)
            if ft_tier: mask &= meta_df["Client_Tier"].isin(ft_tier)
            if ft_seg: mask &= meta_df["Segment"].isin(ft_seg)
            if hide_recent: mask &= (meta_df["days_since_contact"] > 30)
            if show_anniv: mask &= (meta_df["first_order_date"].dt.month == datetime.now().month)
            
            if "purchase_propensity_60d" in meta_df.columns:
                if p_filter == "High (>=65%)":
                    mask &= (meta_df["purchase_propensity_60d"] >= 0.65)
                elif p_filter == "Medium+ (>=35%)":
                    mask &= (meta_df["purchase_propensity_60d"] >= 0.35)
                    
            res_keys = meta_df[mask].index
            
        else: # CURATOR MODE
            st.info("Find the perfect buyer for a specific fabric.")
            c1, c2 = st.columns(2)
            with c1:
                brands = sorted(fabrics_df["brand"].unique().tolist()) if not fabrics_df.empty else []
                sel_brand = st.selectbox("Fabric Brand Preference", ["Any"] + brands)
            with c2:
                sel_price = st.selectbox("Fabric Value Tier", ["Any", "Premium (>$150)", "Standard (<$150)"])
                
            # BRAND AFFINITY SUMMARY
            if sel_brand != "Any":
                brand_orders = df_li[df_li["fabric_brand"] == sel_brand]
                st.markdown(f"**{sel_brand} Insights**")
                if not brand_orders.empty:
                    bc1, bc2, bc3, bc4 = st.columns(4)
                    bc1.metric("Customers", brand_orders["customer_key"].nunique())
                    bc2.metric("Revenue", f"${brand_orders['line_total'].sum():,.0f}")
                    top_cats = brand_orders["primary_category"].value_counts().head(3).index.tolist()
                    bc3.metric("Top Categories", ", ".join(top_cats) if top_cats else "None")
                    bc4.metric("Avg Line Value", f"${brand_orders['line_total'].mean():,.0f}")
                else:
                    st.caption("No historical purchase data for this brand.")
                    
            mask = pd.Series(True, index=meta_df.index)
            if "Premium" in sel_price:
                median_spend = meta_df["monetary"].median()
                mask &= (meta_df["monetary"] > median_spend)
            if sel_brand != "Any":
                brand_buyers = df_li[df_li["fabric_brand"] == sel_brand]["customer_key"].unique()
                mask &= meta_df.index.isin(brand_buyers)
            res_keys = meta_df[mask].index

        res_df = display_map[display_map["customer_key"].isin(res_keys)].copy()
        
        join_cols = ["Segment", "Client_Tier", "monetary", "recency_days", "days_since_contact"]
        has_prop = "purchase_propensity_60d" in meta_df.columns
        if has_prop:
            join_cols.extend(["purchase_propensity_60d", "propensity_band"])
            
        res_df = res_df.join(meta_df[join_cols], on="customer_key")
        
        if has_prop:
            res_df["purchase_propensity_60d"] = res_df["purchase_propensity_60d"].fillna(-1)
            res_df = res_df.sort_values(["purchase_propensity_60d", "monetary"], ascending=[False, False])
            res_df["purchase_propensity_60d"] = res_df["purchase_propensity_60d"].replace(-1, np.nan)
        else:
            res_df = res_df.sort_values("monetary", ascending=False)
        
        def color_urgency(val):
            try:
                v = float(val)
                if v > 90: return f'color: {COLOR_ERROR}; font-weight: bold;'
                if v > 60: return f'color: {COLOR_WARNING}; font-weight: bold;'
                return f'color: {COLOR_SUCCESS}'
            except: return ''

        display_cols = ["label", "Segment", "Client_Tier", "monetary", "recency_days", "days_since_contact"]
        rename_cols = {"recency_days": "Last Order (Days)", "days_since_contact": "Last Contact (Days)"}
        format_dict = {"monetary": "${:,.0f}", "Last Order (Days)": "{:.0f}", "Last Contact (Days)": "{:.0f}"}
        
        if has_prop:
            display_cols.extend(["purchase_propensity_60d", "propensity_band"])
            rename_cols["purchase_propensity_60d"] = "Purchase Propensity"
            rename_cols["propensity_band"] = "Propensity Band"
            format_dict["Purchase Propensity"] = "{:.1%}"
            
        if "Curator" in search_mode and sel_brand != "Any":
            def get_affinity(ckey):
                if df_li[(df_li["customer_key"]==ckey) & (df_li["fabric_brand"]==sel_brand)].shape[0] > 0: return "Previously purchased"
                sp = meta_df.loc[ckey, "monetary"] if ckey in meta_df.index else 0
                med = meta_df["monetary"].median()
                if sp > med: return "High-value match"
                return "Similar-client fit"
            res_df["Brand affinity"] = res_df["customer_key"].apply(get_affinity)
            display_cols.append("Brand affinity")

        st.dataframe(
            res_df[display_cols]
            .rename(columns=rename_cols)
            .style.format(format_dict)
            .map(color_urgency, subset=["Last Order (Days)", "Last Contact (Days)"]),
            use_container_width=True
        )
        csv = res_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", csv, "call_list.csv", "text/csv")

if __name__ == "__main__":
    main()
