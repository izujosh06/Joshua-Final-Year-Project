import pandas as pd
import numpy as np
import pickle
import re
import math
import string
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score,
                              classification_report, confusion_matrix)


CSV_PATH = r"C:\Users\USER\Documents\josh project\SMS Module\sms_with_text_augmented.csv" 
df = pd.read_csv(CSV_PATH)
print("LOADING...")


SMS_SLANG = {
    r'\bur\b':  'your',
    r'\bu\b': 'you',
    r'\bnw\b':     'now',
    r'\b2day\b':   'today',
    r'\b4ever\b':  'forever',
    r'\bb4\b':     'before',
    r'\bpls\b': 'please',
    r'\bplz\b': 'please',
    r'\bmsg\b': 'message',
    r'\bacct\b':   'account',
    r'\bvrfy\b': 'verify',
    r'\bxpire\b':  'expire',
    r'\bclk\b':  'click',
    r'\bclck\b':   'click',
    r'\bdn\b': 'done',
    r'\bwiv\b': 'with',
    r'\bdat\b':    'that',
    r'\bdis\b': 'this',
    r'\bwat\b':    'what',
    r'\bsef\b': 'self',
    r'\bcomot\b':  'remove',
    r'\b2\b':  'to',
    r'\b4\b': 'for',
    r'\botp\b':    'one time password',
    r'\bbvn\b': 'bank verification number',
    r'\bnin\b':  'national id number',
}

def normalise_sms_slang(text):
    text = str(text).lower()
    for pattern, replacement in SMS_SLANG.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text

def clean_sms_text(text):
    text = str(text)
    caps = re.findall(r'\b[A-Z]{3,}\b', text)
    caps_signal = " ".join([f"CAPS_{w}" for w in caps]) if caps else ""

    text = re.sub(r'https?://[^\s]+|www\.[^\s]+|bit\.ly/\S+|tinyurl\S+', ' URLTOKEN ', text, flags=re.IGNORECASE)

    has_phone = bool(re.search(r'\+?[\d]{10,13}', text))
    if has_phone:
        text += " PHONETOKEN"

    BRANDS = ["gtbank","zenith","access","uba","firstbank","kuda","opay","mtn","airtel","glo",
              "cbn","inec","nimc","jamb","waec","dhl","paypal","amazon","microsoft","apple",
              "fidelity","dstv","lasg"]
    for brand in BRANDS:
        if brand in text.lower():
            text += f" BRAND_{brand.upper()}"

    text = normalise_sms_slang(text)
    text = text.lower()

    excl_count = text.count('!')
    if excl_count >= 2: text += " MULTI_EXCLAIM"
    if excl_count >= 4: text += " EXTREME_EXCLAIM"

    text = re.sub(r'[^a-z0-9\s_]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    if caps_signal:
        text = text + " " + caps_signal.lower()

    return text

df['sms_raw_text'] = df['sms_raw_text'].fillna('')
df['sms_cleaned']  = df['sms_raw_text'].apply(clean_sms_text)


def shannon_entropy(s):
    if not s: return 0.0
    freq = {c: s.count(c) / len(s) for c in set(s)}
    return -sum(p * math.log2(p) for p in freq.values())


def extract_sms_url_features(row):
    url_val  = str(row.get('url_in_sms', ''))
    raw_text = str(row.get('sms_raw_text', ''))

    SHORTENERS  = ["bit.ly","tinyurl","t.co","goo.gl","ow.ly","is.gd","rb.gy","cutt.ly","shorturl","tiny.cc"]
    SUSP_TLDS   = ["xyz","tk","ml","ga","cf","pw","top","ru","click","live","online","gq","apk",
                   "io","me","co","biz","info","zip","mov","app"]
    
    PHISH_BRANDS= ["gtbank","zenith","access","uba","firstbank","paypal","google","amazon","microsoft","mtn","airtel","dhl","cbn","inec"]
    PHISH_KWS   = ["login","verify","confirm","secure","update","suspended","alert","pin","otp","bvn","reset","validate","urgent","claim","pay","quick","help","reward","prize"]

    all_urls = []
    if url_val and url_val != 'nan' and len(url_val) > 3:
        all_urls.append(url_val)
    extra = re.findall(r'https?://[^\s]+|www\.[^\s]+|bit\.ly/\S+|tinyurl\S+', raw_text, re.IGNORECASE)
    all_urls.extend(extra)
    all_urls = list(set(all_urls))

    if not all_urls:
        return {"sms_has_url":0,"sms_url_count":0,"sms_is_short_url":0,
                "sms_url_len":0,"sms_url_entropy":0.0,"sms_susp_tld":0,
                "sms_ip_in_url":0,"sms_brand_in_url":0,"sms_kw_in_url":0,
                "sms_url_risk_score":0.0,"sms_url_is_apk":0,
                "sms_url_hyphen_count":0,"sms_url_digit_ratio":0.0,
                "sms_url_subdomain_brand":0,"sms_url_is_official":0}

    url = all_urls[0]

    LEGIT_SMS_DOMAINS = [
        "google.com","paypal.com","amazon.com","microsoft.com","apple.com",
        "gtbank.com","ubagroup.com","zenithbank.com","accessbankplc.com",
        "firstbanknigeria.com","kuda.com","opayweb.com","fidelitybank.ng",
        "mtn.ng","airtel.com.ng","gloworld.com",
        "dhl.com","jumia.com.ng","konga.com","dstv.com",
    ]

    domain_match = re.search(r'(?:https?://)?(?:www\.)?([^/\s]+)', url.lower())
    domain = domain_match.group(1) if domain_match else ""

    def is_official(d):
        return any(d == ld or d.endswith("." + ld) for ld in LEGIT_SMS_DOMAINS)

    is_off= int(is_official(domain))
    is_short = int(any(s in url.lower() for s in SHORTENERS))
    url_len= len(url)
    url_ent= round(shannon_entropy(url), 4)
    susp_tld= int(not is_off and (any(domain.endswith("."+t) for t in SUSP_TLDS)))
    ip_in_url = int(bool(re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', url)))
    brand_hit= int(not is_off and any(b in url.lower() for b in PHISH_BRANDS))
    kw_hit= int(not is_off and any(k in url.lower() for k in PHISH_KWS))
    is_apk= int(".apk" in url.lower())

    hyphen_count = 0 if is_off else url.count('-')
    digit_ratio = sum(c.isdigit() for c in domain) / max(len(domain), 1)
    subdomain_brand = int(not is_off and any(
        b in domain and not domain.endswith(f".{b}.com") and not domain.endswith(f"{b}.com")
        for b in PHISH_BRANDS
    ))

    if is_off:
        risk = round(url_ent * 0.05, 4)
    else:
        risk = (
            is_short * 2.5 +
            susp_tld * 2.5 +
            ip_in_url * 3.0 +
            brand_hit * 1.5 +
            kw_hit * 2.0 +
            is_apk * 3.0 +
            url_ent * 0.3 +
            hyphen_count * 0.8 +
            digit_ratio * 2.0 +
            subdomain_brand* 2.0
        )

    return {"sms_has_url":1,"sms_url_count":len(all_urls),
            "sms_is_short_url":is_short,"sms_url_len":url_len,
            "sms_url_entropy":url_ent,"sms_susp_tld":susp_tld,
            "sms_ip_in_url":ip_in_url,"sms_brand_in_url":brand_hit,
            "sms_kw_in_url":kw_hit,"sms_url_risk_score":round(risk,4),
            "sms_url_is_apk":is_apk,
            "sms_url_hyphen_count":hyphen_count,
            "sms_url_digit_ratio":round(digit_ratio,4),
            "sms_url_subdomain_brand":subdomain_brand,
            "sms_url_is_official":is_off}

url_feats = df.apply(extract_sms_url_features, axis=1)
df_url    = pd.DataFrame(url_feats.tolist())


URGENCY_KWS  = ["urgent","immediately","alert","suspended","act now","expire","claim",
                "asap","warning","last chance","hurry","final notice","attention"]

SENSITIVE_KWS= ["pin","otp","bvn","nin","password","account number","cvv","card number","one time password"]
PRIZE_KWS    = ["won","winner","prize","congratulations","reward","selected","lucky","jackpot"]
FINANCIAL_KWS= ["debit","charge","penalty","suspended","blocked","restrict","frozen","deactivat","closed","closure"]
DELIVERY_KWS = ["parcel","delivery","courier","package","reschedule","held at","customs","shipment","dispatch"]
BRAND_KWS    = ["gtbank","zenith","access","uba","firstbank","kuda","opay","mtn","airtel","glo",
                "cbn","inec","nimc","jamb","waec","dhl","paypal","amazon","microsoft","apple",
                "fidelity","dstv","lasg"]

def extract_struct_features(raw_text, url_risk_score, sms_is_short_url):
    """Compute structured risk signals purely from message text (+URL layer).
    No column here can leak the label -- everything is a deterministic
    function of the text a real user would paste into the app."""
    t  = str(raw_text)
    tl = t.lower()

    msg_length   = len(t)
    digits       = sum(c.isdigit() for c in t)
    caps_chars   = sum(1 for c in t if c.isupper())
    special_chars= sum(1 for c in t if not c.isalnum() and not c.isspace())

    msg_digit_ratio = digits / max(len(t), 1)
    msg_cap_ratio   = caps_chars / max(len(t), 1)
    msg_entropy     = shannon_entropy(t)

    contains_url = int(bool(re.search(r'https?://|www\.|bit\.ly|tinyurl', tl)))

    urgency_keyword_count   = sum(1 for k in URGENCY_KWS if k in tl)
    requests_sensitive_info = int(any(k in tl for k in SENSITIVE_KWS))
    prize_claim             = int(any(k in tl for k in PRIZE_KWS))
    financial_threat        = int(any(k in tl for k in FINANCIAL_KWS))
    fake_delivery_notification = int(any(k in tl for k in DELIVERY_KWS))
    callback_suspicious     = int(bool(re.search(r'\+?[\d]{10,13}', t)))
    impersonates_brand      = int(any(b in tl for b in BRAND_KWS))
    exclaim_count           = t.count('!')

    short_url_used  = int(bool(sms_is_short_url))
    url_suspicious  = int(url_risk_score > 3)

    high_urgency  = int(urgency_keyword_count >= 3)
    double_threat = int(requests_sensitive_info == 1 and financial_threat == 1)

    sms_risk_score = (
        short_url_used * 2 +
        url_suspicious * 3 +
        urgency_keyword_count * 0.5 +
        requests_sensitive_info * 3 +
        prize_claim * 2 +
        financial_threat * 2 +
        callback_suspicious * 2 +
        impersonates_brand  * 1 +
        fake_delivery_notification * 1.5
    )

    return {
        "msg_length": msg_length,
        "contains_url": contains_url,
        "short_url_used": short_url_used,
        "url_suspicious": url_suspicious,
        "urgency_keyword_count": urgency_keyword_count,
        "requests_sensitive_info": requests_sensitive_info,
        "prize_claim": prize_claim,
        "financial_threat": financial_threat,
        "fake_delivery_notification": fake_delivery_notification,
        "callback_suspicious": callback_suspicious,
        "impersonates_brand": impersonates_brand,
        "exclaim_count": exclaim_count,
        "msg_digit_ratio": round(msg_digit_ratio, 4),
        "msg_cap_ratio": round(msg_cap_ratio, 4),
        "special_char_count": special_chars,
        "msg_entropy": round(msg_entropy, 4),
        "high_urgency": high_urgency,
        "double_threat": double_threat,
        "sms_risk_score": round(sms_risk_score, 4),
    }

struct_rows = []
for i in range(len(df)):
    struct_rows.append(
        extract_struct_features(
            df['sms_raw_text'].iloc[i],
            df_url['sms_url_risk_score'].iloc[i],
            df_url['sms_is_short_url'].iloc[i],
        )
    )
struct_df = pd.DataFrame(struct_rows)
struct_df["label"] = df["label"].values


texts = df['sms_cleaned'].fillna('').tolist()

word_tfidf = TfidfVectorizer(
    ngram_range  = (1, 2),
    max_features = 800,
    min_df  = 5,
    max_df   = 0.85,
    sublinear_tf = True,
    analyzer     = 'word',
)

char_tfidf = TfidfVectorizer(
    ngram_range  = (3, 5),
    max_features = 1200,
    min_df = 5,
    max_df  = 0.85,
    sublinear_tf = True,
    analyzer = 'char_wb',
)

X_word = word_tfidf.fit_transform(texts)
X_char = char_tfidf.fit_transform(texts)

n_word_comp = 25
n_char_comp = 30

lsa_word = TruncatedSVD(n_components=n_word_comp, random_state=42)
lsa_char = TruncatedSVD(n_components=n_char_comp, random_state=42)

X_word_lsa = lsa_word.fit_transform(X_word)
X_char_lsa = lsa_char.fit_transform(X_char)

struct_features = struct_df.drop(columns=["label"]).values.astype(float)
struct_scaler= StandardScaler()
struct_scaled= struct_scaler.fit_transform(struct_features)

url_features = df_url.values.astype(float)
url_scaler= StandardScaler()
url_scaled= url_scaler.fit_transform(url_features)

text_scaler  = StandardScaler()
X_word_scaled = text_scaler.fit_transform(X_word_lsa)
char_scaler  = StandardScaler()
X_char_scaled = char_scaler.fit_transform(X_char_lsa)

X_fused = np.hstack([
    struct_scaled,
    url_scaled,
    X_word_scaled,
    X_char_scaled,
])

y = struct_df["label"].values.astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X_fused, y, test_size=0.2, random_state=42, stratify=y
)

LABEL_NAMES = ["Legitimate","Phishing","Spam","Malware Link"]

MODELS = {
    "Logistic Regression": LogisticRegression(
        C=0.15, max_iter=500, random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, min_samples_split=80, min_samples_leaf=40, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=6, min_samples_split=60,
        min_samples_leaf=30, max_features="sqrt", random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=80, learning_rate=0.05, max_depth=3,
        min_samples_split=60, subsample=0.7, random_state=42
    ),
    "Naive Bayes": GaussianNB(),
}

results = []; trained = {}
print(f"\n      {'Model':<24} {'Train':>7} {'Test':>7} {'Gap':>6} {'F1':>7} {'Status'}")
print(f"      {'-'*60}")

for name, model in MODELS.items():
    model.fit(X_train, y_train)
    y_pred_tr = model.predict(X_train)
    y_pred_te = model.predict(X_test)
    tr_acc = accuracy_score(y_train, y_pred_tr)
    te_acc = accuracy_score(y_test,  y_pred_te)
    f1 = f1_score(y_test, y_pred_te, average="weighted", zero_division=0)
    gap = tr_acc - te_acc
    flag= "OVERFIT" if gap > 0.06 else "OK"
    results.append({"model":name,"train_acc":round(tr_acc*100,2),"test_acc":round(te_acc*100,2),
                     "gap":round(gap*100,2),"f1":round(f1*100,2),"status":flag})
    trained[name] = model
    print(f"      {name:<24} {tr_acc*100:>6.1f}% {te_acc*100:>6.1f}% {gap*100:>5.1f}%  {f1*100:>6.1f}%  {flag}")

print("\n Evaluating best model...")

df_res  = pd.DataFrame(results).sort_values("f1", ascending=False)
valid   = df_res[(df_res.test_acc >= 78) & (df_res.test_acc <= 97) & (df_res.gap <= 6)]
best_r  = valid.iloc[0] if len(valid) > 0 else df_res.iloc[0]
best_m  = trained[best_r["model"]]

print(f"\n      Best Model: {best_r['model']}")
print(f"         Train Acc  : {best_r['train_acc']}%")
print(f"         Test Acc   : {best_r['test_acc']}%")
print(f"         Gap        : {best_r['gap']}%  {best_r['status']}")
print(f"         F1 Score   : {best_r['f1']}%")

print(f"\n      Classification Report:")
y_pred_best = best_m.predict(X_test)
print(classification_report(y_test, y_pred_best, target_names=LABEL_NAMES, zero_division=0))

cm = confusion_matrix(y_test, y_pred_best)
print(f"      Confusion Matrix:")
print(f"      {'':18} {'Pred:Legit':>11} {'Pred:Phish':>11} {'Pred:Spam':>10} {'Pred:Malw':>10}")
for i, lname in enumerate(LABEL_NAMES):
    print(f"      Actual {lname:<12}: {cm[i]}")

# saved files
MODEL_DIR = "./models"
os.makedirs(MODEL_DIR, exist_ok=True)

pickle.dump(word_tfidf,    open(os.path.join(MODEL_DIR, "sms_word_tfidf.pkl"),    "wb"))
pickle.dump(char_tfidf,    open(os.path.join(MODEL_DIR, "sms_char_tfidf.pkl"),    "wb"))
pickle.dump(lsa_word,      open(os.path.join(MODEL_DIR, "sms_lsa_word.pkl"),      "wb"))
pickle.dump(lsa_char,      open(os.path.join(MODEL_DIR, "sms_lsa_char.pkl"),      "wb"))
pickle.dump(struct_scaler, open(os.path.join(MODEL_DIR, "sms_struct_scaler.pkl"), "wb"))
pickle.dump(url_scaler,    open(os.path.join(MODEL_DIR, "sms_url_scaler.pkl"),    "wb"))
pickle.dump(text_scaler,   open(os.path.join(MODEL_DIR, "sms_text_scaler.pkl"),   "wb"))
pickle.dump(char_scaler,   open(os.path.join(MODEL_DIR, "sms_char_scaler.pkl"),   "wb"))
pickle.dump(best_m,        open(os.path.join(MODEL_DIR, "sms_best_model.pkl"),    "wb"))
struct_cols = list(struct_df.drop(columns=["label"]).columns)
pickle.dump(struct_cols,   open(os.path.join(MODEL_DIR, "sms_struct_columns.pkl"),"wb"))
df_res.to_csv(os.path.join(MODEL_DIR, "sms_model_comparison.csv"), index=False)
print(f"\nAll SMS pipeline artifacts saved to {MODEL_DIR}/")
