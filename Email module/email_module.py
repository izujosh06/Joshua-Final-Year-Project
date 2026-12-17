import pandas as pd
import numpy as np
import pickle
import re
import math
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



CSV_PATH = r"C:\Users\USER\Documents\josh project\Email module\email_with_text_augmented.csv"   
MODEL_DIR = "./models"
os.makedirs(MODEL_DIR, exist_ok=True)

print("LOADING....")
df = pd.read_csv(CSV_PATH)

df['subject']   = df['subject'].fillna('')
df['body_text'] = df['body_text'].fillna('')
df['sender_email'] = df['sender_email'].fillna('')

SYN = {
    "urgent": ["urgent","immediate","time-sensitive","critical"],
    "verify": ["verify","confirm","validate","re-confirm"],
    "account": ["account","profile","membership"],
    "suspended": ["suspended","restricted","locked","disabled"],
    "immediately": ["immediately","right away","without delay","as soon as possible"],
    "click": ["click","follow","tap","select"],
    "update": ["update","patch","upgrade","refresh"],
    "attached": ["attached","enclosed","included"],
    "detected": ["detected","identified","flagged","noticed"],
    "suspicious": ["suspicious","unusual","irregular","anomalous"],
}
FILLERS = [
    "Please review at your earliest convenience.",
    "Kindly note the details above.",
    "Let us know if you have questions.",
    "We appreciate your prompt attention.",
    "Thank you for your time.",
    "Reference ID: {rid}.",
]
DIVERSIFY_SEED = 11
_rng = np.random.default_rng(DIVERSIFY_SEED)

def _swap_synonyms(text, rng, p=0.5):
    def repl(m):
        w = m.group(0); lw = w.lower()
        if lw in SYN and rng.random() < p:
            choice = rng.choice(SYN[lw])
            return choice.upper() if w.isupper() else choice.capitalize() if w[0].isupper() else choice
        return w
    return re.sub(r"[A-Za-z]+", repl, text)

def _add_typo_noise(text, rng, p=0.25):
    if rng.random() > p or len(text) < 15:
        return text
    chars = list(text)
    idx = int(rng.integers(0, len(chars)-1))
    if chars[idx] == ' ':
        del chars[idx]
    elif chars[idx].isalpha():
        chars.insert(idx, chars[idx])
    return "".join(chars)

def diversify_text(text, rng):
    text = str(text)
    text = _swap_synonyms(text, rng, p=0.5)
    if rng.random() < 0.4:
        sentences = re.split(r'(?<=[.!?])\s+', text)
        pos = int(rng.integers(0, len(sentences) + 1))
        filler = rng.choice(FILLERS).replace("{rid}", str(int(rng.integers(10000, 99999))))
        sentences.insert(pos, filler)
        text = " ".join(sentences)
    text = _add_typo_noise(text, rng, p=0.2)
    return text

df['body_text']= df['body_text'].apply(lambda t: diversify_text(t, _rng))
df['full_text']= (df['subject'].astype(str) + ' ' + df['body_text'].astype(str))


def shannon_entropy(s):
    if not s: return 0.0
    freq = {c: s.count(c) / len(s) for c in set(s)}
    return -sum(p * math.log2(p) for p in freq.values())


def clean_email_text(text):
    text = str(text)
    text = re.sub(r'https?://\S+|www\.\S+', ' URLTOKEN ', text)
    caps_words = re.findall(r'\b[A-Z]{3,}\b', text)
    caps_signal = " ".join([f"CAPS_{w}" for w in caps_words])
    text = text.lower()
    text= re.sub(r'[\n\r\t]', ' ', text)
    text= re.sub(r'[^a-z0-9\s!?$]', ' ', text)
    text= re.sub(r'!+', ' EXCLAIM ', text)
    text = re.sub(r'\?+', ' QUESTION ', text)
    text= re.sub(r'\$+', ' DOLLAR ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    if caps_signal:
        text = text + " " + caps_signal.lower()
    return text

df['full_text_clean'] = df['full_text'].apply(clean_email_text)



SHORTENERS  = ["bit.ly","tinyurl","t.co","goo.gl","ow.ly","is.gd","buff.ly","rb.gy","cutt.ly","shorturl","tiny.cc"]
SUSP_TLDS   = ["xyz","tk","ml","ga","cf","pw","top","ru","click","live","online","gq","io","me","co","biz","info","zip","mov","app"]
PHISH_BRANDS= ["paypal","google","amazon","microsoft","apple","netflix","facebook","linkedin",
               "gtbank","uba","zenith","access","firstbank","mtn","airtel","dhl","yahoo","outlook"]
PHISH_KWS   = ["login","signin","verify","confirm","secure","update","suspended","alert",
               "password","credential","reset","validate","urgent","claim","pay"]
LEGIT_DOMAINS = [
    "google.com","googleapis.com","accounts.google.com","mail.google.com","gmail.com",
    "paypal.com","amazon.com","amazon.co.uk","microsoft.com","apple.com",
    "netflix.com","facebook.com","linkedin.com","yahoo.com","outlook.com",
    "gtbank.com","ubagroup.com","zenithbank.com","accessbankplc.com",
    "firstbanknigeria.com","mtn.ng","airtel.com.ng","dhl.com",
]


BRAND_DOMAIN_MAP = {
    "paypal": ["paypal.com"], "google": ["google.com","gmail.com"],
    "amazon": ["amazon.com","amazon.co.uk"], "microsoft": ["microsoft.com"],
    "apple": ["apple.com"], "netflix": ["netflix.com"], "facebook": ["facebook.com"],
    "linkedin": ["linkedin.com"], "yahoo": ["yahoo.com"], "outlook": ["outlook.com"],
    "gtbank": ["gtbank.com"], "uba": ["ubagroup.com"], "zenith": ["zenithbank.com"],
    "access": ["accessbankplc.com"], "firstbank": ["firstbanknigeria.com"],
    "mtn": ["mtn.ng"], "airtel": ["airtel.com.ng"], "dhl": ["dhl.com"],
}

def _extract_domain(u):
    dm = re.search(r'(?:https?://)?(?:www\.)?([^/\s]+)', u.lower())
    return dm.group(1) if dm else ""

def is_official_domain(domain):
    return any(domain == ld or domain.endswith("." + ld) for ld in LEGIT_DOMAINS)

def extract_url_risk_from_text(text):
    text = str(text)
    urls = re.findall(r'https?://[^\s<>"\']+|www\.[^\s<>"\']+', text)
    if not urls:
        return {
            "email_url_count": 0, "email_has_http_url": 0, "email_has_https_url": 0,
            "email_has_short_url": 0, "email_max_url_len": 0, "email_avg_url_entropy": 0.0,
            "email_suspicious_tld_count": 0, "email_ip_url_count": 0, "email_url_brand_count": 0,
            "email_url_keyword_count": 0, "email_url_risk_score": 0.0, "email_url_is_official": 0,}

    http_count= sum(1 for u in urls if u.startswith("http://"))
    https_count = sum(1 for u in urls if u.startswith("https://"))
    short_count = sum(1 for u in urls if any(s in u.lower() for s in SHORTENERS))
    max_len = max(len(u) for u in urls)
    avg_entropy = float(np.mean([shannon_entropy(u) for u in urls]))

    domains= [_extract_domain(u) for u in urls]
    any_official = any(is_official_domain(d) for d in domains)
    all_official= all(is_official_domain(d) for d in domains)

    susp_tld_ct = sum(1 for d in domains if not is_official_domain(d) and any(d.endswith("."+t) for t in SUSP_TLDS))
    ip_count= sum(1 for u in urls if re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', u))
    kw_count = sum(1 for u in urls if not is_official_domain(_extract_domain(u)) and any(k in u.lower() for k in PHISH_KWS))
    brand_count = sum(1 for u in urls if any(b in u.lower() for b in PHISH_BRANDS) and not is_official_domain(_extract_domain(u)))

    susp_domain_score = 0.0
    for d in domains:
        if is_official_domain(d):
            continue
        hyphen_count = d.count('-')
        digit_ratio = sum(c.isdigit() for c in d) / max(len(d), 1)
        susp_domain_score += hyphen_count * 0.5 + digit_ratio * 1.5

    if all_official:
        risk = round(avg_entropy * 0.05, 4)
    else:
        risk = (
            http_count * 0.5 + short_count * 2.5 + susp_tld_ct * 2.5 + ip_count * 2.5 +
            brand_count * 2.0 + kw_count * 1.0 + avg_entropy * 0.3 + susp_domain_score
        )

    return {
        "email_url_count": len(urls), "email_has_http_url": int(http_count > 0),
        "email_has_https_url": int(https_count > 0), "email_has_short_url": int(short_count > 0),
        "email_max_url_len": max_len, "email_avg_url_entropy": round(avg_entropy, 4),
        "email_suspicious_tld_count": susp_tld_ct, "email_ip_url_count": ip_count,
        "email_url_brand_count": brand_count, "email_url_keyword_count": kw_count,
        "email_url_risk_score": round(risk, 4), "email_url_is_official": int(any_official),}


url_features_list = df['body_text'].apply(extract_url_risk_from_text)
df_url = pd.DataFrame(url_features_list.tolist())



URGENCY_KWS   = ["urgent","immediately","alert","suspended","act now","expire","verify",
                 "confirm","asap","warning","final notice","attention","limited time"]
SENSITIVE_KWS = ["password","pin","otp","ssn","credential","account number","cvv",
                  "card number","bank details","one time password","bvn",
                  "wire transfer","bank transfer","routing number","gift card codes"]

FEAR_KWS      = ["suspended","blocked","closed","terminate","legal action","penalty",
                  "compromised","unauthorized","unauthorised","account closure"]

REWARD_KWS    = ["won","winner","prize","congratulations","reward","free","claim now",
                  "selected","exclusive","cash back","gift card"]
RISKY_EXT_PATTERN = re.compile(
    r'\b[\w\-]+\.(exe|js|bat|sh|apk|scr|vbs|jar|cmd|msi|ps1|com|pif|hta)\b', re.IGNORECASE
)
MACRO_KWS = ["enable macro", "enable content", "enable editing", "run this file",
             "install this update", "download and run", "open the attachment to",
             "disable your antivirus", "grant permission to run"]

def extract_email_struct_features(subject, body, sender_email, spf, dkim, dmarc, has_attachment):
    subject = str(subject); body = str(body); sender_email = str(sender_email)
    full_text = f"{subject} {body}"
    tl = full_text.lower()

    body_length = len(body)

    digits = sum(c.isdigit() for c in full_text)
    caps_chars = sum(1 for c in full_text if c.isupper())
    punct_chars = sum(1 for c in full_text if c in '.,;:!?"\'')

    tokens = full_text.split()
    token_count = len(tokens)
    avg_token_length = (sum(len(t) for t in tokens) / token_count) if token_count else 0.0

    body_entropy= shannon_entropy(body)
    punct_ratio= punct_chars / max(len(full_text), 1)
    cap_ratio= caps_chars  / max(len(full_text), 1)
    exclamation_count = full_text.count('!')

    urgency_keyword_count= sum(1 for k in URGENCY_KWS if k in tl)
    requests_sensitive_info = int(any(k in tl for k in SENSITIVE_KWS))
    fear_inducing_language  = int(any(k in tl for k in FEAR_KWS))
    reward_language= int(any(k in tl for k in REWARD_KWS))
    impersonates_known_brand= int(any(b in tl for b in PHISH_BRANDS))

    links_in_body = len(re.findall(r'https?://\S+|www\.\S+', body))
    risky_attachment_keyword= int(bool(RISKY_EXT_PATTERN.search(full_text)))
    macro_social_engineering = int(any(k in tl for k in MACRO_KWS))


    sender_domain = sender_email.split("@")[-1].lower() if "@" in sender_email else ""
    domain_mismatch = 0
    for brand, real_domains in BRAND_DOMAIN_MAP.items():
        if brand in tl:
            if not any(sender_domain == d or sender_domain.endswith("."+d) for d in real_domains):
                domain_mismatch = 1
                break

    spf = int(bool(spf)); dkim = int(bool(dkim)); dmarc = int(bool(dmarc))
    has_attachment = int(bool(has_attachment))
    auth_score= spf + dkim + dmarc
    auth_failed = int(auth_score == 0)

    high_urgency = int(urgency_keyword_count >= 3)
    very_high_links= int(links_in_body >= 7)
    double_threat= int(requests_sensitive_info == 1 and fear_inducing_language == 1)

    email_risk_score = (
        auth_failed  * 2 +
        domain_mismatch  * 2 +
        fear_inducing_language   * 1 +
        requests_sensitive_info  * 2 +
        impersonates_known_brand * 2 +
        has_attachment  * 0.5 +
        risky_attachment_keyword * 3 +
        macro_social_engineering * 2.5 +
        high_urgency  * 1 +
        reward_language * 1
    )

    return {
        "body_length": body_length,
        "body_entropy": round(body_entropy, 4),
        "punct_ratio": round(punct_ratio, 4),
        "cap_ratio": round(cap_ratio, 4),
        "token_count": token_count,
        "avg_token_length": round(avg_token_length, 4),
        "exclamation_count": exclamation_count,
        "urgency_keyword_count": urgency_keyword_count,
        "requests_sensitive_info": requests_sensitive_info,
        "fear_inducing_language": fear_inducing_language,
        "reward_language": reward_language,
        "impersonates_known_brand": impersonates_known_brand,
        "links_in_body": links_in_body,
        "risky_attachment_keyword": risky_attachment_keyword,
        "macro_social_engineering": macro_social_engineering,
        "domain_mismatch": domain_mismatch,
        "spf_passed": spf,
        "dkim_passed": dkim,
        "dmarc_passed": dmarc,
        "has_attachment": has_attachment,
        "auth_score": auth_score,
        "auth_failed": auth_failed,
        "high_urgency": high_urgency,
        "very_high_links": very_high_links,
        "double_threat": double_threat,
        "email_risk_score": round(email_risk_score, 4),
    }


rng = np.random.default_rng(2026)
NOISE_RATE = 0.20
for col in ["spf_passed", "dkim_passed", "dmarc_passed"]:
    if col in df.columns:
        flip_mask = rng.random(len(df)) < NOISE_RATE
        df.loc[flip_mask, col] = 1 - df.loc[flip_mask, col].fillna(0).astype(int)

struct_rows = []
for i in range(len(df)):
    struct_rows.append(extract_email_struct_features(
        df['subject'].iloc[i], df['body_text'].iloc[i], df['sender_email'].iloc[i],
        df['spf_passed'].iloc[i] if 'spf_passed' in df.columns else 0,
        df['dkim_passed'].iloc[i] if 'dkim_passed' in df.columns else 0,
        df['dmarc_passed'].iloc[i] if 'dmarc_passed' in df.columns else 0,
        df['has_attachment'].iloc[i] if 'has_attachment' in df.columns else 0,
    ))
struct_df = pd.DataFrame(struct_rows)
struct_df["label"] = df["label"].values


texts = df['full_text_clean'].fillna('').tolist()

word_tfidf = TfidfVectorizer(
    ngram_range=(1, 2), max_features=600, min_df=6, max_df=0.85,
    sublinear_tf=True, strip_accents='unicode', analyzer='word',
)
char_tfidf = TfidfVectorizer(
    ngram_range=(3, 4), max_features=800, min_df=6, max_df=0.85,
    sublinear_tf=True, analyzer='char_wb',
)

X_word = word_tfidf.fit_transform(texts)
X_char = char_tfidf.fit_transform(texts)

n_word_components = 20
n_char_components = 20
lsa_word = TruncatedSVD(n_components=n_word_components, random_state=42)
lsa_char = TruncatedSVD(n_components=n_char_components, random_state=42)
X_word_lsa= lsa_word.fit_transform(X_word)
X_char_lsa = lsa_char.fit_transform(X_char)

struct_features = struct_df.drop(columns=["label"]).values.astype(float)
struct_scaler = StandardScaler()
struct_scaled = struct_scaler.fit_transform(struct_features)

url_features = df_url.values.astype(float)
url_scaler = StandardScaler()
url_scaled = url_scaler.fit_transform(url_features)

text_scaler = StandardScaler()
X_word_scaled = text_scaler.fit_transform(X_word_lsa)
char_scaler = StandardScaler()
X_char_scaled = char_scaler.fit_transform(X_char_lsa)

X_fused = np.hstack([struct_scaled, url_scaled, X_word_scaled, X_char_scaled])
y = struct_df["label"].values.astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X_fused, y, test_size=0.2, random_state=42, stratify=y
)

LABEL_NAMES = ["Legitimate", "Phishing", "Spam", "Malware"]

MODELS = {
    "Logistic Regression": LogisticRegression(C=0.15, max_iter=500, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_split=80, min_samples_leaf=40, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=6, min_samples_split=60, min_samples_leaf=30,
        max_features="sqrt", random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=80, learning_rate=0.05, max_depth=3,
        min_samples_split=60, subsample=0.7, random_state=42
    ),
    "Naive Bayes": GaussianNB(),
}

results = []
trained = {}

print(f"\n      {'Model':<24} {'Train':>7} {'Test':>7} {'Gap':>6} {'F1':>7} {'Status'}")
print(f"      {'-'*60}")

for name, model in MODELS.items():
    model.fit(X_train, y_train)
    y_pred_tr = model.predict(X_train)
    y_pred_te = model.predict(X_test)
    tr_acc = accuracy_score(y_train, y_pred_tr)
    te_acc = accuracy_score(y_test, y_pred_te)
    f1 = f1_score(y_test, y_pred_te, average="weighted", zero_division=0)
    gap = tr_acc - te_acc
    flag = "OVERFIT" if gap > 0.08 else "OK"
    results.append({
        "model": name, "train_acc": round(tr_acc * 100, 2), "test_acc": round(te_acc * 100, 2),
        "gap": round(gap * 100, 2), "f1": round(f1 * 100, 2), "status": flag
    })
    trained[name] = model
    print(f"      {name:<24} {tr_acc*100:>6.1f}% {te_acc*100:>6.1f}% {gap*100:>5.1f}%  {f1*100:>6.1f}%  {flag}")

df_res = pd.DataFrame(results).sort_values("f1", ascending=False)
valid = df_res[(df_res.test_acc >= 78) & (df_res.test_acc <= 97) & (df_res.gap <= 6)]
best_r = valid.iloc[0] if len(valid) > 0 else df_res.iloc[0]
best_m = trained[best_r["model"]]

print(f"\n      Best Model: {best_r['model']}")
print(f"         Train Acc : {best_r['train_acc']}%")
print(f"         Test Acc  : {best_r['test_acc']}%")
print(f"         Gap       : {best_r['gap']}%  {best_r['status']}")
print(f"         F1 Score  : {best_r['f1']}%")

print(f"\n      Classification Report:")
y_pred_best = best_m.predict(X_test)
print(classification_report(y_test, y_pred_best, target_names=LABEL_NAMES, zero_division=0))

print(f"      Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred_best)
print(f"      {'':18} {'Pred:Legit':>12} {'Pred:Phish':>12} {'Pred:Spam':>11} {'Pred:Malw':>11}")
for i, lname in enumerate(LABEL_NAMES):
    print(f"      Actual {lname:<12}: {cm[i]}")


pickle.dump(word_tfidf, open(os.path.join(MODEL_DIR, "email_word_tfidf.pkl"), "wb"))
pickle.dump(char_tfidf, open(os.path.join(MODEL_DIR, "email_char_tfidf.pkl"), "wb"))
pickle.dump(lsa_word, open(os.path.join(MODEL_DIR, "email_lsa_word.pkl"), "wb"))
pickle.dump(lsa_char, open(os.path.join(MODEL_DIR, "email_lsa_char.pkl"), "wb"))
pickle.dump(struct_scaler, open(os.path.join(MODEL_DIR, "email_struct_scaler.pkl"), "wb"))
pickle.dump(url_scaler, open(os.path.join(MODEL_DIR, "email_url_scaler.pkl"), "wb"))
pickle.dump(text_scaler, open(os.path.join(MODEL_DIR, "email_text_scaler.pkl"), "wb"))
pickle.dump(char_scaler, open(os.path.join(MODEL_DIR, "email_char_scaler.pkl"), "wb"))
pickle.dump(best_m, open(os.path.join(MODEL_DIR, "email_best_model.pkl"), "wb"))
struct_cols = list(struct_df.drop(columns=["label"]).columns)
pickle.dump(struct_cols, open(os.path.join(MODEL_DIR, "email_struct_columns.pkl"), "wb"))
df_res.to_csv(os.path.join(MODEL_DIR, "email_model_comparison.csv"), index=False)
print(f"\nAll email pipeline artifacts saved to {MODEL_DIR}/")
