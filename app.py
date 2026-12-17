
import streamlit as st
import json, os, re, math, hashlib, pickle, time
from datetime import datetime
import pandas as pd
import numpy as np
import base64



# Page 
st.set_page_config(
    page_title="PhishGuard",
    page_icon = r"C:\Users\PC\Downloads\Gemini_Generated_Image_hmmoc6hmmoc6hmmo.png",
    initial_sidebar_state="expanded",
)


st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

  /* Global Reset & Typography */
  html, body, [class*="css"] { 
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; 
    color: #f0f6fc;
  }

  /* Main App Canvas */
  .stApp { 
    background-color: #0d1117;
    background-image: radial-gradient(circle at 2px 2px, #161b22 1px, transparent 0);
    background-size: 40px 40px;
  }

  /* Refined Sidebar */
  [data-testid="stSidebar"] {
    background-color: #0d1117;
    border-right: 1px solid rgba(240, 246, 252, 0.1);
  }

  /* Premium Glass Cards */
  .pg-card {
    background: rgba(22, 27, 34, 0.7);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(240, 246, 252, 0.1);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 20px;
  }

  /* Signal Badges (Fixes your missing 'OK' labels) */
  .badge-ok { 
    background: rgba(63, 185, 80, 0.2); 
    color: #56d364; 
    border: 1px solid rgba(63, 185, 80, 0.3);
    border-radius: 6px; 
    padding: 2px 10px; 
    font-size: 0.8rem;
    font-weight: 600;
    display: inline-block;
    margin-right: 8px;
  }
  .badge-danger { 
    background: rgba(248, 81, 73, 0.15); 
    color: #ff7b72; 
    border: 1px solid rgba(248, 81, 73, 0.3);
    border-radius: 6px; 
    padding: 2px 10px; 
    font-size: 0.8rem;
    font-weight: 600;
    display: inline-block;
    margin-right: 8px;
  }

  /* Elegant Verdict Banners */
  .verdict-safe {
    background: rgba(35, 134, 54, 0.15);
    border: 1px solid rgba(63, 185, 80, 0.3);
    color: #56d364;
    border-radius: 12px;
    padding: 16px 20px;
  }
  .verdict-warn {
    background: rgba(187, 128, 9, 0.15);
    border: 1px solid rgba(210, 153, 34, 0.3);
    color: #e3b341;
    border-radius: 12px;
    padding: 16px 20px;
  }
  .verdict-danger {
    background: rgba(248, 81, 73, 0.1);
    border: 1px solid rgba(248, 81, 73, 0.3);
    color: #ff7b72;
    border-radius: 12px;
    padding: 16px 20px;
  }

  /* Minimalist Metric Boxes */
  .metric-box {
    background: transparent;
    border: 1px dashed rgba(240, 246, 252, 0.2);
    border-radius: 12px;
    padding: 20px;
    text-align: center;
  }
  .metric-val { 
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.2rem; 
    font-weight: 600; 
    color: #58a6ff;
  }
  .metric-lbl { font-size: 0.75rem; color: #8b949e; text-transform: uppercase; letter-spacing: 1.5px; }

  /* Sleek Buttons */
  .stButton > button {
    background: #21262d;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 10px;
    font-weight: 500;
    padding: 8px 20px;
    width: 100%;
  }
  .stButton > button:hover {
    background: #1f6feb;
    color: white;
    box-shadow: 0 4px 12px rgba(31, 111, 235, 0.3);
  }

  /* Input Fields Refinement */
  .stTextInput > div > div > input {
    background: #0d1117 !important;
    border: 1px solid #30363d !important;
    color: #f0f6fc !important;
    border-radius: 10px !important;
  }

  /* Tab Strip */
  .stTabs [data-baseweb="tab-list"] { background: rgba(22, 27, 34, 0.5); padding: 4px; border-radius: 12px; }
  .stTabs [data-baseweb="tab"] { color: #8b949e; border-radius: 8px; }
  .stTabs [aria-selected="true"] { background: #21262d !important; color: #58a6ff !important; }

  h1, h2, h3 { font-weight: 700 !important; }
  hr { border-color: rgba(48, 54, 61, 0.8); }
</style>
""", unsafe_allow_html=True)

# Constants
MODEL_DIR  = "./models"
USERS_FILE = "./users.json"

URL_LABELS= {0:"Benign", 1:"Phishing", 2:"Defacement",  3:"Malware"}
SMS_LABELS= {0:"Legitimate",1:"Phishing", 2:"Spam", 3:"Malware Link"}
EMAIL_LABELS= {0:"Legitimate",1:"Phishing", 2:"Spam",  3:"Malware"}
USER_LABELS  = {0:"Low Risk",1:"Medium Risk", 2:"High Risk"}

SAFE_LABELS  = {"Benign","Legitimate","Low Risk"}
WARN_LABELS  = {"Spam","Medium Risk"}
DANGER_LABELS= {"Phishing","Malware","Malware Link","Defacement","High Risk"}

#  Helpers
def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()

def load_users():
    if not os.path.exists(USERS_FILE): return {}
    with open(USERS_FILE) as f: return json.load(f)

def save_users(u):
    with open(USERS_FILE,"w") as f: json.dump(u, f, indent=2)

@st.cache_resource(show_spinner=False)
def load_model(name):
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path): return None
    with open(path,"rb") as f: return pickle.load(f)

def shannon_entropy(s):
    if not s: return 0.0
    freq = {c: s.count(c)/len(s) for c in set(s)}
    return -sum(p*math.log2(p) for p in freq.values())

SHORTENERS   = ["bit.ly","tinyurl","t.co","goo.gl","ow.ly","is.gd","buff.ly","rb.gy","cutt.ly","shorturl","tiny.cc"]


SUSP_TLDS    = ["xyz","tk","ml","ga","cf","pw","top","ru","click","live","online","gq","apk",
                "io","me","co","biz","info","zip","mov","app"]

PHISH_BRANDS = ["gtbank","zenith","access","uba","firstbank","paypal","google","amazon",
                "microsoft","apple","netflix","facebook","mtn","airtel","dhl","cbn","inec"]

PHISH_KWS    = ["login","verify","confirm","secure","update","suspended","alert","pin",
                "otp","bvn","reset","validate","urgent","claim","signin","password","credential"]

LEGIT_DOMAINS = [
    "google.com","googleapis.com","accounts.google.com","mail.google.com",
    "paypal.com","amazon.com","amazon.co.uk","microsoft.com","apple.com",
    "netflix.com","facebook.com",
    "gtbank.com","ubagroup.com","zenithbank.com","accessbankplc.com",
    "firstbanknigeria.com","kuda.com","opayweb.com","fidelitybank.ng",
    "mtn.ng","airtel.com.ng","gloworld.com",
    "dhl.com","jumia.com.ng","konga.com","dstv.com",
]

def _extract_domain(u):
    dm = re.search(r'(?:https?://)?(?:www\.)?([^/\s]+)', u.lower())
    return dm.group(1) if dm else ""

def is_legit_url(u):
    """Return True if URL's domain IS (or is a genuine subdomain of) a known
    legitimate domain. Uses proper domain parsing (handles www.) rather than
    a raw substring match, which previously failed on e.g. https://www.gtbank.com."""
    domain = _extract_domain(u)
    return any(domain == ld or domain.endswith("." + ld) for ld in LEGIT_DOMAINS)


TRUSTED_DOMAINS = {
    "microsoft.com","google.com","apple.com","amazon.com","paypal.com",
    "facebook.com","netflix.com","instagram.com","twitter.com","linkedin.com",
    "youtube.com","github.com","stackoverflow.com","wikipedia.org",
    "gtbank.com","zenithbank.com","accessbankplc.com","firstbanknigeria.com",
    "mtn.com","airtel.com.ng","dhl.com","cbn.gov.ng",
}

def get_registered_domain(url):
    """Extract the registered domain (e.g. microsoft.com from www.microsoft.com)."""
    import re
    from urllib.parse import urlparse
    parsed = urlparse(url if "://" in url else "http://" + url)
    host = parsed.netloc or parsed.path.split("/")[0]
    host = host.lower().split(":")[0]  # strip port
    parts = host.split(".")
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return host

def is_trusted(url):
    """Return True if URL belongs to a known trusted domain."""
    return get_registered_domain(url) in TRUSTED_DOMAINS

SMS_SLANG = {
    r'\bur\b':'your',
    r'\bu\b': 'you',
    r'\bnw\b':'now',
    r'\b2day\b':  'today',
    r'\b4ever\b': 'forever',
    r'\bb4\b': 'before',
    r'\bpls\b':'please',
    r'\bplz\b':'please',
    r'\bmsg\b': 'message',
    r'\bacct\b':  'account',
    r'\bvrfy\b':'verify',
    r'\bxpire\b': 'expire',
    r'\bclk\b':   'click',
    r'\bclck\b':'click',
    r'\bdn\b': 'done',
    r'\bwiv\b': 'with',
    r'\bdat\b':   'that',
    r'\bdis\b':'this',
    r'\bwat\b':   'what',
    r'\bsef\b':   'self',
    r'\bcomot\b': 'remove',
    r'\b2\b':'to',
    r'\b4\b':  'for',
    r'\botp\b': 'one time password',
    r'\bbvn\b':'bank verification number',
    r'\bnin\b': 'national id number',
    # NOTE: 'ver','atm','pin','no','go','na','got','send','get','pay' excluded —
    # they are valid English words whose replacement corrupts legitimate messages.
}

def normalise_slang(text):
    text = str(text).lower()
    for pat, rep in SMS_SLANG.items():
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    return text

def clean_sms_text(text):
    text = str(text)
    caps = re.findall(r'\b[A-Z]{3,}\b', text)
    caps_sig = " ".join([f"CAPS_{w}" for w in caps]) if caps else ""
    text = re.sub(r'https?://[^\s]+|www\.[^\s]+|bit\.ly/\S+|tinyurl\S+', ' URLTOKEN ', text, flags=re.IGNORECASE)
    BRANDS = ["gtbank","zenith","access","uba","firstbank","kuda","opay",
              "mtn","airtel","glo","cbn","inec","nimc","jamb","waec","dhl",
              "paypal","amazon","microsoft","apple"]
    for b in BRANDS:
        if b in text.lower(): text += f" BRAND_{b.upper()}"
    text = normalise_slang(text)
    text = text.lower()
    excl = text.count('!')
    if excl >= 2: text += " MULTI_EXCLAIM"
    text = re.sub(r'[^a-z0-9\s_]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    if caps_sig: text = text + " " + caps_sig.lower()
    return text

def clean_email_text(text):
    text = str(text)
    text = re.sub(r'https?://\S+|www\.\S+', ' URLTOKEN ', text)
    caps_words = re.findall(r'\b[A-Z]{3,}\b', text)
    caps_signal = " ".join([f"CAPS_{w}" for w in caps_words])
    text = text.lower()
    text = re.sub(r'[\n\r\t]', ' ', text)
    text = re.sub(r'[^a-z0-9\s!?$]', ' ', text)
    text = re.sub(r'!+', ' EXCLAIM ', text)
    text = re.sub(r'\?+', ' QUESTION ', text)
    text = re.sub(r'\$+', ' DOLLAR ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    if caps_signal: text = text + " " + caps_signal.lower()
    return text

def url_risk_features(text, mode="email"):
   
    urls = re.findall(r'https?://[^\s<>"\']+|www\.[^\s<>"\']+|bit\.ly/\S+|tinyurl\S+', text, re.IGNORECASE)

    if not urls:
        if mode == "email":
            return {k: 0 for k in [
                "email_url_count","email_has_http_url","email_has_https_url",
                "email_has_short_url","email_max_url_len","email_avg_url_entropy",
                "email_suspicious_tld_count","email_ip_url_count",
                "email_url_brand_count","email_url_keyword_count","email_url_risk_score",
                "email_url_is_official"]}
        else:
            return {k: 0 for k in [
                "sms_has_url","sms_url_count","sms_is_short_url","sms_url_len",
                "sms_url_entropy","sms_susp_tld","sms_ip_in_url","sms_brand_in_url",
                "sms_kw_in_url","sms_url_risk_score","sms_url_is_apk",
                "sms_url_hyphen_count","sms_url_digit_ratio","sms_url_subdomain_brand",
                "sms_url_is_official"]}

    url= urls[0]
    url_low = url.lower()

    is_short= int(any(s in url_low for s in SHORTENERS))
    url_len = len(url)
    url_ent = round(shannon_entropy(url), 4)
    susp_tld  = int(any(url_low.endswith("."+t) or ("."+t+"/") in url_low for t in SUSP_TLDS))
    ip_in_url = int(bool(re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', url)))
    avg_ent= float(np.mean([shannon_entropy(u) for u in urls]))
    http_c = sum(1 for u in urls if u.startswith("http://"))
    https_c = sum(1 for u in urls if u.startswith("https://"))

    # Domain pattern analysis (common to both modes)
    dm        = re.search(r'(?:https?://|www\.)([^/\s]+)', url_low)
    domain    = dm.group(1) if dm else ""
    hyphens   = url.count('-')  # full URL incl. path
    digit_r   = round(sum(c.isdigit() for c in domain) / max(len(domain), 1), 4)
    # Brand appears in domain but NOT on a real brand's own domain
    subdomain_brand = int(
        any(b in domain for b in PHISH_BRANDS) and not is_legit_url(url)
    )

    if mode == "email":
        all_official = all(is_legit_url(u) for u in urls)
        # FIX only count brand/keyword hits on non-legit domains
        brand_hit = int(any(b in url_low for b in PHISH_BRANDS) and not is_legit_url(url))
        kw_hit = int(any(k in url_low for k in PHISH_KWS) and not is_legit_url(url))

        # Apply to all URLs in message
        susp_tld_ct = sum(1 for u in urls if not is_legit_url(u) and any(u.lower().endswith("."+t) or ("."+t+"/") in u.lower() for t in SUSP_TLDS))
        ip_count = sum(1 for u in urls if re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', u))
        kw_count= sum(1 for u in urls if any(k in u.lower() for k in PHISH_KWS) and not is_legit_url(u))
        safe_brand  = sum(1 for u in urls if any(b in u.lower() for b in PHISH_BRANDS) and not is_legit_url(u))
        short_c= sum(1 for u in urls if any(s in u.lower() for s in SHORTENERS))

        # Domain-pattern suspiciousness across all URLs (skip official domains)
        susp_domain = sum(
            dm2.group(1).count('-') * 0.5 + (sum(c.isdigit() for c in dm2.group(1)) / max(len(dm2.group(1)),1)) * 1.5
            for u in urls
            for dm2 in [re.search(r'(?:https?://|www\.)([^/\s]+)', u.lower())]
            if dm2 and not is_legit_url(u)
        )

        if all_official:
            risk = round(avg_ent * 0.05, 4)
        else:
            risk = (
                sum(1 for u in urls if u.startswith("http://")) * 0.5 +
                short_c* 2.5 +
                susp_tld_ct  * 2.5 +
                ip_count* 2.5 +
                safe_brand * 2.0 +
                kw_count* 1.0 +
                avg_ent * 0.3 +
                susp_domain
            )
        return {
            "email_url_count": len(urls),
            "email_has_http_url":  int(http_c > 0),
            "email_has_https_url": int(https_c > 0),
            "email_has_short_url": int(is_short > 0),
            "email_max_url_len":   url_len,
            "email_avg_url_entropy": round(avg_ent, 4),
            "email_suspicious_tld_count": susp_tld_ct,
            "email_ip_url_count":     ip_count,
            "email_url_brand_count":  safe_brand,
            "email_url_keyword_count":kw_count,
            "email_url_risk_score":   round(risk, 4),
            "email_url_is_official":  int(any(is_legit_url(u) for u in urls)),
        }
    else:
        # SMS mode
        is_off = int(is_legit_url(url))
        kw_hit  = int(not is_off and any(k in url_low for k in PHISH_KWS))
        brand_hit = int(not is_off and any(b in url_low for b in PHISH_BRANDS))
        is_apk  = int(".apk" in url_low)
        susp_tld_sms = int(not is_off and susp_tld)
        hyphens_sms = 0 if is_off else hyphens
        subdomain_brand_sms = 0 if is_off else subdomain_brand

        if is_off:
            # Genuine official domain -> near-zero risk regardless of
            # incidental keywords/entropy in the path. Mirrors
            # SMS_module.py's extract_sms_url_features exactly.
            risk = round(url_ent * 0.05, 4)
        else:
            risk = (
                is_short * 2.5 +
                susp_tld_sms * 2.5 +
                ip_in_url* 3.0 +
                brand_hit* 1.5 +
                kw_hit* 2.0 +
                is_apk* 3.0 +
                url_ent * 0.3 +
                hyphens_sms * 0.8 +
                digit_r * 2.0 +
                subdomain_brand_sms  * 2.0
            )

        return {
            "sms_has_url": 1,
            "sms_url_count": len(urls),
            "sms_is_short_url":is_short,
            "sms_url_len": url_len,
            "sms_url_entropy": url_ent,
            "sms_susp_tld": susp_tld_sms,
            "sms_ip_in_url":   ip_in_url,
            "sms_brand_in_url":brand_hit,
            "sms_kw_in_url":   kw_hit,
            "sms_url_risk_score":  round(risk, 4),
            "sms_url_is_apk": is_apk,
            "sms_url_hyphen_count":hyphens_sms,
            "sms_url_digit_ratio": digit_r,
            "sms_url_subdomain_brand":  subdomain_brand_sms,
            "sms_url_is_official": is_off,
        }

def render_verdict(label, proba, label_map):
    RISK_LEVEL = {
        "Benign":"Low",    "Legitimate":  "Low",  "Low Risk":    "Low",
        "Spam": "Medium", "Medium Risk": "Medium",
        "Defacement":  "High", "Phishing":"High","Malware": "High",
        "Malware Link":"High", "High Risk": "High",
    }
    RISK_SCORE = {"Low": 0, "Medium": 50, "High": 85}
    RISK_CSS   = {"Low": "verdict-safe", "Medium": "verdict-warn", "High": "verdict-danger"}
    RISK_ICON  = {"Low": "✅", "Medium": "⚠️", "High": "🚨"}
    RISK_SUMMARIES = {
        "Low":    "We didn't detect strong scam signals, but always stay vigilant.",
        "Medium": "Some suspicious patterns were detected. Proceed with caution.",
        "High":   "Strong scam signals detected. Do not proceed — this is likely malicious.",
    }
    THREAT_MSGS = {
        "Benign": "No specific threat patterns were found, but this does not guarantee safety.",
        "Legitimate": "No specific threat patterns were found, but this does not guarantee safety.",
        "Low Risk": "No critical risk factors were identified in your profile.",
        "Spam": "This message contains spam-like patterns. Avoid clicking links or responding.",
        "Medium Risk":"Some risk factors were identified. Review your security settings.",
        "Defacement":"This URL appears to be associated with website defacement activity.",
        "Phishing": "This content is designed to steal your credentials or personal information.",
        "Malware": "This URL or content may download or distribute malicious software.",
        "Malware Link":"This message contains a link that may lead to malware.",
        "High Risk":"Your profile indicates high susceptibility to phishing attacks.",
    }

    risk_level = RISK_LEVEL.get(label, "High")
    score = RISK_SCORE[risk_level]
    css = RISK_CSS[risk_level]
    icon = RISK_ICON[risk_level]
    summary = RISK_SUMMARIES[risk_level]
    threat_msg = THREAT_MSGS.get(label, "Analysis complete.")
    conf = max(proba) * 100

    st.markdown(f"""
    <div class="{css}" style="padding:22px 26px;">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">
        <span style="font-size:1.5rem">{icon}</span>
        <span style="font-size:1rem;font-weight:600;opacity:.75">Risk Level:</span>
        <span style="font-size:1.3rem;font-weight:700;">{risk_level}</span>
      </div>
      <div style="font-size:0.82rem;opacity:.7;margin-bottom:14px;">Score: {score} / 100 &nbsp;·&nbsp; Confidence: {conf:.1f}%</div>
      <div style="font-size:0.9rem;font-weight:600;margin-bottom:4px;">Analysis Summary:</div>
      <div style="font-size:0.95rem;font-weight:700;margin-bottom:10px;">{summary}</div>
      <div style="font-size:0.83rem;opacity:.8;font-style:italic;">{threat_msg}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Confidence breakdown**")
    for idx, p in enumerate(proba):
        lname = label_map.get(idx, str(idx))
        st.progress(float(p), text=f"{lname} — {p*100:.1f}%")

def render_signals(signals):
    if not signals: return
    st.markdown("**Detected Signals**")
    for s in signals:
        if s["risk"]:
            st.markdown(f'<span class="badge-danger">⚠ RISK</span>&nbsp; {s["text"]}', unsafe_allow_html=True)
        else:
            st.markdown(f'<span class="badge-ok">✓ OK</span>&nbsp; {s["text"]}', unsafe_allow_html=True)

# Auth Pages 
def page_login():
    st.markdown('<div class="pg-card">', unsafe_allow_html=True)
    st.markdown("### Login")
    username = st.text_input("Username", key="li_user")
    password = st.text_input("Password", type="password", key="li_pass")
    if st.button("Login", key="btn_login"):
        if not username or not password:
            st.error("Please enter username and password.")
            return
        users = load_users()
        user  = users.get(username.lower())
        if not user or user["password_hash"] != sha256(password):
            st.error("Invalid username or password.")
            return
        st.session_state["user"] = user
        st.session_state["page"] = "dashboard"
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

def page_register():
    st.markdown('<div class="pg-card">', unsafe_allow_html=True)
    st.markdown("### Create Account")
    st.caption("We collect a few details to personalise your phishing risk assessment.")

    c1, c2 = st.columns(2)
    with c1:
        username= st.text_input("Username ")
        password= st.text_input("Password ", type="password")
        confirm= st.text_input("Confirm Password ", type="password")
        full_name  = st.text_input("Full Name ")
        age= st.number_input("Age ", 16, 100, 18)
        gender = st.selectbox("Gender ", ["Male", "Female", "Prefer not to say"])
    with c2:
        edu= st.selectbox("Education Level ", ["High School","HND / Diploma","Bachelor","Master","PhD","Other"])
        job_role  = st.text_input("Job Role ", placeholder="e.g. Software Engineer")
        department = st.text_input("Department ", placeholder="e.g. Finance, IT, HR")
        tech_prof = st.selectbox("How Good Are You With Computers? ", ["Beginner","Intermediate","Advanced","Expert"])
        device = st.selectbox("Primary Device ", ["Desktop","Tablet","Mobile"])
        internet_freq = st.selectbox("How Often Do You Use the Internet?", ["Daily","Weekly","Monthly","Seasonal"])

    st.markdown("---")
    st.markdown("**Security Profile**")
    c3, c4, c5 = st.columns(3)
    with c3:
        two_fa = st.selectbox("Two-Factor Authentication Enabled?", [("Yes",1),("No",0)], format_func=lambda x:x[0])[1]
        cyber_tr= st.selectbox("Completed Cyber Security Training?", [("Yes",1),("No",0)], format_func=lambda x:x[0])[1]
        hover= st.selectbox("Do You Hover Over Links Before Clicking?", ["Never","Sometimes","Always"])
    with c4:
        privacy= st.selectbox("Privacy Settings Strictness", ["Low","Medium","High"])
        stress = st.selectbox("Workload Stress Level", ["Low","Medium","High"])
        income= st.number_input("Annual Income (NGN)", 0, 100_000_000, 50_000, step=1_000)
    with c5:
        household= st.number_input("Household Size", 1, 20, 3)
        email_vol= st.number_input("Emails Responded To Per Day", 1, 1000, 30)
        resp_time= st.number_input("Avg Email Response Time (seconds)", 1, 3600, 120)

    st.markdown("---")
    st.markdown("**Phishing Experience & Behaviour**")
    c6, c7 = st.columns(2)
    with c6:
        prev_click= st.number_input("Times You've Clicked a Phishing Link", 0, 50, 0)
        prev_vict = st.selectbox("Have You Been a Phishing Victim Before?", [("No",0),("Yes",1)], format_func=lambda x:x[0])[1]
        trust  = st.slider("How Much Do You Trust Messages From Strangers? (1=Never, 10=Always)", 1, 10, 5)
        phish_exp  = st.selectbox("Have You Received a Suspicious Email/Message Before?", ["Yes","No","Maybe"])
    with c7:
        breach = st.selectbox("Past Data Breach Exposure?", [("No",0),("Yes",1)], format_func=lambda x:x[0])[1]
        reports = st.number_input("Suspicious Emails You've Reported", 0, 100, 0)
        soc_media= st.slider("Social Media Presence (1=Very Low, 10=Very High)", 1, 10, 5)
        open_hour= st.slider("Usual Hour You Open Emails (0–23)", 0, 23, 9)
        online_hours = st.slider("Daily Online/Social Media Hours", 1, 16, 4)

    st.markdown("---")
    st.markdown("**Cognitive & Personality Profile**")
    st.caption("These questions help assess your decision-making style and phishing awareness — key factors identified by cybersecurity research.")
    c8, c9 = st.columns(2)
    with c8:
        phish_conf   = st.selectbox(
            "How Confident Are You in Identifying Phishing Attempts?",
            [(1,"1 – Not Confident At All"),(2,"2 – Slightly Confident"),
             (3,"3 – Neutral"),(4,"4 – Somewhat Confident"),(5,"5 – Very Confident")],
            format_func=lambda x: x[1])[0]
        cogn_style   = st.selectbox(
            "When Evaluating an Email, I Tend To...",
            [("Intuitive","Go with my gut feeling / first impression"),
             ("Analytical","Carefully analyse before deciding")],
            format_func=lambda x: x[1])[0]
        train_freq   = st.selectbox(
            "How Often Do You Receive Cybersecurity Awareness Training?",
            ["Never","Rarely","Monthly","Quarterly","Annually"])
    with c9:
        agreeableness = st.slider(
            "Agreeableness — I tend to trust that people I interact with are honest (1=Strongly Disagree, 10=Strongly Agree)",
            1, 10, 5)
        neuroticism   = st.slider(
            "Neuroticism — I easily feel worried, stressed or anxious under pressure (1=Never, 10=Always)",
            1, 10, 5)

    if st.button("Create Account", key="btn_register"):
        if not username or not password or not full_name:
            st.error("Please fill in all required fields.")
            return
        if password != confirm:
            st.error("Passwords do not match."); return
        if len(password) < 6:
            st.error("Password must be at least 6 characters."); return
        users = load_users()
        if username.lower() in users:
            st.error("Username already exists. Please log in."); return
        profile = {
            "username": username.lower(), "password_hash": sha256(password),
            "full_name": full_name, "created_at": datetime.now().isoformat(),
            "age": int(age), "gender": gender,
            "education_level": edu, "job_role": job_role,
            "department": department, "technical_proficiency": tech_prof,
            "primary_device": device,
            "two_factor_auth_enabled": two_fa,
            "cybersecurity_training": cyber_tr,
            "link_hover_behavior": hover,
            "privacy_setting_strictness": privacy,
            "workload_stress_level": stress,
            "annual_income_ngn": int(income),
            "household_size": int(household),
            "email_volume_per_day": int(email_vol),
            "avg_email_response_time_seconds": int(resp_time),
            "previous_phishing_clicks": int(prev_click),
            "previous_victimization": prev_vict,
            "trust_propensity_score": trust,
            "phishing_experience": phish_exp,
            "past_data_breach_exposure": breach,
            "reported_suspicious_emails": int(reports),
            "social_media_presence": soc_media,
            "email_open_hour": int(open_hour),
            "online_activity_hours": int(online_hours),
            "phishing_confidence": int(phish_conf),
            "cognitive_style": cogn_style,
            "training_frequency": train_freq,
            "agreeableness_score": int(agreeableness),
            "neuroticism_score": int(neuroticism),
            "internet_usage_frequency": internet_freq,
            "daily_internet_usage_hours": 8,
            "verification_attempt": 0,
            "social_engineering_match": 0,
            "email_relevance_to_user": "Medium",
        }
        users[username.lower()] = profile
        save_users(users)
        st.session_state["user"] = profile
        st.session_state["page"] = "dashboard"
        st.success("Account created! Redirecting...")
        time.sleep(1); st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

def page_dashboard():
    user = st.session_state["user"]

    # Sidebar
    with st.sidebar:
        st.markdown(f"""
        <div style="text-align:center;padding:12px 0 20px">
          <div style="font-size:2.5rem"> 👥 </div>
          <div style="font-size:1.1rem;font-weight:700;color:#e6edf3">{user['full_name']}</div>
          <div style="font-size:0.8rem;color:#8b949e">{user['username']}</div>
        </div>""", unsafe_allow_html=True)
        st.divider()
        pages = {
            "Dashboard": "dashboard_home",
            "Risk Assessment": "assess",
            f"URL Checker": "url",
            "SMS Detector": "sms",
            "Email Detector": "email",
        }
        for label, key in pages.items():
            active = st.session_state.get("subpage") == key
            if st.button(label, key=f"nav_{key}", use_container_width=True,
                         type="primary" if active else "secondary"):
                st.session_state["subpage"] = key
                st.rerun()
        st.divider()
        if st.button("Logout", use_container_width=True):
            st.session_state.clear()
            st.rerun()

    subpage = st.session_state.get("subpage","dashboard_home")

    if subpage== "dashboard_home": show_home(user)
    elif subpage== "assess": show_assess(user)
    elif subpage== "url": show_url(user)
    elif subpage== "sms": show_sms(user)
    elif subpage == "email":show_email(user)

# Home 
def show_home(user):
    col2, col1 = st.columns([5, 5]) 
        
    with col2:
        st.title("PhishGuard 🛡️")

    st.caption(f"Phishing Susceptibility Detection System  ·  {datetime.now().strftime('%A, %d %B %Y')}")
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    def metric(col, val, lbl, color):
        col.markdown(f"""
        <div class="metric-box">
          <div class="metric-val" style="color:{color}">{val}</div>
          <div class="metric-lbl">{lbl}</div>
        </div>""", unsafe_allow_html=True)

    metric(c1, "4","Detection Modules", "#388bfd")
    metric(c2,"ML","Powered Engine",  "#3fb950")
    metric(c3, "NLP","Text Analysis", "#9b6c70")
    metric(c4, "🔐",  "Secure & Local", "#8b949e")
    st.divider()
    st.markdown("### Quick Start")
    q1, q2, q3, q4 = st.columns(4)
    def qcard(col, icon, title, desc, page):
        with col:
            st.markdown(f"""
            <div class="pg-card" style="text-align:center">
              <div style="font-size:2rem">{icon}</div>
              <div style="font-weight:700;margin:8px 0 4px">{title}</div>
              <div style="font-size:0.82rem;color:#8b949e">{desc}</div>
            </div>""", unsafe_allow_html=True)
            if st.button(f"Open {title}", key=f"qb_{page}", use_container_width=True):
                st.session_state["subpage"] = page; st.rerun()

    qcard(q1, "⚠️", "Risk Assessment", "Assess your personal susceptibility", "assess")
    qcard(q2, "🔗", "URL Checker", "Verify any suspicious URL",           "url")
    qcard(q3, "📱", "SMS Detector","Check an SMS for smishing",            "sms")
    qcard(q4, "📩", "Email Detector","Analyse emails for phishing",           "email")



#Susceptibility Assessment
def show_assess(user):
    st.title("User Susceptibility Assessment 👤")
    st.caption("Analyses your profile to determine phishing susceptibility level.")
    st.divider()

    model = load_model("user_best_model.pkl")
    scaler= load_model("user_scaler.pkl")
    feat_cols = load_model("user_feature_columns.pkl")

    if not model:
        st.error("User model not found. Please run `user_module.py` first.")
        return

    if st.button("Analyse My Profile", type="primary"):
        with st.spinner("Analysing your profile..."):

            HOVER_MAP = {"Never": 0, "Sometimes": 1, "Always": 2}
            PRIVACY_MAP = {"Low": 0, "Medium": 1, "High": 2}
            TECH_MAP = {"Beginner": 0, "Intermediate": 1, "Advanced": 2, "Expert": 3}
            REL_MAP = {"Low": 0, "Medium": 1, "High": 2}
            STRESS_MAP  = {"Low": 0, "Medium": 1, "High": 2}
            DEVICE_MAP= {"Desktop": 0, "Tablet": 1, "Mobile": 2}
            TRAIN_MAP = {"Never": 0, "Rarely": 1, "Monthly": 2, "Quarterly": 3, "Annually": 4}
            PHISH_EXP_M = {"Yes": 2, "Maybe": 1, "No": 0}
            INET_MAP = {"Daily": 3, "Weekly": 2, "Monthly": 1, "Seasonal": 0}
            GENDER_MAP  = {"Female": 1, "Male": 0, "Prefer not to say": 0}

            age             = user["age"]
            email_open_hour = user.get("email_open_hour", 9)
            cyber_tr= user.get("cybersecurity_training", 0)
            two_fa = user.get("two_factor_auth_enabled", 0)
            ver_att    = user.get("verification_attempt", 0)
            reported   = min(user.get("reported_suspicious_emails", 0), 5)
            prev_click= user.get("previous_phishing_clicks", 0)
            prev_vict = user.get("previous_victimization", 0)
            trust  = user.get("trust_propensity_score", 5)
            breach  = user.get("past_data_breach_exposure", 0)
            soc_eng = user.get("social_engineering_match", 0)
            hover_score = HOVER_MAP.get(user.get("link_hover_behavior", "Sometimes"), 1)
            privacy_score   = PRIVACY_MAP.get(user.get("privacy_setting_strictness", "Medium"), 1)

            phish_conf = int(user.get("phishing_confidence", 3))
            cogn_style= user.get("cognitive_style", "Analytical")
            train_freq_str  = user.get("training_frequency", "Rarely")
            agreeableness   = int(user.get("agreeableness_score", 5))
            neuroticism_val = int(user.get("neuroticism_score", 5))
            phish_exp_str= user.get("phishing_experience", "No")
            online_hours= int(user.get("online_activity_hours", 4))
            gender_str = user.get("gender", "Male")
            inet_freq_str = user.get("internet_usage_frequency", "Daily")

            def age_risk(a):
                if a <= 18:  return 3
                elif a <= 25: return 2
                elif a <= 55: return 1
                else: return 3

            age_risk_group = age_risk(age)
            off_hours_user = 1 if email_open_hour >= 22 or email_open_hour <= 6 else 0
            overconfidence_risk  = 1 if phish_conf >= 4 else 0
            intuitive_thinker  = 1 if cogn_style == "Intuitive" else 0
            training_freq_score  = TRAIN_MAP.get(train_freq_str, 1)
            training_gap= 1 if training_freq_score <= 1 else 0
            personality_risk = agreeableness * 0.2 + neuroticism_val * 0.15
            phishing_exp_score = PHISH_EXP_M.get(phish_exp_str, 0)
            high_online_activity = 1 if online_hours > 8 else 0
            gender_risk= GENDER_MAP.get(gender_str, 0)
            internet_freq_score  = INET_MAP.get(inet_freq_str, 2)

            security_score = (
                cyber_tr * 2 + two_fa * 2 + hover_score * 2 +
                ver_att * 2 + reported + privacy_score
            )
            vulnerability_score = (
                prev_click * 2 + prev_vict * 3 + trust * 0.5 + breach * 2 +
                (1 - cyber_tr) * 2 + (1 - two_fa) * 2 +
                age_risk_group * 1.2 + off_hours_user + soc_eng * 2 +
                overconfidence_risk * 2 + intuitive_thinker * 1.5 +
                training_gap * 2 + personality_risk + gender_risk * 0.5 +
                high_online_activity + phishing_exp_score * 0.5
            )

            base = {
                "age": age,
                "cybersecurity_training": cyber_tr,
                "two_factor_auth_enabled":   two_fa,
                "verification_attempt": ver_att,
                "reported_suspicious_emails":user.get("reported_suspicious_emails", 0),
                "previous_phishing_clicks":  prev_click,
                "previous_victimization": prev_vict,
                "trust_propensity_score":    trust,
                "past_data_breach_exposure": breach,
                "daily_internet_usage_hours":user.get("daily_internet_usage_hours", 8),
                "social_media_presence":   user.get("social_media_presence", 5),
                "annual_income_ngn":   user.get("annual_income_ngn", 500000),
                "household_size":     user.get("household_size", 3),
                "email_volume_per_day":      user.get("email_volume_per_day", 30),
                "avg_email_response_time_seconds": user.get("avg_email_response_time_seconds", 120),
                "social_engineering_match": soc_eng,
                "technical_proficiency":    TECH_MAP.get(user.get("technical_proficiency", "Intermediate"), 1),
                "email_relevance_to_user":  REL_MAP.get(user.get("email_relevance_to_user", "Medium"), 1),
                "workload_stress_level":    STRESS_MAP.get(user.get("workload_stress_level", "Medium"), 1),
                "primary_device": DEVICE_MAP.get(user.get("primary_device", "Desktop"), 0),
                "age_risk_group": age_risk_group,
                "off_hours_user":off_hours_user,
                "hover_score": hover_score,
                "privacy_score":   privacy_score,
                "security_score":  security_score,
                "vulnerability_score":  vulnerability_score,
                "fast_responder": 1 if user.get("avg_email_response_time_seconds", 120) < 60 else 0,
                "notification_fatigue": 1 if user.get("email_volume_per_day", 30) > 100 else 0,
                "low_income_risk":   1 if user.get("annual_income_ngn", 500000) < 30000 else 0,
                "isolated_user":  1 if user.get("household_size", 3) == 1 else 0,
                "email_open_hour":      email_open_hour,
                "phishing_confidence":  phish_conf,
                "overconfidence_risk":  overconfidence_risk,
                "intuitive_thinker":    intuitive_thinker,
                "training_freq_score":  training_freq_score,
                "training_gap":         training_gap,
                "agreeableness_score":  agreeableness,
                "neuroticism_score":    neuroticism_val,
                "personality_risk":     personality_risk,
                "phishing_exp_score":   phishing_exp_score,
                "online_activity_hours":online_hours,
                "high_online_activity": high_online_activity,
                "gender_risk":          gender_risk,
                "internet_freq_score":  internet_freq_score,
            }

            for cat in ["Bachelor", "HND / Diploma", "High School", "Master", "Other", "PhD"]:
                base[f"edu_{cat}"] = 1 if user.get("education_level", "Bachelor") == cat else 0
            for col in (feat_cols or []):
                if col.startswith("job_") or col.startswith("dept_"):
                    base.setdefault(col, 0)
            base[f"job_{user.get('job_role', 'Other').strip()}"] = 1
            base[f"dept_{user.get('department', 'Other').strip()}"] = 1

            row    = {col: base.get(col, 0) for col in (feat_cols or list(base.keys()))}
            df_row = pd.DataFrame([row])

            SCALE_U = [c for c in [
                "age", "avg_email_response_time_seconds", "reported_suspicious_emails",
                "trust_propensity_score", "daily_internet_usage_hours", "social_media_presence",
                "annual_income_ngn", "household_size", "email_volume_per_day",
                "security_score", "vulnerability_score", "email_open_hour",
                "agreeableness_score", "neuroticism_score", "online_activity_hours",
                "phishing_confidence", "personality_risk", "training_freq_score",
                "internet_freq_score"
            ] if c in df_row.columns]

            df_row[SCALE_U] = scaler.transform(df_row[SCALE_U])
            proba = model.predict_proba(df_row)[0]
            pred= model.predict(df_row)[0]
            label = USER_LABELS[pred]

        render_verdict(label, proba, USER_LABELS)
        st.divider()

        st.markdown("#### Recommendations")
        tips = []
        if pred == 2:
            tips = [
                ("Enable two-factor authentication immediately.", True),
                ("Enrol in a cybersecurity awareness training course.", True),
                ("Never click links in unsolicited messages.", True),
                ("Always hover over links to preview the destination URL.", True),
                ("Report all suspicious emails to your IT or security team.", True),
            ]
            if overconfidence_risk:
                tips.append(("Research shows confident users are MORE likely to be phished — stay cautious even when something looks familiar.", True))
            if training_gap:
                tips.append(("You rarely receive cybersecurity training. Online courses are the most effective format per research.", True))
            if intuitive_thinker:
                tips.append(("You rely on gut instinct. Phishing attacks exploit this — slow down and analyse before clicking.", True))
        elif pred == 1:
            tips = [
                ("Consider enabling two-factor authentication.", True),
                ("Be cautious of unsolicited emails requesting sensitive info.", True),
                ("Verify sender addresses carefully before responding.", False),
            ]
            if overconfidence_risk:
                tips.append(("Overconfidence is a key phishing risk factor. Challenge your first impression of every unexpected message.", True))
            if training_gap:
                tips.append(("Increase your cybersecurity training frequency — even monthly reading of security tips helps.", True))
        else:
            tips = [
                ("Excellent security posture! Keep up your vigilant habits.", False),
                ("Continue reporting suspicious communications.", False),
                ("Stay updated on the latest phishing techniques.", False),
            ]
            if overconfidence_risk:
                tips.append(("Tip: Even security-aware users fall for sophisticated attacks. Never let confidence lower your guard.", False))

        for tip, risk in tips:
            icon = "⚠️" if risk else "✅"
            st.markdown(f"{icon}  {tip}")

        st.divider()
        st.markdown("#### Your Profile Summary")
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            st.markdown(f"""<div class="metric-box">
            <div class="metric-val" style="color:{'#f85149' if security_score<6 else '#3fb950'}">{security_score}</div>
            <div class="metric-lbl">Security Score</div></div>""", unsafe_allow_html=True)
        with p2:
            st.markdown(f"""<div class="metric-box">
            <div class="metric-val" style="color:{'#f85149' if vulnerability_score>8 else '#3fb950'}">{vulnerability_score:.1f}</div>
            <div class="metric-lbl">Vulnerability Score</div></div>""", unsafe_allow_html=True)
        with p3:
            conf_label = {1:"Very Low",2:"Low",3:"Neutral",4:"High ⚠️",5:"Very High ⚠️"}.get(phish_conf, "N/A")
            conf_color = "#f85149" if phish_conf >= 4 else "#3fb950"
            st.markdown(f"""<div class="metric-box">
            <div class="metric-val" style="font-size:1.2rem;color:{conf_color}">{conf_label}</div>
            <div class="metric-lbl">Confidence Level</div></div>""", unsafe_allow_html=True)
        with p4:
            style_color = "#f85149" if cogn_style == "Intuitive" else "#3fb950"
            st.markdown(f"""<div class="metric-box">
            <div class="metric-val" style="font-size:1.1rem;color:{style_color}">{cogn_style}</div>
            <div class="metric-lbl">Cognitive Style</div></div>""", unsafe_allow_html=True)
# URL Checker
def show_url(user):
    st.title("URL Safety Checker 🔗")
    st.caption("Classifies URLs as Benign, Phishing, Defacement, or Malware.")
    st.divider()

    model= load_model("url_best_model.pkl")
    scaler = load_model("url_scaler.pkl")
    feat_cols = load_model("url_feature_columns.pkl")
    if not model:
        st.error("URL model not found. Run `pickle_exporter.py` first."); return

    url = st.text_input("Paste URL to analyse 🔗 ", placeholder="https://example.com/login")
    if st.button("Analyse URL", type="primary"):
        if not url: st.error("Please enter a URL."); return
        if is_trusted(url):
            st.markdown("""
            <div class="verdict-safe" style="padding:22px 26px;">
              <div style="font-size:1.5rem">✅  <strong>Trusted Domain</strong></div>
              <div style="margin-top:8px;font-size:0.95rem;">
                <strong>https://www.microsoft.com</strong> and similar well-known domains are
                on our trusted-domain list. No phishing signals detected.
              </div>
            </div>""".replace("https://www.microsoft.com", url), unsafe_allow_html=True)
            st.info("Note: Even trusted domains can host malicious pages. Always verify the full URL path.")
            return
        with st.spinner("Analysing URL..."):
            from urllib.parse import urlparse
            has_https = int(url.startswith("https://"))
            url_len = len(url)
            url_ent = round(shannon_entropy(url), 4)
            susp_tld = int(any(url.lower().endswith("."+t) for t in SUSP_TLDS))
            ip_in_url = int(bool(re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', url)))
            trusted= is_trusted(url)
            parsed_tmp  = urlparse(url if "://" in url else "http://"+url)
            reg_domain = get_registered_domain(url)
            brand_hit  = int(not trusted and any(b in url.lower() for b in PHISH_BRANDS))
            kw_hit = int(any(k in url.lower() for k in PHISH_KWS))
            digits= sum(c.isdigit() for c in url)
            letters = sum(c.isalpha() for c in url)
            parsed = urlparse(url if "://" in url else "http://"+url)
            domain = parsed.netloc or parsed.path.split("/")[0]
            path= parsed.path
            subd_cnt  = max(0, len(domain.split("."))-2)
            path_depth= len([p for p in path.split("/") if p])
            tokens= [t for t in re.split(r'[.\-_/]', url) if t]
            tok_cnt = len(tokens)
            avg_tok = float(np.mean([len(t) for t in tokens])) if tokens else 0.0
            tot= len(url) or 1
            consonants= sum(1 for c in url.lower() if c in "bcdfghjklmnpqrstvwxyz")
            vowels    = sum(1 for c in url.lower() if c in "aeiou")
            phish_kw_cnt = sum(1 for k in PHISH_KWS if k in url.lower())
            phish_enc    = int("%" in url)
            phish_redir  = int("redirect" in url.lower() or "redir" in url.lower())
            phish_brand_sub = int(brand_hit and subd_cnt > 0)
            phish_brand_path= int(brand_hit and len(path) > 1)
            composite_phish  = (brand_hit*2 + phish_brand_sub*3 + phish_brand_path*2 +
                                 susp_tld*2 + phish_redir*1 + phish_kw_cnt*1 + phish_enc*2)
            url_complexity   = url_len/100 + tok_cnt*0.5 + subd_cnt*1 + path_depth*0.5
            susp_chars       = sum(url.count(c) for c in "@?-=#%+$!*,")

            base = {
                "https": has_https, "url_len": url_len, "digits": digits, "letters": letters,
                "@": url.count("@"), "?": url.count("?"), "-": url.count("-"),
                "=": url.count("="), "#": url.count("#"), "%": url.count("%"),
                "+": url.count("+"), "$": url.count("$"), "!": url.count("!"),
                "*": url.count("*"), ",": url.count(","),
                "adv_domain_ngram_entropy": url_ent, "adv_path_entropy": url_ent,
                "adv_consonant_ratio": consonants/tot, "adv_vowel_ratio": vowels/tot,
                "adv_digit_ratio": digits/tot,
                "adv_avg_subdomain_len": len(domain)/max(subd_cnt,1),
                "adv_token_count": tok_cnt, "adv_avg_token_length": avg_tok,
                "adv_subdomain_count": subd_cnt,
                "phish_has_brand": brand_hit, "phish_brand_in_subdomain": phish_brand_sub,
                "phish_brand_in_path": phish_brand_path, "phish_suspicious_tld": susp_tld,
                "phish_has_redirect": phish_redir, "phish_keyword_count": phish_kw_cnt,
                "phish_encoded_chars": phish_enc, "phish_hyphen_count": url.count("-"),
                "phish_digit_count": digits, "phish_param_count": url.count("="),
                "enh_urgency_count": kw_hit, "enh_security_count": 0,
                "enh_brand_count": brand_hit, "enh_subdomain_count": subd_cnt,
                "enh_brand_hijack": phish_brand_sub,
                "defac_has_hacked_terms": 0, "defac_has_suspicious_ext": 0,
                "defac_is_deep_path": int(path_depth>4),
                "defac_is_gov_edu": int(".gov" in url or ".edu" in url),
                "defac_has_index_php": int("index.php" in url.lower()),
                "defac_path_depth": path_depth, "defac_path_underscores": url.count("_"),
                "composite_phish_score": composite_phish, "composite_malware_score": 0,
                "url_complexity": url_complexity, "entropy_risk": url_ent,
                "no_https_risk": 1-has_https, "suspicious_chars": susp_chars,
                "web_forms_count": 0, "web_password_fields": 0,
            }
            row    = {col: base.get(col,0) for col in feat_cols}
            df_row = pd.DataFrame([row])
            SCALE_URL = [c for c in ["url_len","digits","letters","adv_domain_ngram_entropy",
                                      "adv_path_entropy","adv_consonant_ratio","adv_vowel_ratio",
                                      "adv_digit_ratio","adv_avg_subdomain_len","adv_token_count",
                                      "adv_avg_token_length","adv_subdomain_count",
                                      "composite_phish_score","composite_malware_score",
                                      "url_complexity","entropy_risk","suspicious_chars",
                                      "phish_hyphen_count","phish_digit_count","phish_keyword_count",
                                      "phish_param_count","enh_urgency_count","enh_security_count",
                                      "enh_brand_count","enh_subdomain_count","defac_path_depth",
                                      "defac_path_underscores","web_forms_count","web_password_fields"]
                          if c in df_row.columns]
            df_row[SCALE_URL] = scaler.transform(df_row[SCALE_URL])
            proba  = model.predict_proba(df_row)[0]
            pred   = model.predict(df_row)[0]
            label  = URL_LABELS.get(pred, "Unknown")

        render_verdict(label, proba, URL_LABELS)
        st.divider()
        signals = [
            {"text": "HTTPS not used", "risk": not has_https},
            {"text": f"Suspicious TLD detected", "risk": bool(susp_tld)},
            {"text": f"IP address in URL", "risk": bool(ip_in_url)},
            {"text": f"Known brand name in URL (possible impersonation)", "risk": bool(brand_hit)},
            {"text": f"Phishing keywords detected ({phish_kw_cnt})", "risk": kw_hit > 0},
            {"text": f"URL entropy: {url_ent:.2f} (high = suspicious)", "risk": url_ent > 3.5},
        ]
        render_signals(signals)

# -----------------------------------------------------------------------
# SMS structured features -- MUST mirror extract_struct_features() in
# SMS_module.py exactly. The old version of this app only reconstructed
# 13 of the 31 columns the model was trained on; the other 18 (several of
# which were the model's most heavily-weighted features, e.g.
# adv_sender_risk_score, security_score, sender_type_encoded) silently
# defaulted to 0 -- which happened to be exactly the "Legitimate"
# fingerprint baked into the old (leaky) training data. That is why every
# real phishing SMS pasted into the app was scored "Low risk."
#
# The retrained model no longer uses any of those leaking columns -- every
# struct feature below is a deterministic function of the pasted text, so
# training and inference are now guaranteed to compute the same values.
# -----------------------------------------------------------------------
SMS_URGENCY_KWS   = ["urgent","immediately","alert","suspended","act now","expire","claim",
                     "asap","warning","last chance","hurry","final notice","attention"]
SMS_SENSITIVE_KWS = ["pin","otp","bvn","nin","password","account number","cvv","card number","one time password"]
SMS_PRIZE_KWS     = ["won","winner","prize","congratulations","reward","selected","lucky","jackpot"]
SMS_FINANCIAL_KWS = ["debit","charge","penalty","suspended","blocked","restrict","frozen","deactivat","closed","closure"]
SMS_DELIVERY_KWS  = ["parcel","delivery","courier","package","reschedule","held at","customs","shipment","dispatch"]
SMS_BRAND_KWS     = ["gtbank","zenith","access","uba","firstbank","kuda","opay","mtn","airtel","glo",
                     "cbn","inec","nimc","jamb","waec","dhl","paypal","amazon","microsoft","apple",
                     "fidelity","dstv","lasg"]

def extract_sms_struct_features(raw_text, url_risk_score, sms_is_short_url):
    t  = str(raw_text)
    tl = t.lower()

    digits        = sum(c.isdigit() for c in t)
    caps_chars    = sum(1 for c in t if c.isupper())
    special_chars = sum(1 for c in t if not c.isalnum() and not c.isspace())

    msg_digit_ratio = digits / max(len(t), 1)
    msg_cap_ratio   = caps_chars / max(len(t), 1)

    freq = {c: t.count(c)/len(t) for c in set(t)} if t else {}
    msg_entropy = -sum(p*math.log2(p) for p in freq.values()) if freq else 0.0

    contains_url = int(bool(re.search(r'https?://|www\.|bit\.ly|tinyurl', tl)))
    urgency_keyword_count   = sum(1 for k in SMS_URGENCY_KWS if k in tl)
    requests_sensitive_info = int(any(k in tl for k in SMS_SENSITIVE_KWS))
    prize_claim             = int(any(k in tl for k in SMS_PRIZE_KWS))
    financial_threat        = int(any(k in tl for k in SMS_FINANCIAL_KWS))
    fake_delivery_notification = int(any(k in tl for k in SMS_DELIVERY_KWS))
    callback_suspicious     = int(bool(re.search(r'\+?[\d]{10,13}', t)))
    impersonates_brand      = int(any(b in tl for b in SMS_BRAND_KWS))
    exclaim_count           = t.count('!')

    short_url_used = int(bool(sms_is_short_url))
    url_suspicious = int(url_risk_score > 3)
    high_urgency   = int(urgency_keyword_count >= 3)
    double_threat  = int(requests_sensitive_info == 1 and financial_threat == 1)

    sms_risk_score = (
        short_url_used            * 2 +
        url_suspicious             * 3 +
        urgency_keyword_count      * 0.5 +
        requests_sensitive_info    * 3 +
        prize_claim                * 2 +
        financial_threat           * 2 +
        callback_suspicious        * 2 +
        impersonates_brand         * 1 +
        fake_delivery_notification * 1.5
    )

    return {
        "msg_length": len(t),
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


# SMS Detector
def show_sms(user):
    st.title("SMS Detector 📱")
    st.caption("Detects phishing, spam, and malware links in SMS messages.")
    st.divider()

    model = load_model("sms_best_model.pkl")
    struct_scaler_ = load_model("sms_struct_scaler.pkl")
    url_scaler_  = load_model("sms_url_scaler.pkl")
    text_scaler_ = load_model("sms_text_scaler.pkl")
    char_scaler_ = load_model("sms_char_scaler.pkl")
    word_tfidf_  = load_model("sms_word_tfidf.pkl")
    char_tfidf_  = load_model("sms_char_tfidf.pkl")
    lsa_word_      = load_model("sms_lsa_word.pkl")
    lsa_char_      = load_model("sms_lsa_char.pkl")
    struct_cols    = load_model("sms_struct_columns.pkl")
    if not model:
        st.error("SMS model not found. Run `pickle_exporter.py` first."); return

    sms_text = st.text_area("Paste SMS message here 📱", height=150,
                             placeholder="GTBank: Your account has been suspended. Verify now: bit.ly/verify123")
    if st.button(" Analyse SMS", type="primary"):
        if not sms_text: st.error("Please paste an SMS message."); return
        with st.spinner("Analysing SMS..."):
            cleaned  = clean_sms_text(sms_text)
            uf = url_risk_features(sms_text, mode="sms")
            X_word   = word_tfidf_.transform([cleaned])
            X_char   = char_tfidf_.transform([cleaned])
            X_wl = lsa_word_.transform(X_word)
            X_cl = lsa_char_.transform(X_char)
            X_ws = text_scaler_.transform(X_wl)
            X_cs     = char_scaler_.transform(X_cl)
            url_keys = ["sms_has_url","sms_url_count","sms_is_short_url","sms_url_len",
                        "sms_url_entropy","sms_susp_tld","sms_ip_in_url","sms_brand_in_url",
                        "sms_kw_in_url","sms_url_risk_score","sms_url_is_apk",
                        "sms_url_hyphen_count","sms_url_digit_ratio","sms_url_subdomain_brand",
                        "sms_url_is_official"]
            url_vec  = np.array([[uf.get(k,0) for k in url_keys]])
            url_sc   = url_scaler_.transform(url_vec)
            struct_row = extract_sms_struct_features(
                sms_text, uf["sms_url_risk_score"], uf["sms_is_short_url"]
            )
            # kept for the signal-list UI below
            urgency_kw = struct_row["urgency_keyword_count"]
            req_sens   = struct_row["requests_sensitive_info"]
            prize      = struct_row["prize_claim"]
            fin_threat = struct_row["financial_threat"]
            callback   = struct_row["callback_suspicious"]
            short_url  = struct_row["short_url_used"]

            struct_vec = np.array([[struct_row.get(col,0) for col in (struct_cols or list(struct_row.keys()))]])
            struct_sc = struct_scaler_.transform(struct_vec)
            X_fused = np.hstack([struct_sc, url_sc, X_ws, X_cs])
            proba= model.predict_proba(X_fused)[0]
            pred   = model.predict(X_fused)[0]
            label = SMS_LABELS.get(pred,"Unknown")

        render_verdict(label, proba, SMS_LABELS)
        st.divider()
        signals = [
            {"text": f"Urgency keywords detected ({urgency_kw})", "risk": urgency_kw>=2},
            {"text": "Requesting sensitive info (PIN/OTP/BVN)", "risk": bool(req_sens)},
            {"text": "Prize/reward claim detected", "risk": bool(prize)},
            {"text": "Financial threat language", "risk": bool(fin_threat)},
            {"text": "Shortened/suspicious URL present", "risk": bool(short_url)},
            {"text": "IP address in URL", "risk": bool(uf["sms_ip_in_url"])},
            {"text": "Brand impersonation in URL", "risk": bool(uf["sms_brand_in_url"])},
        ]
        render_signals(signals)

# Email Detector 
# -----------------------------------------------------------------------
# Email structured features -- MUST mirror extract_email_struct_features()
# in email_module.py exactly, for the same reason as the SMS fix: training
# and inference have to compute identical values or the model sees
# out-of-distribution input. Only uses signals genuinely available here:
# subject/body text, sender email, and the 4 checkboxes the UI collects.
# -----------------------------------------------------------------------
EMAIL_URGENCY_KWS   = ["urgent","immediately","alert","suspended","act now","expire","verify",
                       "confirm","asap","warning","final notice","attention","limited time"]
EMAIL_SENSITIVE_KWS = ["password","pin","otp","ssn","credential","account number","cvv",
                       "card number","bank details","one time password","bvn",
                       "wire transfer","bank transfer","routing number","gift card codes"]
EMAIL_FEAR_KWS      = ["suspended","blocked","closed","terminate","legal action","penalty",
                       "compromised","unauthorized","unauthorised","account closure"]
EMAIL_REWARD_KWS    = ["won","winner","prize","congratulations","reward","free","claim now",
                       "selected","exclusive","cash back","gift card"]
EMAIL_RISKY_EXT_PATTERN = re.compile(
    r'\b[\w\-]+\.(exe|js|bat|sh|apk|scr|vbs|jar|cmd|msi|ps1|com|pif|hta)\b', re.IGNORECASE
)
EMAIL_MACRO_KWS = ["enable macro", "enable content", "enable editing", "run this file",
                   "install this update", "download and run", "open the attachment to",
                   "disable your antivirus", "grant permission to run"]
EMAIL_BRAND_DOMAIN_MAP = {
    "paypal": ["paypal.com"], "google": ["google.com","gmail.com"],
    "amazon": ["amazon.com","amazon.co.uk"], "microsoft": ["microsoft.com"],
    "apple": ["apple.com"], "netflix": ["netflix.com"], "facebook": ["facebook.com"],
    "linkedin": ["linkedin.com"], "yahoo": ["yahoo.com"], "outlook": ["outlook.com"],
    "gtbank": ["gtbank.com"], "uba": ["ubagroup.com"], "zenith": ["zenithbank.com"],
    "access": ["accessbankplc.com"], "firstbank": ["firstbanknigeria.com"],
    "mtn": ["mtn.ng"], "airtel": ["airtel.com.ng"], "dhl": ["dhl.com"],
}

def extract_email_struct_features(subject, body, sender_email, spf, dkim, dmarc, has_attachment):
    subject = str(subject); body = str(body); sender_email = str(sender_email)
    full_text = f"{subject} {body}"
    tl = full_text.lower()

    body_length = len(body)
    caps_chars = sum(1 for c in full_text if c.isupper())
    punct_chars = sum(1 for c in full_text if c in '.,;:!?"\'')
    tokens = full_text.split()
    token_count = len(tokens)
    avg_token_length = (sum(len(t) for t in tokens) / token_count) if token_count else 0.0

    freq = {c: body.count(c)/len(body) for c in set(body)} if body else {}
    body_entropy = -sum(p*math.log2(p) for p in freq.values()) if freq else 0.0
    punct_ratio  = punct_chars / max(len(full_text), 1)
    cap_ratio    = caps_chars  / max(len(full_text), 1)
    exclamation_count = full_text.count('!')

    urgency_keyword_count   = sum(1 for k in EMAIL_URGENCY_KWS if k in tl)
    requests_sensitive_info = int(any(k in tl for k in EMAIL_SENSITIVE_KWS))
    fear_inducing_language  = int(any(k in tl for k in EMAIL_FEAR_KWS))
    reward_language         = int(any(k in tl for k in EMAIL_REWARD_KWS))
    impersonates_known_brand= int(any(b in tl for b in PHISH_BRANDS))

    links_in_body = len(re.findall(r'https?://\S+|www\.\S+', body))
    risky_attachment_keyword = int(bool(EMAIL_RISKY_EXT_PATTERN.search(full_text)))
    macro_social_engineering = int(any(k in tl for k in EMAIL_MACRO_KWS))

    sender_domain = sender_email.split("@")[-1].lower() if "@" in sender_email else ""
    domain_mismatch = 0
    for brand, real_domains in EMAIL_BRAND_DOMAIN_MAP.items():
        if brand in tl:
            if not any(sender_domain == d or sender_domain.endswith("."+d) for d in real_domains):
                domain_mismatch = 1
                break

    spf = int(bool(spf)); dkim = int(bool(dkim)); dmarc = int(bool(dmarc))
    has_attachment = int(bool(has_attachment))
    auth_score  = spf + dkim + dmarc
    auth_failed = int(auth_score == 0)

    high_urgency   = int(urgency_keyword_count >= 3)
    very_high_links= int(links_in_body >= 7)
    double_threat  = int(requests_sensitive_info == 1 and fear_inducing_language == 1)

    email_risk_score = (
        auth_failed              * 2 +
        domain_mismatch          * 2 +
        fear_inducing_language   * 1 +
        requests_sensitive_info  * 2 +
        impersonates_known_brand * 2 +
        has_attachment           * 0.5 +
        risky_attachment_keyword * 3 +
        macro_social_engineering * 2.5 +
        high_urgency              * 1 +
        reward_language           * 1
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


def show_email(user):
    st.title("Email Phishing Detector 📧")
    st.caption("Detects phishing, spam, and malware in email messages.")
    st.divider()

    model= load_model("email_best_model.pkl")
    struct_scaler_ = load_model("email_struct_scaler.pkl")
    url_scaler_= load_model("email_url_scaler.pkl")
    text_scaler_ = load_model("email_text_scaler.pkl")
    char_scaler_ = load_model("email_char_scaler.pkl")
    word_tfidf_  = load_model("email_word_tfidf.pkl")
    char_tfidf_  = load_model("email_char_tfidf.pkl")
    lsa_word_  = load_model("email_lsa_word.pkl")
    lsa_char_ = load_model("email_lsa_char.pkl")
    struct_cols  = load_model("email_struct_columns.pkl")
    if not model:
        st.error("Email model not found. Run `pickle_exporter.py` first."); return

    c1, c2 = st.columns(2)
    with c1: sender  = st.text_input("Sender Email", placeholder="support@bank-ng.xyz")
    with c2: subject = st.text_input("Subject Line", placeholder="URGENT: Your account has been suspended")

    body = st.text_area("Email Body", height=180,
                         placeholder="Dear Customer, Your account has been suspended due to suspicious activity. Click here to verify...")
    st.markdown("**Email Authentication**")
    ac1, ac2, ac3, ac4 = st.columns(4)
    with ac1: spf =int(st.checkbox("SPF Passed (Approved Sender List)"))
    with ac2: dkim= int(st.checkbox("DKIM Passed (Digital Email Signature)"))
    with ac3: dmarc= int(st.checkbox("DMARC Passed (Verified Sender?)"))
    with ac4: attach= int(st.checkbox("Has Attachment (attachment can be photo or a document)"))

    if st.button("Analyse Email", type="primary"):
        if not body: st.error("Please paste the email body."); return
        with st.spinner("Analysing email..."):
            full_text  = f"{subject} {body}"
            cleaned = clean_email_text(full_text)
            uf = url_risk_features(body, mode="email")
            X_word= word_tfidf_.transform([cleaned])
            X_char= char_tfidf_.transform([cleaned])
            X_wl = lsa_word_.transform(X_word)
            X_cl = lsa_char_.transform(X_char)
            X_ws = text_scaler_.transform(X_wl)
            X_cs = char_scaler_.transform(X_cl)
            url_keys= ["email_url_count","email_has_http_url","email_has_https_url",
                          "email_has_short_url","email_max_url_len","email_avg_url_entropy",
                          "email_suspicious_tld_count","email_ip_url_count",
                          "email_url_brand_count","email_url_keyword_count","email_url_risk_score",
                          "email_url_is_official"]
            url_vec = np.array([[uf.get(k,0) for k in url_keys]])
            url_sc = url_scaler_.transform(url_vec)

            struct_row = extract_email_struct_features(
                subject, body, sender, spf, dkim, dmarc, attach
            )
            # kept for the signal-list UI below
            urgency_kw = struct_row["urgency_keyword_count"]
            req_sens   = struct_row["requests_sensitive_info"]
            fear_lang  = struct_row["fear_inducing_language"]
            brand_imp  = struct_row["impersonates_known_brand"]
            links_cnt  = struct_row["links_in_body"]
            domain_mis = struct_row["domain_mismatch"]
            auth_score = struct_row["auth_score"]
            auth_failed= struct_row["auth_failed"]

            struct_vec = np.array([[struct_row.get(col,0) for col in (struct_cols or list(struct_row.keys()))]])
            struct_sc = struct_scaler_.transform(struct_vec)
            X_fused= np.hstack([struct_sc, url_sc, X_ws, X_cs])
            proba= model.predict_proba(X_fused)[0]
            pred= model.predict(X_fused)[0]
            label= EMAIL_LABELS.get(pred,"Unknown")
        render_verdict(label, proba, EMAIL_LABELS)
        st.divider()
        signals = [
            {"text":"Authentication failed (SPF/DKIM/DMARC — explicit failure signal)", "risk": bool(auth_failed)},
            {"text":"Sender domain mismatch detected", "risk": bool(domain_mis)},
            {"text": "Fear-inducing language in email", "risk": bool(fear_lang)},


            {"text":"Requesting sensitive credentials/info", "risk": bool(req_sens)},

            {"text": "Known brand impersonation", "risk": bool(brand_imp)},
            
            {"text": "Suspicious attachment present", "risk": bool(attach)},
            {"text": f"High urgency keywords ({urgency_kw})", "risk": urgency_kw>=2},

            {"text": f"URL risk score: {uf['email_url_risk_score']:.1f}", "risk": uf["email_url_risk_score"]>3},
            {"text": f"{links_cnt} link(s) found in body", "risk": links_cnt>5},
        ]
        render_signals(signals)

# Router 
def main():
    if "page" not in st.session_state:
        st.session_state["page"] = "auth"
    if "subpage" not in st.session_state:
        st.session_state["subpage"] = "dashboard_home"

    if not os.path.exists(MODEL_DIR):
        st.error(f"Models folder '{MODEL_DIR}' not found. Run `pickle_exporter.py` first.")
        st.stop()

    if st.session_state["page"] == "auth":
        st.title("PhishGuard 🛡️ ")
        st.caption("Phishing Susceptibility Detection System")
        st.divider()
        tab1, tab2 = st.tabs(["Login  | ", " |  Create Account"])
        with tab1: page_login()
        with tab2: page_register()
    elif st.session_state["page"] == "dashboard":
        page_dashboard()

if __name__ == "__main__":
    main()
