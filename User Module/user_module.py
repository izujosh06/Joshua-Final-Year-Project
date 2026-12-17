
import pandas as pd
import numpy as np
import pickle
import warnings
import os
warnings.filterwarnings("ignore")
from sklearn.pipeline  import Pipeline
from sklearn.preprocessing   import StandardScaler
from sklearn.ensemble   import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm  import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                     f1_score, confusion_matrix, 
                                     classification_report)

df = pd.read_csv(r"C:\Users\USER\Documents\josh project\User Module\user_database.csv")
print("processing....")

df.drop(columns=["user_id"], inplace=True)

df["department"] = df["department"].fillna("Unknown")

TEXT_COLS = [
    "education_level", "job_role", "department", "technical_proficiency",
    "link_hover_behavior", "primary_device", "workload_stress_level",
    "email_relevance_to_user", "privacy_setting_strictness",
    "gender", "cognitive_style", "training_frequency",
    "phishing_experience", "internet_usage_frequency",
    "susceptibility_label"
]
for col in TEXT_COLS:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip()

df["email_open_hour"] = df["time_of_day_email_opened"].astype(str).apply(
    lambda x: int(x.split(":")[0]) if ":" in str(x) else 9
)
df.drop(columns=["time_of_day_email_opened"], inplace=True)

def age_risk(age):
    if age <= 18: return 3   # very young
    elif age <= 25: return 2   # young adult 
    elif age <= 55: return 1   # working age
    else:  return 3   # elderly — also at higher risk

df["age_risk_group"]= df["age"].apply(age_risk)

df["off_hours_user"]= df["email_open_hour"].apply(lambda x: 1 if x >= 22 or x <= 6 else 0)


HOVER_MAP   = {"Never": 0, "Sometimes": 1, "Always": 2}
PRIVACY_MAP = {"Low": 0, "Medium": 1, "High": 2}
df["hover_score"]   = df["link_hover_behavior"].map(HOVER_MAP).fillna(0).astype(int)
df["privacy_score"] = df["privacy_setting_strictness"].map(PRIVACY_MAP).fillna(0).astype(int)

df["security_score"] = (
    df["cybersecurity_training"] * 2 +
    df["two_factor_auth_enabled"]  * 2 +
    df["hover_score"] * 2 +
    df["verification_attempt"] * 2 +
    df["reported_suspicious_emails"].apply(lambda x: min(x, 5)) * 1 +
    df["privacy_score"] * 1
)


df["overconfidence_risk"] = df["phishing_confidence"].apply(lambda x: 1 if int(x) >= 4 else 0)


df["intuitive_thinker"] = (df["cognitive_style"] == "Intuitive").astype(int)

TRAIN_MAP = {"Never": 0, "Rarely": 1, "Monthly": 2, "Quarterly": 3, "Annually": 4}
df["training_freq_score"] = df["training_frequency"].map(TRAIN_MAP).fillna(1).astype(int)
df["training_gap"]= (df["training_freq_score"] <= 1).astype(int)


df["personality_risk"] = (
    df["agreeableness_score"] * 0.2 +
    df["neuroticism_score"]   * 0.15
)


PHISH_EXP_MAP = {"Yes": 2, "Maybe": 1, "No": 0}
df["phishing_exp_score"]= df["phishing_experience"].map(PHISH_EXP_MAP).fillna(0).astype(int)

df["high_online_activity"]= (df["online_activity_hours"] > 8).astype(int)


GENDER_MAP = {"Female": 1, "Male": 0, "Prefer not to say": 0}
df["gender_risk"] = df["gender"].map(GENDER_MAP).fillna(0).astype(int)

INET_MAP = {"Daily": 3, "Weekly": 2, "Monthly": 1, "Seasonal": 0}
df["internet_freq_score"]= df["internet_usage_frequency"].map(INET_MAP).fillna(2).astype(int)

df["vulnerability_score"] = (
    df["previous_phishing_clicks"]    * 2   +
    df["previous_victimization"] * 3   +
    df["trust_propensity_score"]* 0.5 +
    df["past_data_breach_exposure"]   * 2   +
    (1 - df["cybersecurity_training"]) * 2  +
    (1 - df["two_factor_auth_enabled"]) * 2 +
    df["age_risk_group"]  * 1.2 +
    df["off_hours_user"] * 1   +
    df["social_engineering_match"]    * 2   +
    df["overconfidence_risk"] * 2   + 
    df["intuitive_thinker"] * 1.5 +  
    df["training_gap"] * 2   + 
    df["personality_risk"] * 1   +  
    df["gender_risk"] * 0.5 +  
    df["high_online_activity"] * 1+  
    df["phishing_exp_score"]   * 0.5)


df["fast_responder"]= (df["avg_email_response_time_seconds"] < 60).astype(int)
df["notification_fatigue"] = (df["email_volume_per_day"] > 100).astype(int)
df["low_income_risk"]= (df["annual_income_ngn"] < 30000).astype(int)
df["isolated_user"]= (df["household_size"] == 1).astype(int)

LABEL_MAP = {"High Risk": 2, "Medium Risk": 1, "Low Risk": 0}
df["susceptibility_label"]= df["susceptibility_label"].map(LABEL_MAP)

df["technical_proficiency"]   = df["technical_proficiency"].map(
    {"Beginner": 0, "Intermediate": 1, "Advanced": 2, "Expert": 3}).fillna(0).astype(int)
df["email_relevance_to_user"]= df["email_relevance_to_user"].map(
    {"Low": 0, "Medium": 1, "High": 2}).fillna(1).astype(int)
df["workload_stress_level"]= df["workload_stress_level"].map(
    {"Low": 0, "Medium": 1, "High": 2}).fillna(1).astype(int)
df["primary_device"]= df["primary_device"].map(
    {"Desktop": 0, "Tablet": 1, "Mobile": 2}).fillna(2).astype(int)

edu_dummies = pd.get_dummies(df["education_level"], prefix="edu")
df = pd.concat([df.drop(columns=["education_level"]), edu_dummies], axis=1)

TOP_ROLES = df["job_role"].value_counts().head(10).index.tolist()
df["job_role"] = df["job_role"].apply(lambda x: x if x in TOP_ROLES else "Other")
job_dummies = pd.get_dummies(df["job_role"], prefix="job")
df = pd.concat([df.drop(columns=["job_role"]), job_dummies], axis=1)

TOP_DEPTS = df["department"].value_counts().head(8).index.tolist()
df["department"] = df["department"].apply(lambda x: x if x in TOP_DEPTS else "Other")
dept_dummies = pd.get_dummies(df["department"], prefix="dept")
df = pd.concat([df.drop(columns=["department"]), dept_dummies], axis=1)


df.drop(columns=[
    "link_hover_behavior", "privacy_setting_strictness",
    "gender", "cognitive_style", "training_frequency",
    "phishing_experience", "internet_usage_frequency"
], inplace=True)

X = df.drop(columns=["susceptibility_label"])
y = df["susceptibility_label"]


SCALE_COLS = [c for c in [
    "age", "avg_email_response_time_seconds", "reported_suspicious_emails",
    "trust_propensity_score", "daily_internet_usage_hours", "social_media_presence",
    "annual_income_ngn", "household_size", "email_volume_per_day",
    "security_score", "vulnerability_score", "email_open_hour",
    "agreeableness_score", "neuroticism_score",
    "online_activity_hours", "phishing_confidence",
    "personality_risk", "training_freq_score", "internet_freq_score"] if c in X.columns]

scaler = StandardScaler()
X[SCALE_COLS] = scaler.fit_transform(X[SCALE_COLS])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

MODELS = {
    "Logistic Regression": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=1000, random_state=42))]),
    "Decision Tree": Pipeline([("s", StandardScaler()), ("m", DecisionTreeClassifier(max_depth=12, random_state=42))]),

    "Random Forest": Pipeline([("s", StandardScaler()), ("m", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))]),
    "Gradient Boosting": Pipeline([("s", StandardScaler()), ("m", GradientBoostingClassifier(n_estimators=150, random_state=42))]),
    "AdaBoost": Pipeline([("s", StandardScaler()), ("m", AdaBoostClassifier(n_estimators=150, random_state=42))]),

    "K-Nearest Neighbors":    Pipeline([("s", StandardScaler()), ("m", KNeighborsClassifier(n_neighbors=7, weights="distance"))]),
    "Support Vector Machine": Pipeline([("s", StandardScaler()), ("m", SVC(probability=True, random_state=42))]),
    "Naive Bayes": Pipeline([("s", StandardScaler()), ("m", GaussianNB())]),
}

results, trained = [], {}

for name, pipe in MODELS.items():
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    results.append({"model": name, "accuracy": round(acc*100, 2), "precision": round(prec*100, 2),
                    "recall": round(rec*100, 2), "f1_score": round(f1*100, 2)})
    trained[name] = pipe

df_res = pd.DataFrame(results).sort_values("f1_score", ascending=False)
print(f"\n{'Model':<25} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7}")
print("-" * 60)
for _, r in df_res.iterrows():
    print(f"{r['model']:<25} {r['accuracy']:>6.1f}% {r['precision']:>6.1f}% {r['recall']:>6.1f}% {r['f1_score']:>6.1f}%")

best_name = df_res.iloc[0]["model"]
best_pipe = trained[best_name]
best_row  = df_res.iloc[0]
print(f"\n Best: {best_name} | F1={best_row['f1_score']}%")
print(confusion_matrix(y_test, best_pipe.predict(X_test)))
print(classification_report(y_test, best_pipe.predict(X_test),
      target_names=["Low Risk", "Medium Risk", "High Risk"]))


#save models 
MODEL_DIR = "./models"
os.makedirs(MODEL_DIR, exist_ok=True)

pickle.dump(scaler, open(os.path.join(MODEL_DIR, "user_scaler.pkl"),            "wb"))
pickle.dump(best_pipe, open(os.path.join(MODEL_DIR, "user_best_model.pkl"),        "wb"))
feature_cols = list(X.columns)
pickle.dump(feature_cols,  open(os.path.join(MODEL_DIR, "user_feature_columns.pkl"),   "wb"))
df_res.to_csv(os.path.join(MODEL_DIR, "user_model_comparison.csv"), index=False)

print(f"\n Scaler, model and feature columns saved to {MODEL_DIR}/")
print(f" Total features: {len(feature_cols)}")
print(f" New PDF-derived features: overconfidence_risk, intuitive_thinker, training_gap,")
print(f"  personality_risk, phishing_exp_score, high_online_activity,")
print(f"gender_risk, internet_freq_score, agreeableness_score, neuroticism_score")
