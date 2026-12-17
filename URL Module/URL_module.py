
import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings("ignore")
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                       f1_score, confusion_matrix, classification_report)
from sklearn.inspection import permutation_importance



df = pd.read_csv(r"C:\Users\USER\Documents\josh project\URL Module\url_database.csv")
df = df.sample(15000, random_state=43)

# Droping rows with null label 
before = len(df)
df = df.dropna(subset=["label","type"])

# Drop columns that cause leakage 
DROP = ["url","domain","type","Date_inspection"]
df.drop(columns=DROP, inplace=True)

# Fill remaining nulls with 0
null_cols = df.columns[df.isnull().any()].tolist()
df[null_cols] = df[null_cols].fillna(0)

df["label"] = df["label"].astype(int)


# composite_phish_score combines top phishing-specific signals
df["composite_phish_score"] = (
    df["phish_has_brand"]          * 2 +
    df["phish_brand_in_subdomain"] * 3 +
    df["phish_brand_in_path"]      * 2 +
    df["phish_suspicious_tld"]     * 2 +
    df["phish_has_redirect"]       * 1 +
    df["phish_keyword_count"]      * 1 +
    df["phish_encoded_chars"]      * 2 +
    df["enh_urgency_count"]        * 2 +
    df["enh_brand_hijack"]         * 3
)

# composite_malware_score  defacement and malware signals
df["composite_malware_score"] = (
    df["defac_has_hacked_terms"]   * 3 +
    df["defac_has_suspicious_ext"] * 2 +
    df["defac_is_deep_path"]       * 1 +
    df["defac_is_gov_edu"]         * 1 +
    df["defac_has_index_php"]      * 1
)

# url_complexity how complex is this URL structure
df["url_complexity"] = (
    df["url_len"]                  / 100 +
    df["adv_token_count"]          * 0.5 +
    df["adv_subdomain_count"]      * 1 +
    df["defac_path_depth"]         * 0.5
)

# entropy_risk — high entropy domains/paths = randomly generated = suspicious
df["entropy_risk"] = (
    df["adv_domain_ngram_entropy"] +
    df["adv_path_entropy"]
) / 2

# no_https_risk
df["no_https_risk"] = (1 - df["https"]).astype(int)

# suspicious_chars — sum of suspicious character counts
df["suspicious_chars"] = df[["@","?","-","=","#","%","+","$","!","*",","]].sum(axis=1)


leaky = ["web_is_live","web_security_score"]
df.drop(columns=leaky, inplace=True)


# Checking for highly correlated features they add noise without information
# Remove features with correlation > 0.95 with another feature
X_temp = df.drop(columns=["label"])
corr_matrix = X_temp.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop_corr = [col for col in upper.columns if any(upper[col] > 0.95)]
if to_drop_corr:
    df.drop(columns=to_drop_corr, inplace=True)


X = df.drop(columns=["label"])
y = df["label"]

SCALE_COLS = ["url_len","digits","letters","adv_domain_ngram_entropy","adv_path_entropy",
              "adv_consonant_ratio","adv_vowel_ratio","adv_digit_ratio","adv_avg_subdomain_len",
              "adv_token_count","adv_avg_token_length","adv_subdomain_count",
              "composite_phish_score","composite_malware_score","url_complexity",
              "entropy_risk","suspicious_chars","phish_hyphen_count","phish_digit_count",
              "phish_keyword_count","phish_param_count","enh_urgency_count",
              "enh_security_count","enh_brand_count","enh_subdomain_count",
              "defac_path_depth","defac_path_underscores","web_forms_count",
              "web_password_fields"]
SCALE_COLS = [c for c in SCALE_COLS if c in X.columns]

scaler = StandardScaler()
X_scaled = X.copy()
X_scaled[SCALE_COLS] = scaler.fit_transform(X[SCALE_COLS])

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Cross-validation 
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Models with regularisation and depth limits to prevent overfitting
MODELS = {
    "Logistic Regression": Pipeline([
        ("s", StandardScaler()),
        ("m", LogisticRegression(
            C          = 0.1,        
            max_iter   = 1000,
            solver     = "lbfgs",
            random_state = 42
        ))
    ]),

    "Decision Tree": Pipeline([
        ("s", StandardScaler()),
        ("m", DecisionTreeClassifier(
            max_depth        = 6,    
            min_samples_split= 50,   
            min_samples_leaf = 20,   
            random_state     = 42
        ))
    ]),

    "Random Forest": Pipeline([
        ("s", StandardScaler()),
        ("m", RandomForestClassifier(
            n_estimators     = 100,
            max_depth        = 8,    
            min_samples_split= 30,
            min_samples_leaf = 15,
            max_features     = "sqrt", 
            random_state     = 42,
            n_jobs= -1
        ))
    ]),

    "Gradient Boosting": Pipeline([
        ("s", StandardScaler()),
        ("m", GradientBoostingClassifier(
            n_estimators= 100,
            learning_rate = 0.05, 
            max_depth        = 4,    
            min_samples_split= 30,
            min_samples_leaf = 15,
            subsample        = 0.8,  
            random_state     = 42
        ))
    ]),

    "AdaBoost": Pipeline([
        ("s", StandardScaler()),
        ("m", AdaBoostClassifier(
            n_estimators  = 80,
            learning_rate = 0.3,
            random_state  = 42
        ))
    ]),

    "K-Nearest Neighbors": Pipeline([
        ("s", StandardScaler()),
        ("m", KNeighborsClassifier(
            n_neighbors = 15,       
            weights     = "distance",
            metric      = "euclidean"
        ))
    ]),

    "Support Vector Machine": Pipeline([
        ("s", StandardScaler()),
        ("m", SVC(
            kernel      = "rbf",
            C           = 0.5,      
            gamma       = "scale",
            probability = True,
            random_state= 42
        ))
    ]),

    "Naive Bayes": Pipeline([
        ("s", StandardScaler()),
        ("m", GaussianNB(var_smoothing = 1e-8 ))]),}












results, trained = [], {}

for name, pipe in MODELS.items():
    print(f"   Training: {name}...")

    # Train on training set
    pipe.fit(X_train, y_train)

    # Predict on both train and test
    y_pred_train = pipe.predict(X_train)
    y_pred_test  = pipe.predict(X_test)

    # Metrics
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc  = accuracy_score(y_test,  y_pred_test)
    f1        = f1_score(y_test, y_pred_test, average="weighted", zero_division=0)
    prec      = precision_score(y_test, y_pred_test, average="weighted", zero_division=0)
    rec       = recall_score(y_test, y_pred_test, average="weighted", zero_division=0)

    # Overfitting gap
    gap = train_acc - test_acc
    overfit_flag = "OVERFIT" if gap > 0.05 else "OK"

    # Cross-validation score
    cv_scores = cross_val_score(pipe, X_scaled, y, cv=CV, scoring="accuracy", n_jobs=-1)
    cv_mean   = cv_scores.mean()
    cv_std    = cv_scores.std()

    results.append({
        "model":          name,
        "train_accuracy": round(train_acc * 100, 2),
        "test_accuracy":  round(test_acc  * 100, 2),
        "overfit_gap": round(gap * 100, 2),
        "overfit_status": overfit_flag,
        "cv_accuracy": round(cv_mean * 100, 2),
        "cv_std": round(cv_std  * 100, 2),
        "precision": round(prec * 100, 2),
        "recall":  round(rec  * 100, 2),
        "f1_score": round(f1   * 100, 2),
    })
    trained[name] = pipe


df_res = pd.DataFrame(results).sort_values("f1_score", ascending=False)

print(f"\n{'Model':<25} {'Train':>7} {'Test':>7} {'Gap':>6} {'CV':>7} {'F1':>7} {'Status'}")
print("-" * 75)
for _, r in df_res.iterrows():
    print(f"{r['model']:<25} {r['train_accuracy']:>6.1f}% {r['test_accuracy']:>6.1f}% "
          f"{r['overfit_gap']:>5.1f}% {r['cv_accuracy']:>6.1f}% {r['f1_score']:>6.1f}%  {r['overfit_status']}")

# Pick best model
valid_models = df_res[
    (df_res["test_accuracy"] >= 80) &
    (df_res["test_accuracy"] <= 98) &
    (df_res["overfit_gap"] <= 5)
]

if len(valid_models) > 0:
    best_row  = valid_models.iloc[0]
else:
    best_row  = df_res.iloc[0]
    print(f"\n No model perfectly in 80-95% range — selecting best available")

best_name = best_row["model"]
best_pipe = trained[best_name]

print(f"\nSELECTED MODEL: {best_name}")
print(f" Train Accuracy : {best_row['train_accuracy']}%")
print(f" Test Accuracy : {best_row['test_accuracy']}%")
print(f" Overfit Gap : {best_row['overfit_gap']}% {best_row['overfit_status']}")
print(f" CV Accuracy: {best_row['cv_accuracy']}% ± {best_row['cv_std']}%")
print(f"F1 Score  : {best_row['f1_score']}%")

# Full classification report
y_pred_best = best_pipe.predict(X_test)
print(f"\nClassification Report — {best_name}:")
print(classification_report(
    y_test, y_pred_best,
    target_names=["Benign","Phishing","Defacement","Malware"]
))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_best)
print(f"Confusion Matrix:")
for i, row in enumerate(cm):
    print(f"  Actual {['Benign','Phishing','Defacem','Malware'][i]:<9}: {row}")



#  Save models 
#MODEL_DIR = "./models"
#os.makedirs(MODEL_DIR, exist_ok=True)
#
#pickle.dump(scaler,    open(os.path.join(MODEL_DIR, "url_scaler.pkl"),            "wb"))
#pickle.dump(best_pipe, open(os.path.join(MODEL_DIR, "url_best_model.pkl"),        "wb"))
#feature_cols = list(X.columns)
#pickle.dump(feature_cols, open(os.path.join(MODEL_DIR, "url_feature_columns.pkl"), "wb"))
#df_res.to_csv(os.path.join(MODEL_DIR, "url_model_comparison.csv"), index=False)
#print(f"\n✓ Scaler, model and feature columns saved to {MODEL_DIR}/")
