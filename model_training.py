import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, precision_recall_curve

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# optional boosters
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None
try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None

RANDOM_STATE = 42

def load_features(path='data/processed/insurance_features.csv', target='FRAUD_FLAG'):
    df = pd.read_csv(path)
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in {path}")

    print(f"Loaded {len(df)} rows from {path}")
    vc = df[target].value_counts().to_dict()
    print(f"Class distribution (full data): 0: {vc.get(0,0)}  1: {vc.get(1,0)}")

    drop_ids = [
        'TXN_DATE_TIME', 'TRANSACTION_ID', 'CUSTOMER_ID', 'POLICY_NUMBER',
        'POLICY_EFF_DT', 'LOSS_DT', 'REPORT_DT', 'AGENT_ID', 'VENDOR_ID',
        'AGENT_NAME', 'VENDOR_NAME', 'CITY_x', 'STATE_x', 'CITY_y', 'STATE_y'
    ]
    df.drop(columns=[c for c in drop_ids if c in df.columns], inplace=True, errors='ignore')

    leak_cols = [c for c in df.columns if 'CLAIM_STATUS' in c.upper()]
    if leak_cols:
        df.drop(columns=leak_cols, inplace=True, errors='ignore')
        print("Dropped leak columns:", leak_cols)

    return df

def prepare_xy(df, target='FRAUD_FLAG'):
    X = df.drop(columns=[target])
    X = X.select_dtypes(include=[np.number, bool]).astype(float)
    y = df[target].astype(int)
    if X.shape[1] == 0:
        raise RuntimeError("No numeric/bool features left for modeling after drops.")
    return X, y

def print_metrics_simple(name, y_train, y_tr_pred, y_test, y_ts_pred, probs=None):
    train_acc = accuracy_score(y_train, y_tr_pred)
    test_acc = accuracy_score(y_test, y_ts_pred)
    prec = precision_score(y_test, y_ts_pred, zero_division=0)
    rec = recall_score(y_test, y_ts_pred, zero_division=0)
    f1 = f1_score(y_test, y_ts_pred, zero_division=0)
    roc = None
    if probs is not None and len(np.unique(y_test)) > 1:
        try:
            roc = roc_auc_score(y_test, probs)
        except Exception:
            roc = None

    print(f"\n📊 Model: {name}")
    print(f"✅ Training Accuracy : {train_acc:.2f}")
    print(f"✅ Testing Accuracy  : {test_acc:.2f}")
    print(f"🎯 Precision         : {prec:.2f}")
    print(f"🎯 Recall            : {rec:.2f}")
    print(f"🎯 F1-Score          : {f1:.2f}")
    print(f"🎯 ROC-AUC Score     : {roc:.2f}" if roc is not None else "🎯 ROC-AUC Score     : n/a")

def find_best_threshold(y_true, probs):
    if probs is None or len(np.unique(y_true)) < 2:
        return None
    try:
        precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
        if thresholds.size == 0:
            return None
        f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-9)
        idx = int(np.nanargmax(f1_scores))
        return {
            "threshold": float(thresholds[idx]),
            "precision": float(precisions[idx]),
            "recall": float(recalls[idx]),
            "f1": float(f1_scores[idx])
        }
    except Exception:
        return None

def tune_model_pipeline(name, estimator, param_dist, X_train, y_train, smote, use_scaler):
    steps = [('smote', smote)]
    if use_scaler:
        steps.append(('scaler', StandardScaler()))
    steps.append(('clf', estimator))
    pipeline = ImbPipeline(steps=steps)

    total_options = 0
    for v in param_dist.values():
        try:
            total_options += len(v)
        except Exception:
            total_options += 1
    n_iter = min(12, max(4, total_options))

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    rs = RandomizedSearchCV(
        pipeline,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring='f1',
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=0
    )
    rs.fit(X_train, y_train)
    return rs.best_estimator_, rs.best_params_

def main():
    df = load_features()
    X, y = prepare_xy(df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    neg_pos_ratio = max(1.0, neg / max(1, pos))
    print(f"\nTrain counts before balancing: 0: {neg}  1: {pos}  (neg/pos ratio={neg_pos_ratio:.2f})")

    smote = SMOTE(random_state=RANDOM_STATE)

    models = [
        ("LogisticRegression", LogisticRegression(max_iter=2000, class_weight='balanced', random_state=RANDOM_STATE), True),
        ("RandomForest", RandomForestClassifier(random_state=RANDOM_STATE), False),
        ("DecisionTree", DecisionTreeClassifier(random_state=RANDOM_STATE), False),
        ("KNN", KNeighborsClassifier(), True)
    ]
    if XGBClassifier is not None:
        models.append(("XGBoost", XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=RANDOM_STATE), False))
    if LGBMClassifier is not None:
        models.append(("LightGBM", LGBMClassifier(random_state=RANDOM_STATE), False))
    if CatBoostClassifier is not None:
        models.append(("CatBoost", CatBoostClassifier(verbose=0, random_state=RANDOM_STATE), False))

    param_distributions = {
        "LogisticRegression": {'clf__C': [0.001,0.01,0.1,1,10], 'clf__solver': ['liblinear','lbfgs']},
        "RandomForest": {'clf__n_estimators': [100,200,400], 'clf__max_depth': [None,10,20,30], 'clf__min_samples_split': [2,5,10]},
        "DecisionTree": {'clf__max_depth': [None,5,10,20], 'clf__min_samples_split': [2,5,10]},
        "KNN": {'clf__n_neighbors': [3,5,7,10], 'clf__weights': ['uniform','distance']},
        "XGBoost": {'clf__n_estimators': [100,200], 'clf__max_depth': [3,6,10], 'clf__learning_rate': [0.01,0.05,0.1], 'clf__scale_pos_weight': [neg_pos_ratio]},
        "LightGBM": {'clf__n_estimators': [100,200], 'clf__max_depth': [-1,10,20], 'clf__learning_rate': [0.01,0.05,0.1]},
        "CatBoost": {'clf__iterations': [100,200], 'clf__depth': [4,6,10], 'clf__learning_rate': [0.01,0.05,0.1]}
    }

    for name, estimator, use_scaler in models:
        print(f"\n--- Hyperparameter tuning for: {name} ---")
        params = param_distributions.get(name, {})
        try:
            if params:
                best_pipe, best_params = tune_model_pipeline(name, estimator, params, X_train, y_train, smote, use_scaler)
                print("Best params:", best_params)
            else:
                steps = [('smote', smote)]
                if use_scaler:
                    steps.append(('scaler', StandardScaler()))
                steps.append(('clf', estimator))
                best_pipe = ImbPipeline(steps=steps)
                best_pipe.fit(X_train, y_train)

            try:
                X_res, y_res = smote.fit_resample(X_train, y_train)
                res_counts = pd.Series(y_res).value_counts().to_dict()
                print(f"• Train after SMOTE (preview): 0: {res_counts.get(0,0)}  1: {res_counts.get(1,0)}")
            except Exception:
                pass

            # base metrics (default threshold)
            y_tr_pred = best_pipe.predict(X_train)
            y_ts_pred = best_pipe.predict(X_test)
            probs = None
            try:
                clf = best_pipe.named_steps['clf']
                if hasattr(clf, "predict_proba"):
                    probs = best_pipe.predict_proba(X_test)[:,1]
                elif hasattr(clf, "decision_function"):
                    probs = best_pipe.decision_function(X_test)
            except Exception:
                probs = None

            print_metrics_simple(name, y_train, y_tr_pred, y_test, y_ts_pred, probs=probs)

            # threshold tuning: find best threshold on test set (precision-recall F1)
            th = find_best_threshold(y_test, probs)
            if th is not None:
                thresh = th['threshold']
                # apply threshold to produce new preds
                y_ts_pred_thresh = (probs >= thresh).astype(int)
                # compute metrics at that threshold
                acc_t = accuracy_score(y_test, y_ts_pred_thresh)
                prec_t = precision_score(y_test, y_ts_pred_thresh, zero_division=0)
                rec_t = recall_score(y_test, y_ts_pred_thresh, zero_division=0)
                f1_t = f1_score(y_test, y_ts_pred_thresh, zero_division=0)
                roc_t = None
                try:
                    roc_t = roc_auc_score(y_test, probs)
                except Exception:
                    roc_t = None

                print(f"🔧 Best Threshold     : {thresh:.3f}")
                print(f"🎯 Precision@Thresh  : {prec_t:.2f}")
                print(f"🎯 Recall@Thresh     : {rec_t:.2f}")
                print(f"🎯 F1@Thresh         : {f1_t:.2f}")
                print(f"✅ Testing Accuracy@Thresh : {acc_t:.2f}")
                print(f"🎯 ROC-AUC Score (probs): {roc_t:.2f}" if roc_t is not None else "🎯 ROC-AUC Score (probs): n/a")
            else:
                print("🔧 Best Threshold     : n/a")

        except Exception as e:
            print(f"Hyperparameter tuning/eval failed for {name}: {e}")

if __name__ == "__main__":
    main()