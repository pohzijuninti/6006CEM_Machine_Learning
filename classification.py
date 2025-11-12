# 3.1 Data Analysis — Loan Approval (Classification)
# Logistic Regression vs Feed-Forward Neural Network (MLP)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)

# Load the dataset
df = pd.read_csv("loan_approval_dataset.csv")
print("FIRST 5 ROWS")
print(df.head())
print()

# Display dataset structure and data types
print(df.info())
print()

# Check for duplicated rows
print("Duplicated rows:", df.duplicated().sum())
print()

# Check for missing values
print("MISSING VALUES:")
print(df.isna().sum())
print()

# Show the total number of rows and columns
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")
print()

# Target column detection
def guess_target_column(frame: pd.DataFrame):
    candidates = [
        "loan_status", "Loan_Status", "loan_approved", "approved",
        "is_approved", "loan_status_int", "loan_status_binary",
        "status", "Label", "label"
    ]
    for c in candidates:
        if c in frame.columns:
            return c
    bin_cols = [c for c in frame.columns if frame[c].dropna().nunique() == 2]
    for c in bin_cols:
        name = c.lower()
        if ("status" in name) or ("approve" in name) or ("loan" in name):
            return c
    return bin_cols[0] if bin_cols else None

target_col = guess_target_column(df)
print(f"Detected Target Column: {target_col}\n" if target_col else
      "WARNING: No target column detected.\n")

if target_col:
    print("TARGET BALANCE")
    print(df[target_col].value_counts(dropna=False), "\n")
else:
    print("Please verify the target column. Columns:", list(df.columns))

# Categorical overview
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
if cat_cols:
    prefer = ["person_education", "loan_intent", "person_home_ownership"]
    to_show = [c for c in prefer if c in df.columns]
    for c in cat_cols:
        if c not in to_show and len(to_show) < 3:
            to_show.append(c)
    for c in to_show:
        print(f"UNIQUE VALUES — {c}")
        vals = df[c].unique()
        print(vals[:20] if len(vals) > 20 else vals, "\n")
else:
    print("No object-type categorical columns.\n")

# Numeric summary
numeric_summary_cols = df.select_dtypes(include=["float64", "int64", "float32", "int32"]).columns
if len(numeric_summary_cols) > 0:
    print("NUMERIC SUMMARY (rounded)")
    print(df[numeric_summary_cols].describe().round(2), "\n")
else:
    print("No numeric columns detected.\n")

# Quick visuals (class balance + stratified boxplots)
if target_col:
    sns.set_style("whitegrid")

    # Class balance
    plt.figure(figsize=(5, 4))
    ax = sns.countplot(x=target_col, data=df)
    for c in ax.containers:
        ax.bar_label(c, padding=3)
    plt.title("Loan Status Count")
    plt.xlabel(target_col)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

    # Income vs class
    if "person_income" in df.columns:
        plt.figure(figsize=(6, 4))
        sns.boxplot(x=target_col, y="person_income", data=df)
        plt.title("Applicant Income vs Loan Status")
        plt.tight_layout()
        plt.show()

    # Credit score vs class
    if "credit_score" in df.columns:
        plt.figure(figsize=(6, 4))
        sns.boxplot(x=target_col, y="credit_score", data=df)
        plt.title("Credit Score vs Loan Status")
        plt.tight_layout()
        plt.show()


# 3.2 EDA — Boxplots for all numeric columns shown earlier
for col in numeric_summary_cols:
    plt.figure(figsize=(4, 4))
    plt.boxplot(df[col].dropna(), vert=True, labels=[col])
    plt.title(f"Boxplot of {col}")
    plt.tight_layout()
    plt.show()


# 3.3 Data Processing
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# Outlier capping (IQR) for numeric columns (exclude the target)
def cap_outliers_iqr(s: pd.Series) -> pd.Series:
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return s.clip(lower=low, upper=high)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if target_col in num_cols:  # don't cap the target itself
    num_cols = [c for c in num_cols if c != target_col]

for col in num_cols:
    df[col] = cap_outliers_iqr(df[col])

print("Outliers capped for:", num_cols, "\n")

# Correlation-based feature pick (numeric-only, with temporary numeric target)
y = pd.factorize(df[target_col])[0]

df["_target_tmp_"] = y
num_only = df.select_dtypes(include=[np.number])

corr = num_only.corr()["_target_tmp_"].abs().sort_values(ascending=False)

threshold = 0.20
selected = corr[corr > threshold].index.tolist()
selected = [c for c in selected if c != "_target_tmp_"]  # remove helper target

# Fallback: if nothing clears threshold, keep top 10 numeric features
if len(selected) == 0:
    selected = [c for c in corr.index if c != "_target_tmp_"][:10]

print("Selected features by correlation (> 0.20 or top-10 fallback):")
print(selected, "\n")

# Build X, scale, split
X_selected = df[selected].copy()

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X_selected)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.30, shuffle=True, random_state=40, stratify=y
)

from imblearn.over_sampling import SMOTE
from sklearn.metrics import average_precision_score, precision_recall_curve

# Apply SMOTE only on the training data
sm = SMOTE(random_state=42, k_neighbors=5)
X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)

print("\nAfter SMOTE Oversampling:")
unique, counts = np.unique(y_train_sm, return_counts=True)
print(dict(zip(unique, counts)))

# Retrain Logistic Regression on SMOTE-balanced data
from sklearn.linear_model import LogisticRegression
lr_sm = LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear')
lr_sm.fit(X_train_sm, y_train_sm)

# Evaluate on test set
y_prob_lr_sm = lr_sm.predict_proba(X_test)[:, 1]
pr_auc_lr = average_precision_score(y_test, y_prob_lr_sm)
print(f"PR-AUC (Logistic Regression + SMOTE): {pr_auc_lr:.4f}")

# Plot PR curve
precision, recall, _ = precision_recall_curve(y_test, y_prob_lr_sm)
plt.figure(figsize=(6, 4))
plt.plot(recall, precision, color='purple')
plt.title('Precision-Recall Curve (LR + SMOTE)')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.tight_layout()
plt.show()

# Clean up helper col
df.drop(columns=["_target_tmp_"], inplace=True)

# Quick summary
print("QUICK SUMMARY")
print("Data processing complete.\n")
print("Dataset cleaned, outliers capped, and features selected.\n")

# Show class balance
vals, counts = np.unique(y, return_counts=True)
print("Class balance (0/1)")
print("(0 = loan not approved, 1 = loan approved):")
print(dict(zip(vals, counts)))
print()

# Show dataset shapes
print("Training and testing data shapes:")
print("Training (70%)")
print("Used to train the model")
print(f"X_train shape: {X_train.shape}")
print("1 is column")
print()

print("Testing (30%)")
print("Used to evaluate model performance")
print(f"X_test shape : {X_test.shape}")
print("1 is column")
print()

# Show which features were used
print("Features selected for model training:")
print(selected)
print("These are the most correlated numeric features with the loan approval target.\n")


# 3.4 Applied Machine Learning Algorithm

# Traditional ML: Logistic Regression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

logreg = LogisticRegression(max_iter=200, n_jobs=-1) if hasattr(LogisticRegression, "n_jobs") else LogisticRegression(max_iter=200)
logreg.fit(X_train, y_train) # Model trained here

y_pred_lr = logreg.predict(X_test) # Predict test data
acc_lr = accuracy_score(y_test, y_pred_lr)

# Use probabilities for ROC-AUC
y_prob_lr = logreg.predict_proba(X_test)[:, 1]

print("\nTRADITIONAL MODEL: Logistic Regression")
print(f"Accuracy: {acc_lr:.4f}")
print("\nClassification Report (Logistic Regression):")
print(classification_report(y_test, y_pred_lr, digits=4))
print("Confusion Matrix (Logistic Regression):")
print(confusion_matrix(y_test, y_pred_lr))

# Deep Learning: Feed-Forward Neural Network (Keras)
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# Build a simple MLP, works even if you selected 1 feature (shape (n,1))
mlp = models.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid")   # binary output
])


mlp.compile(optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"])

early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)


history = mlp.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=64,
    callbacks=[early_stop],
    verbose=0
)


# Predict probabilities then threshold at 0.5
y_prob_nn = mlp.predict(X_test, verbose=0).ravel()
y_pred_nn = (y_prob_nn >= 0.5).astype(int)

acc_nn  = accuracy_score(y_test, y_pred_nn)
auc_nn  = roc_auc_score(y_test, y_prob_nn)

print("\nDEEP LEARNING MODEL: Feed-Forward Neural Network")
print(f"Accuracy: {acc_nn:.4f}  |  ROC-AUC: {auc_nn:.4f}")
print("\nClassification Report (Neural Network):")
print(classification_report(y_test, y_pred_nn, digits=4))
print("Confusion Matrix (Neural Network):")
print(confusion_matrix(y_test, y_pred_nn))

# Side-by-side comparison (test set)
comparison = pd.DataFrame([
    {"Model": "Logistic Regression", "Accuracy": acc_lr, "ROC-AUC": roc_auc_score(y_test, y_prob_lr)},
    {"Model": "Neural Network (MLP)", "Accuracy": acc_nn, "ROC-AUC": auc_nn}
]).round(4)

print("\nMODEL COMPARISON (test set)")
print(comparison.to_string(index=False))


# 3.5 Model Tuning
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

print("\nMODEL TUNING")

# (A) Tune LogisticRegression
print("\n>> Tuning LogisticRegression with GridSearchCV...")
logreg = LogisticRegression(max_iter=1000)

# hyperparameter
param_grid_lr = {
    "C": [0.01, 0.1, 1.0, 10.0],
    "solver": ["liblinear", "lbfgs"],   # both support l2
    "class_weight": [None, "balanced"],
    "penalty": ["l2"],                  # keep simple/compatible
}


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_lr = GridSearchCV(
    estimator=logreg,
    param_grid=param_grid_lr,
    scoring="roc_auc",                  # good for imbalanced classes
    cv=cv,
    n_jobs=-1,
    verbose=0,
)

grid_lr.fit(X_train, y_train) # tuning starts here

best_lr = grid_lr.best_estimator_
print("Best LR hyperparameters:", grid_lr.best_params_)
print(f"Best CV ROC-AUC: {grid_lr.best_score_:.4f}")

# Evaluate tuned LR on the test set
y_pred_lr_tuned = best_lr.predict(X_test)
y_prob_lr_tuned = best_lr.predict_proba(X_test)[:, 1] if hasattr(best_lr, "predict_proba") else y_pred_lr_tuned

lr_metrics = {
    "Model": "LogReg (tuned)",
    "Accuracy": accuracy_score(y_test, y_pred_lr_tuned),
    "Precision": precision_score(y_test, y_pred_lr_tuned),
    "Recall": recall_score(y_test, y_pred_lr_tuned),
    "F1": f1_score(y_test, y_pred_lr_tuned),
    "ROC-AUC": roc_auc_score(y_test, y_prob_lr_tuned),
}
print("\nLogistic Regression — tuned (test set)")
print(pd.DataFrame([lr_metrics]).round(4).T.to_string(header=False))
print("\nConfusion Matrix (LR tuned):")
print(confusion_matrix(y_test, y_pred_lr_tuned))
print("\nClassification Report (LR tuned):")
print(classification_report(y_test, y_pred_lr_tuned, digits=4))

# (B) Tune a small MLP (Deep Learning)
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks, optimizers

    print("\n>> Tuning Neural Network (MLP) with a tiny manual search...")

    def build_mlp(input_dim, units=32, dropout=0.2, lr=1e-3): # learning rate 0.001, slowly but more accurate
        model = models.Sequential([
            layers.Input(shape=(input_dim,)),
            layers.Dense(units, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(units // 2, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ])
        model.compile(
            optimizer=optimizers.Adam(learning_rate=lr),
            loss="binary_crossentropy",
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
        )
        return model

    search_space = {
        "units": [16, 32],
        "dropout": [0.0, 0.3],
        "lr": [1e-3, 3e-4],
        "batch_size": [64],
        "epochs": [40],  # EarlyStopping will stop sooner if no improvement
    }

    best_nn = None
    best_val_auc = -np.inf
    best_cfg = None

    for units in search_space["units"]:
        for dropout in search_space["dropout"]:
            for lr in search_space["lr"]:
                model = build_mlp(X_train.shape[1], units=units, dropout=dropout, lr=lr)
                es = callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=4, restore_best_weights=True)
                hist = model.fit(
                    X_train, y_train,
                    validation_split=0.2,
                    epochs=search_space["epochs"][0],
                    batch_size=search_space["batch_size"][0],
                    verbose=0,
                    callbacks=[es],
                )
                val_auc = max(hist.history["val_auc"])
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    best_nn = model
                    best_cfg = {"units": units, "dropout": dropout, "lr": lr}

    # Evaluate tuned NN
    y_prob_nn = best_nn.predict(X_test, verbose=0).ravel()
    y_pred_nn = (y_prob_nn >= 0.5).astype(int)

    nn_metrics = {
        "Model": "MLP (tuned)",
        "Accuracy": accuracy_score(y_test, y_pred_nn),
        "Precision": precision_score(y_test, y_pred_nn),
        "Recall": recall_score(y_test, y_pred_nn),
        "F1": f1_score(y_test, y_pred_nn),
        "ROC-AUC": roc_auc_score(y_test, y_prob_nn),
    }

    print("\nBest NN hyperparameters:", best_cfg, f"| Best val AUC: {best_val_auc:.4f}")
    print("\nNeural Network — tuned (test set)")
    print(pd.DataFrame([nn_metrics]).round(4).T.to_string(header=False))

    print("\nConfusion Matrix (MLP tuned):")
    print(confusion_matrix(y_test, y_pred_nn))
    print("\nClassification Report (MLP tuned):")
    print(classification_report(y_test, y_pred_nn, digits=4))

    # Comparison table after tuning
    compare = pd.DataFrame([lr_metrics, nn_metrics]).round(4)
    print("\nMODEL COMPARISON AFTER TUNING (test set)")
    print(compare.to_string(index=False))

except ModuleNotFoundError:
    print("\n(TensorFlow not installed) Skipping NN hyperparameter tuning.")
    print("You can install it later and rerun the NN tuning section:\n  pip install tensorflow")


# Determine which model performs better
# You can change the metric to "Accuracy" or "ROC-AUC" depending on what you value most
metric = "ROC-AUC"  # or "Accuracy"

best_model = compare.loc[compare[metric].idxmax()]
print(f"\nBEST MODEL BASED ON {metric}: {best_model['Model']}")
print(f"{metric}: {best_model[metric]:.4f}")
