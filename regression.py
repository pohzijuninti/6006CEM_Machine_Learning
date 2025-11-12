# 2.1 Data Analysis - (Regression)
# Linear Regression vs MLP (Keras)

# Importing all the required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)

# Load the dataset
df = pd.read_csv('housing.csv')
df.head()

# Display dataset structure and data types
df.info()
print()

# Check for duplicated rows
print('Duplicated value:', df.duplicated().sum())
print()

# Check for missing values in each column
print('MISSING VALUE')
print(df.isna().sum())
print()

# Show basic statistical summary of numerical columns
print("BASIC STATISTICAL SUMMARY")
print(df.describe().round(3))
print()

# Show the total number of rows and columns
rows, cols = df.shape
print(f"Rows: {rows}")
print(f"Columns: {cols}")
print()

# 2.2 EDA
# Plot count of houses for each ocean proximity category
plt.figure(figsize=(8,5))
ax = sns.countplot(x='ocean_proximity', data=df, palette='cool')
plt.title('Count of Houses by Ocean Proximity', fontsize=15)
plt.xlabel('Ocean Proximity', fontsize=13)
plt.ylabel('Count', fontsize=13)

# Display count labels on each bar
for container in ax.containers:
    ax.bar_label(container, fmt='%d', label_type='edge', fontsize=11, padding=3)
plt.show()

# Display number of houses by category
print(df['ocean_proximity'].value_counts())
print()

# Create a box plot showing house value distribution by ocean proximity
plt.figure(figsize=(10,6))
sns.boxplot(x='ocean_proximity', y='median_house_value', data=df, palette='coolwarm')
plt.title('Median House Value vs Ocean Proximity', fontsize=15)
plt.xlabel('Ocean Proximity', fontsize=13)
plt.ylabel('Median House Value', fontsize=13)
plt.show()


# 2.3 Data Preprocessing
# Creating a backup file
df_bk = df.copy()

# Fill in missing bedrooms with median
df['total_bedrooms'].fillna(df['total_bedrooms'].median(), inplace=True)

# Check categories before encoding
print("\nUnique values in 'ocean_proximity' BEFORE encoding:")
print(df_bk['ocean_proximity'].unique())
print(df_bk['ocean_proximity'].value_counts(), "\n")

# Convert text column into numbers using one-hot encoding
df = pd.get_dummies(df, columns=['ocean_proximity'], drop_first=True)

# Show dummy columns created
print("Dummy columns created for 'ocean_proximity':")
print([c for c in df.columns if c.startswith('ocean_proximity_')])
print()

# Split features (X) and target (y)
X = df.drop('median_house_value', axis=1)
y = df['median_house_value']

# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)

# Scale features using MinMaxScaler
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
X_test  = pd.DataFrame(scaler.transform(X_test),     columns=X.columns, index=X_test.index)

# Check that missing values are filled
print("\nMissing values after processing:")
print(df.isna().sum())

# Check shape of training and testing data
print("\nShape of training data:", X_train.shape)
print("Shape of testing data:", X_test.shape)

# Check scaling worked (should be between 0 and 1)
print("\nScaled feature range in X_train:",
      X_train.min().min(), "to", X_train.max().max())

# Preview first few rows of processed data
print("\nAfter scaling, first 5 rows of X_train:")
print(X_train.head())


# 2.4 Applied Machine Learning Algorithms
# We will compare:
# - Traditional ML: Linear Regression
# - Deep Learning: MLP (Feedforward Neural Network)

from sklearn.linear_model import LinearRegression
from sklearn import metrics

# Helper metrics

# measures how far your predictions (y_pred) are from the actual values
# (y_true) — on average
def rmse(y_true, y_pred):
    return np.sqrt(metrics.mean_squared_error(y_true, y_pred))

# expresses prediction error as a percentage of the actual value
def mape(y_true, y_pred):
    # avoid division by zero
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    return np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-9, None))) * 100

def rmsle(y_true, y_pred):
    # standard definition using log1p
    return np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true))**2))

def adjusted_r2(r2, n, p):
    # n = number of samples, p = number of features
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)

# ----- Traditional Model: Linear Regression -----
model_lr = LinearRegression()
model_lr.fit(X_train, y_train)
y_pred_lr = model_lr.predict(X_test)

# ----- Deep Learning Model: MLP (Keras) -----
# If TensorFlow is not installed, install it via: pip install tensorflow
import tensorflow as tf
from tensorflow.keras import layers, callbacks, optimizers, Sequential

# Fix seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def build_mlp(input_dim: int) -> tf.keras.Model:
    model = Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)  # regression output
    ])
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss='mse',
        metrics=['mae','mse']
    )
    return model

model_mlp = build_mlp(X_train.shape[1])

early_stop = callbacks.EarlyStopping(
    monitor='val_loss', patience=15, restore_best_weights=True
)
reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss', factor=0.5, patience=5
)

history = model_mlp.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=150,
    batch_size=32,
    callbacks=[early_stop, reduce_lr],
    verbose=0  # change to 1 if you want to see training logs
)

# Predict with MLP
y_pred_mlp = model_mlp.predict(X_test).ravel()

# Collect results
n = len(y_test)
p = X_test.shape[1]

def row_dict(name, y_true, y_pred):
    r2 = metrics.r2_score(y_true, y_pred)
    return {
        "Model":  name,
        "MAE":    metrics.mean_absolute_error(y_true, y_pred),
        "MSE":    metrics.mean_squared_error(y_true, y_pred),
        "RMSE":   rmse(y_true, y_pred),
        "RMSLE":  rmsle(y_true, y_pred),
        "MAPE_%": mape(y_true, y_pred),
        "R2":     r2,
        "Adj_R2": adjusted_r2(r2, n, p),
    }

results = [
    row_dict("LinearRegression", y_test, y_pred_lr),
    row_dict("MLP (Keras)", y_test, y_pred_mlp)
]

results_df = pd.DataFrame(results)
print("\nMODEL PERFORMANCE (test set)")
print(results_df.round(4))


# 2.5 Model Tuning (only for Linear Regression to keep one traditional model)
from sklearn.model_selection import GridSearchCV

print('\n\nMODEL TUNING (Linear Regression)')
print(">> Running GridSearchCV...", flush=True)

param_grid_lr = {"fit_intercept": [True, False]}
grid_lr = GridSearchCV(
    estimator=LinearRegression(),
    param_grid=param_grid_lr,
    scoring="neg_mean_squared_error",
    cv=5,
    n_jobs=-1
)

grid_lr.fit(X_train, y_train)
best_lr = grid_lr.best_estimator_
print("Best hyperparameters (LR):", grid_lr.best_params_, flush=True)

# Evaluate tuned LR on the test set
y_pred_lr_tuned = best_lr.predict(X_test)

tuned_df = pd.DataFrame([
    row_dict("LinearRegression (tuned)", y_test, y_pred_lr_tuned),
    row_dict("MLP (Keras)", y_test, y_pred_mlp),  # keep DL result for side-by-side view
])

print("\nMODEL PERFORMANCE AFTER TUNING (test set)")
print(tuned_df.round(4).to_string(index=False))

# Summary
best_idx = tuned_df["R2"].idxmax()
best_model = tuned_df.loc[best_idx, "Model"]
lr_row = tuned_df.loc[tuned_df["Model"]=="LinearRegression (tuned)"].iloc[0]
mlp_row = tuned_df.loc[tuned_df["Model"]=="MLP (Keras)"].iloc[0]

print("\nEXPLANATION")
print(f"Best model by R2: {best_model}")
print(f"MLP (Deep Learning) vs LinearRegression (tuned) on test set:")
print(f"MAE:  {mlp_row['MAE']:.0f} vs {lr_row['MAE']:.0f}  (lower is better)")
print(f"RMSE: {mlp_row['RMSE']:.0f} vs {lr_row['RMSE']:.0f} (lower is better)")
print(f"R2:   {mlp_row['R2']:.4f} vs {lr_row['R2']:.4f}     (higher is better)")

# plot MLP training curves
plt.figure(figsize=(7,4))
plt.plot(history.history['mae'], label='Train MAE')
plt.plot(history.history['val_mae'], label='Val MAE')
plt.title('MLP Training (MAE)')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.legend()
plt.tight_layout()
plt.show()
