import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# --- 1. DATA LOADING AND PREPROCESSING ---

# Load the dataset (Ensure the filename matches your downloaded file)
try:
    df = pd.read_csv('StudentsPerformance.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'StudentsPerformance.csv' not found. Please check your file path.")
    exit()

# Rename columns for simpler use
df.columns = df.columns.str.replace(' ', '_').str.replace('/', '_')

# Separate Numerical and Categorical columns
numerical_cols = ['math_score', 'reading_score', 'writing_score']
categorical_cols = df.select_dtypes(include='object').columns.tolist()

# Use One-Hot Encoding for all categorical features
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Define the dataset for Regression and PCA (Features X)
# X contains all encoded features and the scores themselves
X = df_encoded.drop(columns=[]) # Keep all columns for PCA initially

print("\n--- Preprocessing Summary ---")
print(f"Original shape: {df.shape}")
print(f"Encoded shape: {df_encoded.shape}")
print(f"Total features after encoding: {len(df_encoded.columns)}")

# --- 2. OBJECTIVE 1: CORRELATION AND REGRESSION ANALYSIS ---

print("\n## Objective 1: Correlation and Regression Analysis")

### A. Correlation Analysis
print("\n--- Correlation Analysis (Numerical Scores) ---")
correlation_matrix = df[numerical_cols].corr()
print("Correlation Matrix:\n", correlation_matrix.round(3))

# Visualization: Heatmap
plt.figure(figsize=(6, 5))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5, linecolor='black')
plt.title('Correlation Heatmap of Student Scores')
plt.show() # 

### B. Regression Analysis (Predicting Math Score)

# Define Target (Y) and Features (X)
Y = df_encoded['math_score']
# Features are all other columns (the remaining scores + all encoded categorical variables)
X_reg = df_encoded.drop(columns=numerical_cols)

# Split the data
X_train, X_test, Y_train, Y_test = train_test_split(X_reg, Y, test_size=0.2, random_state=42)

# Train the Linear Regression model
model = LinearRegression()
model.fit(X_train, Y_train)

# Make predictions
Y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)

print("\n--- Regression Analysis (Predict Math Score) ---")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared (R²): {r2:.3f} (Indicates the percentage of variance explained)")
print(f"Feature Coefficients (Top 5 Influencers):")

# Display coefficients (importance of features)
coefficients = pd.Series(model.coef_, index=X_reg.columns)
# Sort by absolute value to find most influential features
top_features = coefficients.abs().sort_values(ascending=False).head(5)
print(coefficients[top_features.index].round(3))

# --- 3. OBJECTIVE 2: PCA FOR FEATURE REDUCTION ---

print("\n## Objective 2: PCA for Feature Reduction")

# Prepare Data for PCA (using ALL features: scores + encoded categories)

# 1. Separate numerical features (the scores) for standardization
X_pca_numerical = df_encoded[numerical_cols]

# 2. Standardize the data (crucial for PCA)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_encoded)
X_scaled = pd.DataFrame(X_scaled, columns=df_encoded.columns)

print("\n--- PCA Implementation ---")

# Apply PCA
pca = PCA()
pca.fit(X_scaled)

# Calculate Cumulative Explained Variance
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
num_features = X_scaled.shape[1]
threshold_95 = np.argmax(cumulative_variance >= 0.95) + 1

print(f"Total initial features: {num_features}")
print(f"Principal Components needed to explain 95% variance: {threshold_95} components.")
print(f"Reduction achieved: {num_features} -> {threshold_95}")

# Visualization: Explained Variance Plot
plt.figure(figsize=(8, 5))
plt.plot(range(1, num_features + 1), cumulative_variance, marker='o', linestyle='--')
plt.axvline(x=threshold_95, color='r', linestyle='-', label=f'{threshold_95} Components (95%)')
plt.axhline(y=0.95, color='g', linestyle='--', label='95% Threshold')
plt.title('PCA: Cumulative Explained Variance')
plt.xlabel('Number of Principal Components')
plt.ylabel('Cumulative Explained Variance Ratio')
plt.grid(True)
plt.legend()
plt.show() # 

# Transform data to the reduced dimension
X_pca_reduced = pca.transform(X_scaled)[:, :threshold_95]
print(f"\nShape of Reduced Data: {X_pca_reduced.shape}")
print("Reduced data successfully created. You can use X_pca_reduced for future machine learning models.")