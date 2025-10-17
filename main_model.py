import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, confusion_matrix, classification_report,
                            roc_auc_score, roc_curve)
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

def generate_health_dataset(n_samples=1000):
    """
    Generate synthetic health and environmental data for disease prediction.
    Features include temperature, humidity, population density, vaccination rates, etc.
    """
    
    data = {
        'Region_ID': np.arange(1, n_samples + 1),
        'Temperature': np.random.uniform(15, 35, n_samples),  # Celsius
        'Humidity': np.random.uniform(30, 95, n_samples),  # Percentage
        'Population_Density': np.random.uniform(50, 5000, n_samples),  # per km²
        'Vaccination_Rate': np.random.uniform(20, 95, n_samples),  # Percentage
        'Access_to_Clean_Water': np.random.uniform(40, 100, n_samples),  # Percentage
        'Sanitation_Index': np.random.uniform(30, 100, n_samples),  # Index 0-100
        'Air_Quality_Index': np.random.uniform(20, 300, n_samples),  # Higher = worse
        'Hospital_Beds_per_1000': np.random.uniform(0.5, 8, n_samples),
        'Healthcare_Workers': np.random.uniform(1, 30, n_samples),  # per 1000 people
        'Prior_Disease_Cases': np.random.randint(0, 500, n_samples),
        'Rainfall': np.random.uniform(0, 200, n_samples),  # mm
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable with logical rules for disease outbreak risk
    # Higher risk: high temperature, high humidity, low vaccination, poor sanitation
    outbreak_risk = (
        (df['Temperature'] > 28) * 0.3 +
        (df['Humidity'] > 75) * 0.25 +
        (df['Vaccination_Rate'] < 50) * 0.3 +
        (df['Sanitation_Index'] < 50) * 0.2 +
        (df['Population_Density'] > 2000) * 0.15 +
        (df['Prior_Disease_Cases'] > 200) * 0.25
    )
    
    df['Outbreak_Risk'] = (outbreak_risk > 1.2).astype(int)
    
    return df

# Generate dataset
print("=" * 70)
print("SDG 3: DISEASE OUTBREAK PREDICTION MODEL")
print("=" * 70)
print("\n📊 Generating synthetic health and environmental data...")
df = generate_health_dataset(1000)

print(f"✓ Dataset created with {len(df)} regions and {len(df.columns)} features")
print(f"\nDataset Preview:")
print(df.head(10))
print(f"\nOutbreak Risk Distribution:")
print(df['Outbreak_Risk'].value_counts())
print(f"Outbreak Rate: {df['Outbreak_Risk'].sum() / len(df) * 100:.2f}%")

print("\n" + "=" * 70)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Disease Outbreak Risk Analysis', fontsize=16, fontweight='bold')

# Plot 1: Feature distribution
axes[0, 0].hist(df[df['Outbreak_Risk'] == 0]['Temperature'], alpha=0.6, label='No Outbreak', bins=30)
axes[0, 0].hist(df[df['Outbreak_Risk'] == 1]['Temperature'], alpha=0.6, label='Outbreak', bins=30)
axes[0, 0].set_xlabel('Temperature (°C)')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('Temperature Distribution by Outbreak Risk')
axes[0, 0].legend()

# Plot 2: Vaccination rate impact
axes[0, 1].scatter(df[df['Outbreak_Risk'] == 0]['Vaccination_Rate'], 
                    df[df['Outbreak_Risk'] == 0]['Sanitation_Index'], 
                    alpha=0.5, label='No Outbreak', s=30)
axes[0, 1].scatter(df[df['Outbreak_Risk'] == 1]['Vaccination_Rate'], 
                    df[df['Outbreak_Risk'] == 1]['Sanitation_Index'], 
                    alpha=0.5, label='Outbreak', s=30, color='red')
axes[0, 1].set_xlabel('Vaccination Rate (%)')
axes[0, 1].set_ylabel('Sanitation Index')
axes[0, 1].set_title('Vaccination vs Sanitation Impact')
axes[0, 1].legend()

# Plot 3: Feature correlation
correlation_features = ['Temperature', 'Humidity', 'Vaccination_Rate', 
                        'Sanitation_Index', 'Air_Quality_Index', 'Outbreak_Risk']
corr_matrix = df[correlation_features].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1, 0])
axes[1, 0].set_title('Feature Correlation Matrix')

# Plot 4: Outbreak risk by population density
axes[1, 1].scatter(df['Population_Density'], df['Outbreak_Risk'], alpha=0.5)
axes[1, 1].set_xlabel('Population Density (per km²)')
axes[1, 1].set_ylabel('Outbreak Risk')
axes[1, 1].set_title('Population Density vs Outbreak Risk')

plt.tight_layout()
plt.savefig('01_eda_analysis.png', dpi=300, bbox_inches='tight')
print("\n✓ EDA visualization saved as '01_eda_analysis.png'")
plt.close()

# ============================================================================
# SECTION 3: UNSUPERVISED LEARNING - REGIONAL CLUSTERING
# ============================================================================

print("\n" + "=" * 70)
print("UNSUPERVISED LEARNING: REGIONAL CLUSTERING")
print("=" * 70)
print("\nGrouping regions by disease risk patterns using K-Means...")

features_for_clustering = ['Temperature', 'Humidity', 'Population_Density', 
                          'Vaccination_Rate', 'Air_Quality_Index']
X_clustering = df[features_for_clustering].copy()

scaler_cluster = StandardScaler()
X_clustering_scaled = scaler_cluster.fit_transform(X_clustering)

# Determine optimal clusters using elbow method
inertias = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_clustering_scaled)
    inertias.append(kmeans.inertia_)

# Apply K-Means with k=3
kmeans_optimal = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Risk_Cluster'] = kmeans_optimal.fit_predict(X_clustering_scaled)

print(f"\n✓ Regions clustered into 3 risk categories:")
print(df['Risk_Cluster'].value_counts().sort_index())

# Visualize clustering
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Elbow curve
axes[0].plot(K_range, inertias, 'bo-', linewidth=2)
axes[0].set_xlabel('Number of Clusters (k)')
axes[0].set_ylabel('Inertia')
axes[0].set_title('Elbow Method for Optimal Clusters')
axes[0].grid(True, alpha=0.3)

# Cluster visualization
scatter = axes[1].scatter(df['Temperature'], df['Humidity'], 
                         c=df['Risk_Cluster'], cmap='viridis', s=100, alpha=0.6)
axes[1].set_xlabel('Temperature (°C)')
axes[1].set_ylabel('Humidity (%)')
axes[1].set_title('Regional Clustering by Environmental Factors')
plt.colorbar(scatter, ax=axes[1], label='Risk Cluster')

plt.tight_layout()
plt.savefig('02_clustering_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Clustering visualization saved as '02_clustering_analysis.png'")
plt.close()

print("\n" + "=" * 70)
print("SUPERVISED LEARNING: OUTBREAK PREDICTION MODEL")
print("=" * 70)

# Prepare features and target
features = ['Temperature', 'Humidity', 'Population_Density', 'Vaccination_Rate',
            'Access_to_Clean_Water', 'Sanitation_Index', 'Air_Quality_Index',
            'Hospital_Beds_per_1000', 'Healthcare_Workers', 'Prior_Disease_Cases', 'Rainfall']

X = df[features].copy()
y = df['Outbreak_Risk'].copy()

# Split data (70% train, 20% validation, 10% test)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.1, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp)

print(f"\n📈 Data Split:")
print(f"  Training set: {len(X_train)} samples")
print(f"  Validation set: {len(X_val)} samples")
print(f"  Test set: {len(X_test)} samples")

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest model
print("\n🤖 Training Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, 
                                   min_samples_split=5, min_samples_leaf=2,
                                   random_state=42, class_weight='balanced')
rf_model.fit(X_train_scaled, y_train)

# Make predictions
y_train_pred = rf_model.predict(X_train_scaled)
y_val_pred = rf_model.predict(X_val_scaled)
y_test_pred = rf_model.predict(X_test_scaled)

# Prediction probabilities for AUC
y_test_pred_proba = rf_model.predict_proba(X_test_scaled)[:, 1]


print("\n" + "=" * 70)
print("MODEL PERFORMANCE EVALUATION")
print("=" * 70)

def print_metrics(y_true, y_pred, y_pred_proba=None, dataset_name=""):
    """Print comprehensive evaluation metrics"""
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    print(f"\n{dataset_name} Metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    
    if y_pred_proba is not None:
        auc = roc_auc_score(y_true, y_pred_proba)
        print(f"  AUC-ROC:   {auc:.4f}")
    
    return accuracy, precision, recall, f1

print_metrics(y_train_pred, y_train_pred, dataset_name="Training Set")
print_metrics(y_val_pred, y_val_pred, dataset_name="Validation Set")
print_metrics(y_test_pred, y_test_pred, y_test_pred_proba, dataset_name="Test Set")

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(f"\n📊 Top 5 Most Important Features for Outbreak Prediction:")
print(feature_importance.head())

print("\n" + "=" * 70)
print("GENERATING VISUALIZATIONS")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Model Performance Evaluation', fontsize=16, fontweight='bold')

# 1. Confusion Matrix
cm = confusion_matrix(y_test, y_test_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
axes[0, 0].set_xlabel('Predicted')
axes[0, 0].set_ylabel('Actual')
axes[0, 0].set_title('Confusion Matrix (Test Set)')

# 2. Feature Importance
axes[0, 1].barh(feature_importance['Feature'][:10], feature_importance['Importance'][:10])
axes[0, 1].set_xlabel('Importance')
axes[0, 1].set_title('Top 10 Feature Importance')
axes[0, 1].invert_yaxis()

# 3. ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
auc = roc_auc_score(y_test, y_test_pred_proba)
axes[1, 0].plot(fpr, tpr, 'b-', label=f'AUC = {auc:.3f}')
axes[1, 0].plot([0, 1], [0, 1], 'r--', label='Random Classifier')
axes[1, 0].set_xlabel('False Positive Rate')
axes[1, 0].set_ylabel('True Positive Rate')
axes[1, 0].set_title('ROC Curve')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 4. Prediction Distribution
axes[1, 1].hist(y_test_pred_proba[y_test == 0], alpha=0.6, label='No Outbreak', bins=30)
axes[1, 1].hist(y_test_pred_proba[y_test == 1], alpha=0.6, label='Outbreak', bins=30)
axes[1, 1].set_xlabel('Prediction Probability')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].set_title('Prediction Distribution')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('03_model_evaluation.png', dpi=300, bbox_inches='tight')
print("✓ Model evaluation visualization saved as '03_model_evaluation.png'")
plt.close()

print("\n" + "=" * 70)
print("PREDICTIONS ON NEW DATA & RECOMMENDATIONS")
print("=" * 70)

# Generate new regions for prediction
new_regions = pd.DataFrame({
    'Temperature': [32, 18, 25],
    'Humidity': [85, 40, 65],
    'Population_Density': [3000, 200, 1500],
    'Vaccination_Rate': [35, 85, 60],
    'Access_to_Clean_Water': [50, 95, 80],
    'Sanitation_Index': [40, 95, 70],
    'Air_Quality_Index': [200, 50, 100],
    'Hospital_Beds_per_1000': [1, 6, 3],
    'Healthcare_Workers': [5, 20, 12],
    'Prior_Disease_Cases': [300, 50, 150],
    'Rainfall': [180, 20, 80]
})

new_regions_scaled = scaler.transform(new_regions)
predictions = rf_model.predict(new_regions_scaled)
probabilities = rf_model.predict_proba(new_regions_scaled)

print("\n🎯 Predictions for New Regions:")
for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
    risk_level = "HIGH RISK ⚠️" if pred == 1 else "LOW RISK ✓"
    print(f"\nRegion {i+1}: {risk_level}")
    print(f"  Outbreak Probability: {prob[1]:.2%}")
    print(f"  Recommendations:")
    if prob[1] > 0.6:
        print(f"    • Increase vaccination campaigns")
        print(f"    • Deploy additional healthcare resources")
        print(f"    • Improve sanitation infrastructure")
        print(f"    • Monitor disease cases closely")
    else:
        print(f"    • Continue routine monitoring")
        print(f"    • Maintain vaccination rates")

print("\n" + "=" * 70)
print("✓ MODEL TRAINING COMPLETE")
print("=" * 70)

# Summary statistics
print(f"\n📋 SUMMARY:")
print(f"  Total Regions Analyzed: {len(df)}")
print(f"  High-Risk Regions: {sum(predictions) if len(predictions) > 0 else 'N/A'}")
print(f"  Model Accuracy: {accuracy_score(y_test, y_test_pred):.2%}")
print(f"  Model F1-Score: {f1_score(y_test, y_test_pred):.4f}")