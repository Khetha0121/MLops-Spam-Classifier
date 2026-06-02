"""
Quick Start Example - Minimal code to get started with the classifier pipeline.
"""
from pipeline import ClassifierPipeline
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Generate sample data
X, y = make_classification(
    n_samples=1000, 
    n_features=20, 
    n_classes=2, 
    random_state=42
)

# 2. Split and scale
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3. Create and run pipeline (one line!)
pipeline = ClassifierPipeline()
results = pipeline.full_pipeline(
    X_train, y_train,
    X_test, y_test,
    build_ensemble=True,
    ensemble_voting='soft'
)

# 4. Access results
print("\nQuick Summary:")
print("-" * 60)
print(f"Best Model: {results['best_model'].get_name()}")
print(f"Best F1 Score: {results['best_metrics']['f1_score']:.4f}")
print(f"Ensemble F1 Score: {results['ensemble_metrics']['f1_score']:.4f}")
print("-" * 60)

# 5. Use the best model for predictions
best_model = results['best_model']
sample_predictions = best_model.predict(X_test[:5])
print(f"\nSample Predictions: {sample_predictions}")
print(f"Actual Labels:      {y_test[:5]}")
