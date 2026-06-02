"""
Training script for the spam classifier using the shared pipeline architecture.

This module now delegates model training, comparison, and selection to the
shared classifier pipeline and evaluation utilities, while still using the
preprocessing module for stable text preprocessing.
"""

import pickle
import logging
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from preprocess import load_data, preprocess_data, save_processed_data
from pipeline import ClassifierPipeline

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_processed_data(data_path: Path) -> pd.DataFrame:
    """Load preprocessed data from disk."""
    logger.info(f"Loading processed data from {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} records")
    return df


def prepare_data(raw_path: Path, processed_path: Path) -> pd.DataFrame:
    """Ensure processed data exists, loading or creating it as needed."""
    if processed_path.exists():
        return load_processed_data(processed_path)

    logger.info("Processed data not found. Running preprocessing pipeline.")
    raw_df = load_data(raw_path)
    processed_df = preprocess_data(raw_df)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    save_processed_data(processed_df, processed_path)
    return processed_df


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split the processed dataset into training and test sets."""
    X = df['processed_text']
    y = df['label_encoded']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    logger.info(f"Training set: {len(X_train)} samples")
    logger.info(f"Test set: {len(X_test)} samples")
    return X_train, X_test, y_train, y_test


def vectorize_text(X_train, X_test):
    """Fit a TF-IDF vectorizer on training text and transform train/test sets."""
    logger.info("Fitting TF-IDF vectorizer")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    logger.info(f"TF-IDF training matrix shape: {X_train_tfidf.shape}")
    logger.info(f"TF-IDF test matrix shape: {X_test_tfidf.shape}")
    return vectorizer, X_train_tfidf, X_test_tfidf


def save_model(model, vectorizer, model_path: Path, vectorizer_path: Path):
    """Save the trained model and TF-IDF vectorizer to disk."""
    logger.info(f"Saving model to {model_path}")
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

    logger.info(f"Saving vectorizer to {vectorizer_path}")
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)

    logger.info("Model and vectorizer saved successfully")


def main():
    """Run the training pipeline using shared pipeline modules."""
    project_root = Path(__file__).parent.parent
    raw_data_path = project_root / 'data' / 'raw' / 'spam.csv'
    processed_data_path = project_root / 'data' / 'processed' / 'spam_processed.csv'
    model_path = project_root / 'models' / 'model.pkl'
    vectorizer_path = project_root / 'models' / 'vectorizer.pkl'

    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = prepare_data(raw_data_path, processed_data_path)
    X_train, X_test, y_train, y_test = split_data(df)
    vectorizer, X_train_tfidf, X_test_tfidf = vectorize_text(X_train, X_test)

    pipeline = ClassifierPipeline()
    results = pipeline.full_pipeline(
        X_train_tfidf,
        y_train,
        X_test_tfidf,
        y_test,
        build_ensemble=True,
        ensemble_voting='soft',
        optimization_metric='f1_score',
        verbose=True
    )

    best_model = results['best_model']
    save_model(best_model, vectorizer, model_path, vectorizer_path)

    logger.info("Training pipeline complete!")


if __name__ == '__main__':
    main()
