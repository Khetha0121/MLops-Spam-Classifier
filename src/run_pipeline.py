"""Orchestrate preprocessing, training, and prediction end-to-end."""

from pathlib import Path
import logging

from preprocess import load_data, preprocess_data, save_processed_data
from train import prepare_data, split_data, vectorize_text, save_model
from pipeline import ClassifierPipeline
from predict import SpamPredictor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_preprocessing(raw_path: Path, processed_path: Path):
    """Preprocess raw data and save the cleaned dataset."""
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df = prepare_data(raw_path, processed_path)
    logger.info(f"Preprocessing finished. {len(df)} records available.")
    return df


def run_training(df, model_path: Path, vectorizer_path: Path):
    """Train the classifier pipeline and save the selected model."""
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

    logger.info("Training finished and best model saved.")
    return results, X_test, y_test


def run_prediction(model_path: Path, vectorizer_path: Path, sample_messages=None):
    """Load the saved model and run example predictions."""
    if sample_messages is None:
        sample_messages = [
            "Congratulations! You've won a brand new car. Click here to claim.",
            "Please find attached the invoice for your last order.",
            "This is a reminder for your appointment tomorrow at 10 AM.",
            "Urgent: update your account information immediately.",
            "Let's meet for lunch next week."
        ]

    predictor = SpamPredictor(model_path, vectorizer_path)
    predictions = predictor.predict_batch(sample_messages)

    logger.info("Sample predictions:")
    for message, label in zip(sample_messages, predictions):
        print(f"- {label.upper()}: {message}")

    return predictions


def main():
    project_root = Path(__file__).parent.parent
    raw_data_path = project_root / 'data' / 'raw' / 'spam.csv'
    processed_data_path = project_root / 'data' / 'processed' / 'spam_processed.csv'
    model_path = project_root / 'models' / 'model.pkl'
    vectorizer_path = project_root / 'models' / 'vectorizer.pkl'

    logger.info("Starting end-to-end pipeline")

    df = run_preprocessing(raw_data_path, processed_data_path)
    results, X_test, y_test = run_training(df, model_path, vectorizer_path)
    run_prediction(model_path, vectorizer_path)

    logger.info("End-to-end pipeline completed successfully.")


if __name__ == '__main__':
    main()
