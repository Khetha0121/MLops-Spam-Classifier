"""
Model evaluation and comparison utilities.
Provides metrics calculation and model comparison functionality.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)
from classifier_interface import BaseClassifier


class ModelEvaluator:
    """Evaluates and compares classifier performance."""
    
    @staticmethod
    def evaluate_classifier(
        classifier: BaseClassifier,
        X_test: np.ndarray,
        y_test: np.ndarray,
        average: str = 'weighted'
    ) -> Dict[str, float]:
        """
        Evaluate a single classifier on test data.
        
        Args:
            classifier: Trained classifier
            X_test: Test features
            y_test: Test labels
            average: Averaging strategy for multi-class metrics
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Make predictions
        y_pred = classifier.predict(X_test)
        y_proba = classifier.predict_proba(X_test)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average=average, zero_division=0),
            'recall': recall_score(y_test, y_pred, average=average, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average=average, zero_division=0)
        }
        
        # Add AUC for binary or multi-class
        try:
            if len(np.unique(y_test)) == 2:
                # Binary classification - use probability of positive class
                metrics['roc_auc'] = roc_auc_score(y_test, y_proba[:, 1])
            else:
                # Multi-class classification
                metrics['roc_auc'] = roc_auc_score(
                    y_test, y_proba, 
                    multi_class='ovr', 
                    average=average
                )
        except Exception as e:
            # If AUC calculation fails, set to None
            metrics['roc_auc'] = None
        
        return metrics
    
    @staticmethod
    def compare_classifiers(
        classifiers: List[BaseClassifier],
        X_test: np.ndarray,
        y_test: np.ndarray,
        average: str = 'weighted'
    ) -> pd.DataFrame:
        """
        Compare multiple classifiers and return results as DataFrame.
        
        Args:
            classifiers: List of trained classifiers
            X_test: Test features
            y_test: Test labels
            average: Averaging strategy for multi-class metrics
            
        Returns:
            DataFrame with comparison results
        """
        results = []
        
        for classifier in classifiers:
            metrics = ModelEvaluator.evaluate_classifier(
                classifier, X_test, y_test, average
            )
            metrics['model'] = classifier.get_name()
            results.append(metrics)
        
        # Create DataFrame and reorder columns
        df = pd.DataFrame(results)
        cols = ['model', 'accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        df = df[cols]
        
        # Sort by F1 score (descending)
        df = df.sort_values('f1_score', ascending=False).reset_index(drop=True)
        
        return df
    
    @staticmethod
    def find_best_classifier(
        classifiers: List[BaseClassifier],
        X_test: np.ndarray,
        y_test: np.ndarray,
        metric: str = 'f1_score',
        average: str = 'weighted'
    ) -> Tuple[BaseClassifier, Dict[str, float]]:
        """
        Find the best performing classifier based on a specific metric.
        
        Args:
            classifiers: List of trained classifiers
            X_test: Test features
            y_test: Test labels
            metric: Metric to optimize ('accuracy', 'f1_score', etc.)
            average: Averaging strategy for multi-class metrics
            
        Returns:
            Tuple of (best_classifier, its_metrics)
        """
        best_classifier = None
        best_score = -1
        best_metrics = None
        
        for classifier in classifiers:
            metrics = ModelEvaluator.evaluate_classifier(
                classifier, X_test, y_test, average
            )
            
            score = metrics.get(metric, 0)
            if score is not None and score > best_score:
                best_score = score
                best_classifier = classifier
                best_metrics = metrics
        
        return best_classifier, best_metrics
    
    @staticmethod
    def get_confusion_matrix(
        classifier: BaseClassifier,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> np.ndarray:
        """
        Get confusion matrix for a classifier.
        
        Args:
            classifier: Trained classifier
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Confusion matrix
        """
        y_pred = classifier.predict(X_test)
        return confusion_matrix(y_test, y_pred)
    
    @staticmethod
    def get_classification_report(
        classifier: BaseClassifier,
        X_test: np.ndarray,
        y_test: np.ndarray,
        target_names: Optional[List[str]] = None
    ) -> str:
        """
        Get detailed classification report.
        
        Args:
            classifier: Trained classifier
            X_test: Test features
            y_test: Test labels
            target_names: Optional list of target class names
            
        Returns:
            Classification report as string
        """
        y_pred = classifier.predict(X_test)
        return classification_report(y_test, y_pred, target_names=target_names)
    
    @staticmethod
    def visualize_comparison(
        comparison_df: pd.DataFrame,
        metric: str = 'f1_score'
    ) -> None:
        """
        Visualize comparison results using matplotlib.
        
        Args:
            comparison_df: DataFrame from compare_classifiers
            metric: Metric to visualize
        """
        try:
            import matplotlib.pyplot as plt
            
            plt.figure(figsize=(10, 6))
            plt.barh(comparison_df['model'], comparison_df[metric])
            plt.xlabel(metric.replace('_', ' ').title())
            plt.ylabel('Model')
            plt.title(f'Model Comparison - {metric.replace("_", " ").title()}')
            plt.tight_layout()
            plt.show()
        except ImportError:
            print("Matplotlib not available. Install with: pip install matplotlib")
