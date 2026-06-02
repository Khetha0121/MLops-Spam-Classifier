"""
Main classifier pipeline for training, comparing, and selecting models.
Orchestrates the entire workflow with clean separation of concerns.
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from classifier_interface import BaseClassifier
from classifiers import LogisticRegressionClassifier, SVMClassifier, NaiveBayesClassifier
from ensemble import EnsembleClassifier
from evaluator import ModelEvaluator


class ClassifierPipeline:
    """
    Main pipeline for managing classifier workflow.
    
    This class follows the Facade pattern, providing a simple interface
    to complex subsystems (training, evaluation, ensemble building).
    """
    
    def __init__(self, classifiers: Optional[List[BaseClassifier]] = None):
        """
        Initialize pipeline with classifiers.
        
        Args:
            classifiers: Optional list of classifier instances.
                        If None, uses default set (LR, SVM, NB)
        """
        if classifiers is None:
            # Default classifiers with sensible hyperparameters
            self.classifiers = [
                LogisticRegressionClassifier(max_iter=1000),
                SVMClassifier(kernel='rbf', C=1.0),
                NaiveBayesClassifier()
            ]
        else:
            self.classifiers = classifiers
        
        self.evaluator = ModelEvaluator()
        self.is_trained = False
        self.comparison_results: Optional[pd.DataFrame] = None
        self.best_model: Optional[BaseClassifier] = None
        self.ensemble_model: Optional[EnsembleClassifier] = None
    
    def train_all(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        verbose: bool = True
    ) -> 'ClassifierPipeline':
        """
        Train all classifiers in the pipeline.
        
        Args:
            X_train: Training features
            y_train: Training labels
            verbose: Whether to print progress
            
        Returns:
            self for method chaining
        """
        if verbose:
            print(f"Training {len(self.classifiers)} classifiers...")
        
        for i, classifier in enumerate(self.classifiers, 1):
            if verbose:
                print(f"  [{i}/{len(self.classifiers)}] Training {classifier.get_name()}...", end=" ")
            
            classifier.fit(X_train, y_train)
            
            if verbose:
                print("✓")
        
        self.is_trained = True
        
        if verbose:
            print("Training complete!\n")
        
        return self
    
    def compare_models(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        average: str = 'weighted',
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Compare all trained models on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
            average: Averaging strategy for multi-class metrics
            verbose: Whether to print results
            
        Returns:
            DataFrame with comparison results
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before comparison. Call train_all() first.")
        
        self.comparison_results = self.evaluator.compare_classifiers(
            self.classifiers, X_test, y_test, average
        )
        
        if verbose:
            print("Model Comparison Results:")
            print("=" * 80)
            print(self.comparison_results.to_string(index=False))
            print("=" * 80)
            print()
        
        return self.comparison_results
    
    def build_ensemble(
        self,
        voting: str = 'soft',
        classifiers: Optional[List[BaseClassifier]] = None,
        verbose: bool = True
    ) -> EnsembleClassifier:
        """
        Build an ensemble from trained classifiers.
        
        Args:
            voting: 'soft' (probability averaging) or 'hard' (majority vote)
            classifiers: Optional specific classifiers to ensemble.
                        If None, uses all classifiers
            verbose: Whether to print progress
            
        Returns:
            Trained ensemble classifier
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before building ensemble. Call train_all() first.")
        
        if classifiers is None:
            classifiers = self.classifiers
        
        if verbose:
            print(f"Building {voting}-voting ensemble with {len(classifiers)} classifiers...")
        
        self.ensemble_model = EnsembleClassifier(
            classifiers=classifiers,
            voting=voting
        )
        
        # Ensemble is already "fitted" since base classifiers are fitted
        self.ensemble_model.is_fitted = True
        
        if verbose:
            print(f"Ensemble created: {self.ensemble_model.get_name()}\n")
        
        return self.ensemble_model
    
    def build_best_model(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        metric: str = 'f1_score',
        average: str = 'weighted',
        verbose: bool = True
    ) -> Tuple[BaseClassifier, Dict[str, float]]:
        """
        Find and return the best performing model.
        
        Args:
            X_test: Test features
            y_test: Test labels
            metric: Metric to optimize
            average: Averaging strategy for multi-class metrics
            verbose: Whether to print results
            
        Returns:
            Tuple of (best_model, its_metrics)
        """
        if not self.is_trained:
            raise ValueError("Models must be trained first. Call train_all().")
        
        self.best_model, best_metrics = self.evaluator.find_best_classifier(
            self.classifiers, X_test, y_test, metric, average
        )
        
        if verbose:
            print(f"Best model selected based on {metric}:")
            print(f"  Model: {self.best_model.get_name()}")
            print(f"  Metrics:")
            for k, v in best_metrics.items():
                if v is not None:
                    print(f"    {k}: {v:.4f}")
            print()
        
        return self.best_model, best_metrics
    
    def evaluate_ensemble(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        average: str = 'weighted',
        verbose: bool = True
    ) -> Dict[str, float]:
        """
        Evaluate the ensemble model if it exists.
        
        Args:
            X_test: Test features
            y_test: Test labels
            average: Averaging strategy for multi-class metrics
            verbose: Whether to print results
            
        Returns:
            Dictionary of evaluation metrics
        """
        if self.ensemble_model is None:
            raise ValueError("Ensemble not built yet. Call build_ensemble() first.")
        
        metrics = self.evaluator.evaluate_classifier(
            self.ensemble_model, X_test, y_test, average
        )
        
        if verbose:
            print(f"Ensemble Model Evaluation:")
            print(f"  Model: {self.ensemble_model.get_name()}")
            print(f"  Metrics:")
            for k, v in metrics.items():
                if k != 'model' and v is not None:
                    print(f"    {k}: {v:.4f}")
            print()
        
        return metrics
    
    def get_detailed_report(
        self,
        classifier: BaseClassifier,
        X_test: np.ndarray,
        y_test: np.ndarray,
        target_names: Optional[List[str]] = None
    ) -> str:
        """
        Get detailed classification report for a specific classifier.
        
        Args:
            classifier: The classifier to evaluate
            X_test: Test features
            y_test: Test labels
            target_names: Optional list of target class names
            
        Returns:
            Detailed classification report string
        """
        return self.evaluator.get_classification_report(
            classifier, X_test, y_test, target_names
        )
    
    def get_confusion_matrix(
        self,
        classifier: BaseClassifier,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> np.ndarray:
        """
        Get confusion matrix for a specific classifier.
        
        Args:
            classifier: The classifier to evaluate
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Confusion matrix
        """
        return self.evaluator.get_confusion_matrix(classifier, X_test, y_test)
    
    def full_pipeline(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        build_ensemble: bool = True,
        ensemble_voting: str = 'soft',
        optimization_metric: str = 'f1_score',
        verbose: bool = True
    ) -> Dict:
        """
        Run the complete pipeline: train, compare, build ensemble, find best.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
            build_ensemble: Whether to build an ensemble
            ensemble_voting: Voting strategy for ensemble
            optimization_metric: Metric to optimize for best model selection
            verbose: Whether to print progress
            
        Returns:
            Dictionary containing all results
        """
        results = {}
        
        # Step 1: Train all models
        self.train_all(X_train, y_train, verbose=verbose)
        
        # Step 2: Compare models
        results['comparison'] = self.compare_models(X_test, y_test, verbose=verbose)
        
        # Step 3: Build ensemble (optional)
        if build_ensemble:
            self.build_ensemble(voting=ensemble_voting, verbose=verbose)
            results['ensemble_metrics'] = self.evaluate_ensemble(
                X_test, y_test, verbose=verbose
            )
        
        # Step 4: Find best individual model
        best_model, best_metrics = self.build_best_model(
            X_test, y_test, metric=optimization_metric, verbose=verbose
        )
        results['best_model'] = best_model
        results['best_metrics'] = best_metrics
        
        return results
    
    def add_classifier(self, classifier: BaseClassifier) -> 'ClassifierPipeline':
        """
        Add a new classifier to the pipeline.
        
        Args:
            classifier: Classifier instance to add
            
        Returns:
            self for method chaining
        """
        self.classifiers.append(classifier)
        self.is_trained = False  # Need to retrain after adding
        return self
    
    def get_classifiers(self) -> List[BaseClassifier]:
        """Get list of all classifiers in the pipeline."""
        return self.classifiers.copy()
