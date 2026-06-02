"""
Ensemble classifier implementation.
Combines multiple classifiers using voting strategies.
"""
import numpy as np
from typing import List
from classifier_interface import BaseClassifier


class EnsembleClassifier(BaseClassifier):
    """
    Ensemble classifier that combines multiple base classifiers.
    Supports hard voting (majority vote) and soft voting (averaged probabilities).
    """
    
    def __init__(self, classifiers: List[BaseClassifier], voting: str = 'soft'):
        """
        Initialize ensemble classifier.
        
        Args:
            classifiers: List of base classifiers to ensemble
            voting: 'hard' for majority vote, 'soft' for averaged probabilities
        """
        super().__init__(voting=voting)
        
        if not classifiers:
            raise ValueError("At least one classifier must be provided")
        
        if voting not in ['hard', 'soft']:
            raise ValueError("Voting must be 'hard' or 'soft'")
        
        self.classifiers = classifiers
        self.voting = voting
        
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'EnsembleClassifier':
        """
        Fit all base classifiers.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            self: For method chaining
        """
        for classifier in self.classifiers:
            classifier.fit(X_train, y_train)
        
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using ensemble voting.
        
        Args:
            X: Features to predict
            
        Returns:
            Predicted labels
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        if self.voting == 'hard':
            # Majority voting
            predictions = np.array([clf.predict(X) for clf in self.classifiers])
            # Take mode along axis 0 (across classifiers)
            ensemble_pred = np.apply_along_axis(
                lambda x: np.bincount(x).argmax(), 
                axis=0, 
                arr=predictions
            )
            return ensemble_pred
        else:
            # Soft voting - use averaged probabilities
            probabilities = self.predict_proba(X)
            return np.argmax(probabilities, axis=1)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities by averaging across classifiers.
        
        Args:
            X: Features to predict
            
        Returns:
            Averaged class probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Get probabilities from all classifiers
        all_probas = np.array([clf.predict_proba(X) for clf in self.classifiers])
        
        # Average probabilities across classifiers
        averaged_probas = np.mean(all_probas, axis=0)
        
        return averaged_probas
    
    def get_name(self) -> str:
        """Return ensemble name with base classifier names."""
        base_names = [clf.get_name() for clf in self.classifiers]
        return f"Ensemble ({self.voting}): {', '.join(base_names)}"
    
    def get_base_classifiers(self) -> List[BaseClassifier]:
        """Return list of base classifiers."""
        return self.classifiers.copy()
