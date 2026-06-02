"""
Base classifier interface following the Strategy pattern.
All classifiers must implement this interface for consistency.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict
import numpy as np


class BaseClassifier(ABC):
    """Abstract base class for all classifiers."""
    
    def __init__(self, **kwargs):
        """Initialize classifier with hyperparameters."""
        self.model = None
        self.is_fitted = False
        self.hyperparameters = kwargs
        
    @abstractmethod
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'BaseClassifier':
        """
        Train the classifier.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            self: For method chaining
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Features to predict
            
        Returns:
            Predicted labels
        """
        pass
    
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Features to predict
            
        Returns:
            Class probabilities
        """
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Return the classifier name."""
        pass
    
    def get_params(self) -> Dict[str, Any]:
        """Return hyperparameters."""
        return self.hyperparameters.copy()
