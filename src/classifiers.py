"""
Concrete classifier implementations.
Each classifier wraps sklearn models with a consistent interface.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression as SklearnLR
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.calibration import CalibratedClassifierCV
from classifier_interface import BaseClassifier


class LogisticRegressionClassifier(BaseClassifier):
    """Logistic Regression classifier wrapper."""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Set defaults
        params = {
            'max_iter': 1000,
            'random_state': 42,
            **kwargs
        }
        self.model = SklearnLR(**params)
        
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'LogisticRegressionClassifier':
        """Fit logistic regression model."""
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict_proba(X)
    
    def get_name(self) -> str:
        return "Logistic Regression"


class SVMClassifier(BaseClassifier):
    """Support Vector Machine classifier wrapper."""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Set defaults - use probability=True for predict_proba
        params = {
            'kernel': 'rbf',
            'probability': True,
            'random_state': 42,
            **kwargs
        }
        self.model = SVC(**params)
        
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'SVMClassifier':
        """Fit SVM model."""
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict_proba(X)
    
    def get_name(self) -> str:
        return "Support Vector Machine"


class NaiveBayesClassifier(BaseClassifier):
    """Naive Bayes classifier wrapper."""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        params = {
            'alpha': 0.1,
            **kwargs
        }
        self.model = MultinomialNB(**params)
        
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'NaiveBayesClassifier':
        """Fit Naive Bayes model."""
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict_proba(X)
    
    def get_name(self) -> str:
        return "Naive Bayes"
