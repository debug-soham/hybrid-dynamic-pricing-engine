import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from lightgbm import LGBMRegressor
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

class SentimentAndTextMetricsExtractor(BaseEstimator, TransformerMixin):
    """
    Custom scikit-learn transformer to extract VADER sentiment scores and
    text complexity metrics (word count, character length, keyword occurrences)
    from unstructured text columns.
    """
    def __init__(self, keywords=None):
        self.keywords = keywords or ['luxury', 'renovated', 'modern', 'spacious', 'premium', 'gorgeous']
        # Sentiment analyzer initialization (done here or lazily)
        self.analyzer = SentimentIntensityAnalyzer()
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        # Handle input formats (DataFrame, numpy array, list, Series)
        if isinstance(X, pd.DataFrame):
            s = X.iloc[:, 0].astype(str).fillna('')
        elif isinstance(X, pd.Series):
            s = X.astype(str).fillna('')
        elif isinstance(X, np.ndarray):
            if len(X.shape) > 1:
                s = pd.Series(X[:, 0]).astype(str).fillna('')
            else:
                s = pd.Series(X).astype(str).fillna('')
        else:
            s = pd.Series(X).astype(str).fillna('')
            
        features = []
        for text in s:
            # VADER Sentiment compound polarity
            sentiment = self.analyzer.polarity_scores(text)['compound']
            
            # Complexity metrics
            char_len = len(text)
            word_count = len(text.split())
            
            # Keyword flags
            text_lower = text.lower()
            keyword_count = sum(1 for kw in self.keywords if kw in text_lower)
            
            features.append([sentiment, float(char_len), float(word_count), float(keyword_count)])
            
        return np.array(features)
        
    def get_feature_names_out(self, input_features=None):
        prefix = input_features[0] if (input_features is not None and len(input_features) > 0) else "text"
        return np.array([
            f"{prefix}_sentiment",
            f"{prefix}_char_len",
            f"{prefix}_word_count",
            f"{prefix}_keyword_count"
        ])

def build_pricing_pipeline():
    """
    Constructs a unified scikit-learn Pipeline incorporating TF-IDF for descriptions,
    custom text sentiment/metrics, scaling for numerical specs, categorical encoding,
    and a LightGBM Regressor.
    """
    # Columns definition
    num_cols = ['sqft', 'bedrooms', 'bathrooms', 'condition_rating']
    cat_cols = ['neighborhood_tier']
    desc_col = 'description'
    rev_col = 'review_snippet'
    
    # Preprocessor using ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            # Tabular preprocessing
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
            
            # Text TF-IDF vectorization (only for description)
            ('tfidf_desc', TfidfVectorizer(max_features=500, ngram_range=(1, 2), stop_words='english'), desc_col),
            
            # Custom text sentiment and complexity metrics
            ('metrics_desc', SentimentAndTextMetricsExtractor(), desc_col),
            ('metrics_rev', SentimentAndTextMetricsExtractor(), rev_col)
        ],
        remainder='drop'
    )
    
    # Complete Pipeline wrapping preprocessing and modeling steps
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', LGBMRegressor(n_estimators=150, random_state=42))
    ])
    
    return pipeline
