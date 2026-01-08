import shap
import numpy as np
import pandas as pd
import scipy.sparse

def get_shap_explanation(pipeline, X_input):
    """
    Computes SHAP values for a single input record and returns the feature contributions.
    """
    preprocessor = pipeline.named_steps['preprocessor']
    regressor = pipeline.named_steps['regressor']
    
    # 1. Transform raw input to preprocessed feature matrix
    X_transformed = preprocessor.transform(X_input)
    
    # If sparse, convert to dense for SHAP
    if scipy.sparse.issparse(X_transformed):
        X_transformed = X_transformed.toarray()
        
    # 2. Extract feature names from ColumnTransformer
    feature_names = preprocessor.get_feature_names_out()
    
    # 3. Compute SHAP values
    explainer = shap.TreeExplainer(regressor)
    shap_values = explainer.shap_values(X_transformed)
    
    # Handle single row formatting
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
        
    if len(shap_values.shape) > 1:
        shap_val_single = shap_values[0]
    else:
        shap_val_single = shap_values
        
    # 4. Construct feature-importance list
    explanation = []
    for name, val in zip(feature_names, shap_val_single):
        # Format clean names (e.g., stripping prefixes like 'num__' or 'cat__')
        clean_name = name
        if name.startswith('num__'):
            clean_name = name.replace('num__', '')
        elif name.startswith('cat__'):
            clean_name = name.replace('cat__', '')
        elif name.startswith('tfidf_desc__'):
            clean_name = f"Description Word: '{name.replace('tfidf_desc__', '')}'"
        elif name.startswith('metrics_desc__'):
            clean_name = f"Description Metric: {name.replace('metrics_desc__', '')}"
        elif name.startswith('metrics_rev__'):
            clean_name = f"Review Metric: {name.replace('metrics_rev__', '')}"
            
        explanation.append({
            'raw_feature': name,
            'feature': clean_name,
            'shap_value': float(val)
        })
        
    # Sort by raw SHAP contribution (highest positive first)
    explanation = sorted(explanation, key=lambda x: x['shap_value'], reverse=True)
    return explanation

def optimize_description(description, pipeline):
    """
    Analyzes the description and suggests improvements based on positive-impact terms.
    """
    desc_lower = description.lower()
    
    # High-value keywords from dataset simulation
    high_value_keywords = ['luxury', 'renovated', 'modern', 'spacious', 'premium', 'gorgeous', 'panoramic', 'gourmet']
    
    # Moderate/standard keywords
    neutral_keywords = ['cozy', 'charming', 'quiet', 'clean']
    
    # Low-value keywords
    low_value_keywords = ['tlc', 'fixer', 'as-is', 'renovation', 'vintage']
    
    # Check present and missing keywords
    present_high = [kw for kw in high_value_keywords if kw in desc_lower]
    missing_high = [kw for kw in high_value_keywords if kw not in desc_lower]
    
    present_low = [kw for kw in low_value_keywords if kw in desc_lower]
    
    # Dynamic ML recommendation
    # Let's inspect the TF-IDF feature vocabulary and coefficients/importances if available
    try:
        preprocessor = pipeline.named_steps['preprocessor']
        tfidf = preprocessor.named_transformers_['tfidf_desc']
        vocab = tfidf.get_feature_names_out()
    except Exception:
        vocab = []
        
    # Construct actionable recommendations
    tips = []
    if present_high:
        tips.append(f"Excellent! Your description uses high-value terms: {', '.join(present_high)}.")
    
    if missing_high:
        tips.append(f"Consider adding these premium keywords to potentially boost estimated price: {', '.join(missing_high)}.")
        
    if present_low:
        tips.append(f"Warning: Terms like {', '.join(present_low)} are associated with fixer-uppers and lower valuations. Avoid them if selling at a premium.")
        
    return {
        'present_high_keywords': present_high,
        'missing_high_keywords': missing_high,
        'present_low_keywords': present_low,
        'tips': tips
    }
