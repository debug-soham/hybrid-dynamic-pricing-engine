import os
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

def generate_synthetic_data(num_samples=1000, random_seed=42):
    np.random.seed(random_seed)
    analyzer = SentimentIntensityAnalyzer()

    # Features
    sqft = np.random.randint(600, 4500, size=num_samples)
    bedrooms = np.random.randint(1, 6, size=num_samples)
    bathrooms = np.random.choice([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], size=num_samples)
    condition_rating = np.random.randint(1, 6, size=num_samples)
    neighborhood_tier = np.random.choice(['Urban', 'Suburban', 'Rural'], p=[0.4, 0.4, 0.2], size=num_samples)

    # Keywords lists
    premium_desc = [
        "Stunning luxury home with panoramic city views and premium finishes.",
        "Beautifully renovated property featuring a modern kitchen and open layout.",
        "Spacious estate in a highly coveted neighborhood with luxury upgrades.",
        "Gorgeous custom home with modern architectural details and high ceilings.",
        "Exquisite penthouse with premium design, gourmet kitchen, and private terrace."
    ]
    standard_desc = [
        "Charming and cozy house located on a quiet street with a lovely backyard.",
        "Well-maintained home featuring comfortable living spaces and decent upgrades.",
        "Classic family residence with original character and a functional layout.",
        "Comfortable mid-size house close to schools, shopping, and public transit.",
        "Decent starter home in a stable neighborhood with a nice garden area."
    ]
    fixer_desc = [
        "Great fixer-upper opportunity! Needs TLC but has excellent bones.",
        "Handyman special sold as-is on a spacious plot. Ideal investor project.",
        "Affordable vintage home that requires complete renovation throughout.",
        "Investment property needing cosmetic repairs and modernizing updates.",
        "Older house with great potential, requiring major renovation and work."
    ]

    reviews_pool = [
        # Highly positive
        ("Absolutely loved living here! The neighborhood is quiet and safe.", 0.8),
        ("Beautiful, clean, and spacious property. Highly recommended!", 0.9),
        ("Fantastic location and gorgeous design. Everything works perfectly.", 0.85),
        # Mixed / Neutral
        ("Decent place for the price. A bit noisy during rush hour.", 0.2),
        ("The location is excellent, but the rooms are slightly small.", 0.1),
        ("Okay home. Needs minor repairs, but overall we had a good experience.", 0.35),
        # Negative
        ("Terrible neighborhood, noisy street, and poor maintenance.", -0.7),
        ("Run down and dirty when we arrived. Plumbing is very old.", -0.6),
        ("Very drafty windows and loud neighbors. Do not recommend.", -0.5)
    ]

    descriptions = []
    reviews = []
    prices = []

    # Let's generate texts and target price
    for i in range(num_samples):
        # Choose description class
        desc_class = np.random.choice(['premium', 'standard', 'fixer'], p=[0.3, 0.5, 0.2])
        if desc_class == 'premium':
            desc = np.random.choice(premium_desc)
            desc_val = 60000.0  # Premium boost
        elif desc_class == 'fixer':
            desc = np.random.choice(fixer_desc)
            desc_val = -40000.0 # Fixer-upper discount
        else:
            desc = np.random.choice(standard_desc)
            desc_val = 0.0

        # Choose review snippet
        rev_idx = np.random.randint(len(reviews_pool))
        rev_text, rev_base_sentiment = reviews_pool[rev_idx]
        
        # Calculate actual VADER sentiment compound score
        sentiment_score = analyzer.polarity_scores(rev_text)['compound']

        descriptions.append(desc)
        reviews.append(rev_text)

        # Base pricing formula
        base_price = (
            120000.0
            + sqft[i] * 180.0
            + bedrooms[i] * 25000.0
            + bathrooms[i] * 20000.0
            + condition_rating[i] * 15000.0
        )

        # Location modifier
        if neighborhood_tier[i] == 'Urban':
            loc_modifier = 1.35
        elif neighborhood_tier[i] == 'Suburban':
            loc_modifier = 1.05
        else: # Rural
            loc_modifier = 0.80

        # Sentiment modifier
        # Boost up to $45,000 for high positive reviews, deduct up to $45,000 for negative
        sentiment_modifier = sentiment_score * 45000.0

        # Random noise
        noise = np.random.normal(0, 12000.0)

        # Compute price
        price = (base_price * loc_modifier) + desc_val + sentiment_modifier + noise
        prices.append(round(price, 2))

    # Construct DataFrame
    df = pd.DataFrame({
        'sqft': sqft,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'condition_rating': condition_rating,
        'neighborhood_tier': neighborhood_tier,
        'description': descriptions,
        'review_snippet': reviews,
        'price': prices
    })

    return df

if __name__ == "__main__":
    from pathlib import Path
    root_dir = Path(__file__).resolve().parents[1]

    print("Generating synthetic dataset...")
    df = generate_synthetic_data(num_samples=1200)
    
    # Ensure data directory exists
    data_dir = os.path.join(root_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    output_path = os.path.join(data_dir, "synthetic_listings.csv")
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}. Shape: {df.shape}")
