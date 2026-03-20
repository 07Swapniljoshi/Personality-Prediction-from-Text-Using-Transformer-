import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import MinMaxScaler

# Mapping from MBTI to Big Five traits (simplified mapping)
# Each MBTI dimension is mapped to relevant Big Five traits with weights
MBTI_TO_BIG5 = {
    # Introversion (I) vs Extraversion (E) -> primarily maps to Extraversion
    'I': {'extraversion': 0.3, 'openness': 0.1},
    'E': {'extraversion': 0.9, 'openness': 0.2},
    
    # Intuition (N) vs Sensing (S) -> primarily maps to Openness
    'N': {'openness': 0.9, 'neuroticism': 0.1},
    'S': {'openness': 0.3, 'conscientiousness': 0.1},
    
    # Thinking (T) vs Feeling (F) -> primarily maps to Agreeableness
    'T': {'agreeableness': 0.3, 'neuroticism': 0.1},
    'F': {'agreeableness': 0.9, 'extraversion': 0.1},
    
    # Judging (J) vs Perceiving (P) -> primarily maps to Conscientiousness
    'J': {'conscientiousness': 0.9, 'neuroticism': -0.1},
    'P': {'conscientiousness': 0.3, 'openness': 0.1}
}

def preprocess_text(text):
    """Clean and preprocess the text data"""
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs, special characters, and extra spaces
    text = re.sub(r'http\S+|www.\S+', '', text)  # URLs
    text = re.sub(r'[^\w\s]', '', text)  # Special characters
    text = re.sub(r'\s+', ' ', text).strip()  # Extra spaces
    
    return text

def mbti_to_big5(mbti_type):
    """Convert MBTI type to Big Five personality scores"""
    # Initialize Big Five scores
    big5 = {
        'openness': 0.5,  # Default middle value
        'conscientiousness': 0.5,
        'extraversion': 0.5,
        'agreeableness': 0.5,
        'neuroticism': 0.5
    }
    
    # Update scores based on MBTI dimensions
    for i, dim in enumerate(mbti_type):
        if dim in MBTI_TO_BIG5:
            for trait, weight in MBTI_TO_BIG5[dim].items():
                big5[trait] += weight
    
    # Normalize scores to 0-1 range
    for trait in big5:
        big5[trait] = max(0, min(1, big5[trait]))
    
    return big5

def process_dataset(input_file, output_file, sample_size=5000):
    """Process the MBTI dataset and save in Big Five format"""
    # Read the dataset
    df = pd.read_csv(input_file)
    
    # Sample the dataset if it's too large
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
    
    # Preprocess text
    print("Preprocessing text data...")
    df['processed_text'] = df['posts'].apply(preprocess_text)
    
    # Convert MBTI to Big Five
    print("Converting MBTI to Big Five traits...")
    big5_scores = df['type'].apply(lambda x: pd.Series(mbti_to_big5(x)))
    
    # Combine text and Big Five scores
    result = pd.concat([df['processed_text'], big5_scores], axis=1)
    result.columns = ['text', 'openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
    
    # Save to CSV
    result.to_csv(output_file, index=False)
    print(f"Processed data saved to {output_file}")
    print(f"Total samples: {len(result)}")
    
    # Print sample of the processed data
    print("\nSample of processed data:")
    print(result.head())

if __name__ == "__main__":
    # Update these paths as needed
    input_file = "mbti_data.csv"  # Original MBTI dataset
    output_file = "personality_dataset.csv"  # Processed output
    
    process_dataset(input_file, output_file)
