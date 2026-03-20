import torch
import numpy as np
from transformers import AutoTokenizer
from model import PersonalityPredictor

def predict_personality(texts, model_path='best_model.pt', model_name='bert-base-uncased', trait_names=None):
    """
    Predict personality traits for the given texts
    
    Args:
        texts (str or list): Input text or list of texts
        model_path (str): Path to the trained model
        model_name (str): Name of the pre-trained transformer model
        trait_names (list): List of trait names (for output labels)
        
    Returns:
        dict: Dictionary containing predictions for each trait
    """
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Convert single text to list if needed
    if isinstance(texts, str):
        texts = [texts]
    
    # Tokenize input texts
    encodings = tokenizer(
        texts,
        add_special_tokens=True,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )
    
    # Move to device
    input_ids = encodings['input_ids'].to(device)
    attention_mask = encodings['attention_mask'].to(device)
    
    # Load model
    model = PersonalityPredictor(model_name=model_name, num_labels=5)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Make predictions
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    
    # Convert to numpy array
    predictions = outputs.cpu().numpy()
    
    # Default trait names if not provided
    if trait_names is None:
        trait_names = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Neuroticism']
    
    # Create result dictionary
    results = []
    for i, text in enumerate(texts):
        result = {
            'text': text,
            'traits': {}
        }
        for j, trait in enumerate(trait_names):
            result['traits'][trait] = float(predictions[i][j])
        results.append(result)
    
    return results

def print_personality_results(results):
    """Print the personality prediction results in a readable format"""
    for i, result in enumerate(results, 1):
        print(f"\nText {i}:")
        print("-" * 50)
        print(f"{result['text']}\n")
        print("Personality Traits:")
        for trait, score in result['traits'].items():
            # Create a simple bar visualization for each trait
            bar_length = int(score * 20)  # Scale the score for visualization
            bar = '█' * bar_length + ' ' * (20 - bar_length)
            print(f"{trait:<20} {bar} {score:.2f}")
        print("\n" + "="*50)

if __name__ == "__main__":
    # Example usage
    example_texts = [
        "I love trying new things and exploring different ideas. Meeting new people energizes me and I'm always looking for new experiences.",
        "I prefer to stick to my daily routine and enjoy spending time alone with a good book. I'm very organized and detail-oriented in everything I do."
    ]
    
    results = predict_personality(example_texts)
    print_personality_results(results)
