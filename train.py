import os
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error

from data_loader import PersonalityDataset, load_dataset
from model import PersonalityPredictor

def train_epoch(model, data_loader, optimizer, device, scheduler=None):
    """Train the model for one epoch"""
    model.train()
    total_loss = 0
    
    for batch in tqdm(data_loader, desc="Training"):
        # Move batch to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        
        # Calculate loss (MSE loss for regression)
        loss = torch.nn.MSELoss()(outputs, labels)
        
        # Backward pass and optimize
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        if scheduler:
            scheduler.step()
        
        total_loss += loss.item()
    
    return total_loss / len(data_loader)

def evaluate(model, data_loader, device):
    """Evaluate the model on the validation set"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            # Move batch to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            
            # Calculate loss
            loss = torch.nn.MSELoss()(outputs, labels)
            total_loss += loss.item()
            
            # Store predictions and labels
            all_preds.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate RMSE for each trait
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    rmse = np.sqrt(mean_squared_error(all_labels, all_preds, multioutput='raw_values'))
    
    return total_loss / len(data_loader), rmse, all_preds, all_labels

def train_model(train_data, val_data, model_name='bert-base-uncased', num_epochs=3, batch_size=2, learning_rate=2e-5):
    """
    Train the personality prediction model
    
    Args:
        train_data: Training dataset
        val_data: Validation dataset
        model_name: Name of the pre-trained model
        num_epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate
        
    Returns:
        Trained model
    """
    # Get number of labels from the first sample
    num_labels = len(train_data[0]['labels'])
    
    # Initialize model
    model = PersonalityPredictor(model_name=model_name, num_labels=num_labels)
    
    # Set up data loaders
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size)
    
    # Set up optimizer and loss function
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    # Learning rate scheduler
    total_steps = len(train_loader) * num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )
    
    # Training loop
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    model.to(device)
    
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        model.train()
        total_train_loss = 0
        
        # Training
        for batch in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}', unit='batch'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            
            outputs = model(input_ids, attention_mask=attention_mask)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            total_train_loss += loss.item()
        
        # Calculate average training loss
        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Validation
        model.eval()
        total_val_loss = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(input_ids, attention_mask=attention_mask)
                loss = criterion(outputs, labels)
                total_val_loss += loss.item()
        
        avg_val_loss = total_val_loss / len(val_loader) if len(val_loader) > 0 else 0
        val_losses.append(avg_val_loss)
        
        print(f'Epoch {epoch + 1}/{num_epochs}:')
        print(f'  Training Loss: {avg_train_loss:.4f}, Validation Loss: {avg_val_loss:.4f}')
        
        # Save the best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_model.pt')
            print('  Model saved!')
    
    # Plot training curve if we have more than one epoch
    if num_epochs > 1:
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, num_epochs + 1), train_losses, label='Training Loss')
        plt.plot(range(1, num_epochs + 1), val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.savefig('training_curve.png')
    
    return model

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train personality prediction model')
    parser.add_argument('--data', type=str, default=None,
                      help='Path to the preprocessed dataset (optional)')
    parser.add_argument('--model_name', type=str, default='bert-base-uncased',
                      help='Pre-trained model name')
    parser.add_argument('--batch_size', type=int, default=2,
                      help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=3,
                      help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=2e-5,
                      help='Learning rate')
    
    args = parser.parse_args()
    
    print("Loading dataset...")
    
    # Load and prepare the dataset
    texts, labels, trait_names = load_dataset(
        args.data,
        text_column='text',
        label_columns=['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
    )
    
    print(f"Loaded {len(texts)} samples with {len(trait_names)} personality traits")
    print("Trait names:", trait_names)
    
    # Create dataset
    dataset = PersonalityDataset(texts, labels, tokenizer_name=args.model_name)
    
    # For small datasets, use leave-one-out validation
    if len(dataset) <= 5:
        print("\nUsing leave-one-out validation due to small dataset size")
        train_data = dataset
        val_data = dataset  # Will only use first sample for validation
    else:
        # For larger datasets, use 80/20 split
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_data, val_data = random_split(dataset, [train_size, val_size])
    
    print(f"\nTraining set size: {len(train_data)}")
    print(f"Validation set size: {len(val_data)}")
    
    # Train the model
    print("\nStarting training...")
    model = train_model(
        train_data,
        val_data,
        model_name=args.model_name,
        num_epochs=args.epochs,
        batch_size=min(args.batch_size, len(train_data)),  # Ensure batch size isn't larger than dataset
        learning_rate=args.lr
    )
    
    print("\nTraining completed!")
    print("Model saved as 'best_model.pt'")
    print("You can now use 'interactive_predict.py' to make predictions!")
