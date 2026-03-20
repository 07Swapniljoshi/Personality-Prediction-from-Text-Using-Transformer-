import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig

class PersonalityPredictor(nn.Module):
    def __init__(self, model_name='bert-base-uncased', num_labels=5, dropout=0.1):
        """
        Initialize the personality prediction model
        
        Args:
            model_name (str): Name of the pre-trained transformer model
            num_labels (int): Number of output labels (personality traits)
            dropout (float): Dropout probability
        """
        super(PersonalityPredictor, self).__init__()
        
        # Load pre-trained model
        self.transformer = AutoModel.from_pretrained(model_name)
        config = AutoConfig.from_pretrained(model_name)
        
        # Add dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Classifier head
        self.classifier = nn.Linear(config.hidden_size, num_labels)
        
        # Initialize weights
        self.init_weights()
    
    def forward(self, input_ids, attention_mask=None):
        """
        Forward pass
        
        Args:
            input_ids (torch.Tensor): Input token IDs
            attention_mask (torch.Tensor): Attention mask
            
        Returns:
            torch.Tensor: Model output (logits for each personality trait)
        """
        # Get transformer outputs
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Use the [CLS] token representation for classification
        pooled_output = outputs[1]  # [CLS] token
        
        # Apply dropout and classifier
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        return logits
    
    def init_weights(self):
        """Initialize weights for the classifier layer"""
        nn.init.xavier_normal_(self.classifier.weight)
        nn.init.constant_(self.classifier.bias, 0)
