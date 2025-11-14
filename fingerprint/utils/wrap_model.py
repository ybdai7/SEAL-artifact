import torch

class WrapModel():
    """
    Base model class that inherits from ModelInterface.
    This class can be used to implement common functionality for all models.
    """
    def __init__(self, model, device, accelerator=None, tokenizer=None):
        self.model = model
        self.device = device
        self.fingerprint = None
        self.accelerator = accelerator
        self.tokenizer = tokenizer
        self.pretrained_model = model.name_or_path.replace("/", "-")
        self.instruct_model = model.name_or_path.replace("/", "-")
        self.model_name = model.name_or_path.replace("/", "-")
        self.model_family = model.name_or_path.replace("/", "-")
    
    def load_model(self):
        """
        Load the model.
        """
        return self.model, self.tokenizer

    
    def generate(self, prompts, **kwargs):
        """
        Generate text for given prompts.
        
        Args:
            prompts (list): List of input prompt strings
            **kwargs: Additional generation parameters
        
        Returns:
            list: List of generated text strings
        """
        model, tokenizer = self.model, self.tokenizer
        
        # Default generation parameters
        generation_params = {
            'max_new_tokens': kwargs.get('max_new_tokens', 512),
            'temperature': kwargs.get('temperature', 0.7),
            'do_sample': kwargs.get('do_sample', True),
            'top_p': kwargs.get('top_p', 0.9),
            'top_k': kwargs.get('top_k', 50),
            'pad_token_id': tokenizer.pad_token_id,
        }

        # Tokenize input prompts
        inputs = tokenizer(
            prompts, 
            return_tensors='pt', 
            padding=True, 
            truncation=True,
            max_length=kwargs.get('max_input_length', 512),
            padding_side='left'
        )

        # Move inputs to the same device as model
        # if self.accelerator is not None:
        #     device = self.accelerator.device
        # else:
        #     device = model.device
        device = model.device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate text
        # Special handling for Gemma-2 models to avoid cache device mismatch
        model_name_lower = model.__class__.__name__.lower()
        config_name_lower = getattr(model.config, 'model_family', '').lower()
        # if "gemma" in model_name_lower or "gemma" in config_name_lower:
            # For Gemma models, disable cache to avoid device mismatch issues
            # generation_params['use_cache'] = False
        
        # with torch.no_grad():
        outputs = model.generate(
            **inputs,
            **generation_params
        )
        
        # Decode generated text
        generated_texts = []
        for i, output in enumerate(outputs):
            # Remove input tokens from output
            input_length = inputs['input_ids'][i].shape[0]
            generated_tokens = output[input_length:]
            generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            generated_texts.append(generated_text)
        
        return generated_texts
    
    def generate_logits(self, prompts, **kwargs):
        """
        Generate logits for given prompts.
        
        Args:
            prompts (list): List of input prompt strings
            **kwargs: Additional parameters
        
        Returns:
            torch.Tensor: Logits tensor of shape (batch_size, sequence_length, vocab_size)
        """
        # if self.model is None:
        model, tokenizer = self.load_model()
        
        # Tokenize input prompts
        inputs = tokenizer(
            prompts, 
            return_tensors='pt', 
            padding=True, 
            truncation=True,
            max_length=kwargs.get('max_input_length', 512)
        )
        
        # Move inputs to the same device as model
        if self.accelerator is not None:
            # When using accelerator, it handles device placement
            device = self.accelerator.device
        else:
            device = model.device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Get logits from model
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
        
        # Apply temperature if specified
        temperature = kwargs.get('temperature', 1.0)
        if temperature != 1.0:
            logits = logits / temperature
        
        return logits
    
    def set_fingerprint(self, fingerprint):
        """
        Set the fingerprint for the model.
        """
        self.fingerprint = fingerprint

    def get_fingerprint(self):
        """
        Get the fingerprint of the model.
        """
        return self.fingerprint
