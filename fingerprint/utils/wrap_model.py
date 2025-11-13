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
    
    # def generate(self, prompts, **kwargs):
    #     """
    #     Generate text for given prompts.
    #     """
    #     model, tokenizer = self.model, self.tokenizer

    #     # ---- 默认参数 ----
    #     generation_params = {
    #         'max_new_tokens': kwargs.get('max_new_tokens', 512),
    #         'temperature': kwargs.get('temperature', 0.7),
    #         'do_sample': kwargs.get('do_sample', True),
    #         'top_p': kwargs.get('top_p', 0.9),
    #         'top_k': kwargs.get('top_k', 50),
    #         # pad/eos 稍后统一设置，避免 None
    #     }

    #     # ---- 识别是否为 Gemma（含 -it）----
    #     name_or_path = str(getattr(model, 'name_or_path', '')).lower()
    #     class_name = model.__class__.__name__.lower()
    #     is_gemma = ('gemma' in name_or_path) or ('gemma' in class_name)
    #     is_gemma_it = is_gemma and ('-it' in name_or_path or getattr(tokenizer, 'chat_template', None))

    #     # ---- 组装输入：Gemma-IT 用 chat 模板；否则走普通编码 ----
    #     if is_gemma_it:
    #         # prompts: list[str] -> list[list[dict]]
    #         messages_list = [[{"role": "user", "content": p}] for p in prompts]
    #         enc = tokenizer.apply_chat_template(
    #             messages_list,
    #             add_generation_prompt=True,
    #             return_tensors='pt',
    #             padding=True,
    #             truncation=True,
    #             max_length=kwargs.get('max_input_length', 512)
    #         )
    #         # 兼容返回 tensor / dict
    #         if isinstance(enc, dict):
    #             inputs = enc
    #         else:
    #             inputs = {'input_ids': enc}
    #     else:
    #         # 基座版（包括 google/gemma-7b）
    #         inputs = tokenizer(
    #             prompts,
    #             return_tensors='pt',
    #             padding=True,
    #             truncation=True,
    #             max_length=kwargs.get('max_input_length', 512),
    #         )

    #     # ---- 移动到设备 ----
    #     device = model.device
    #     inputs = {k: v.to(device) for k, v in inputs.items()}

    #     # ---- 停止/填充 token 兜底 ----
    #     eos_id = tokenizer.eos_token_id
    #     pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    #     generation_params['eos_token_id'] = eos_id
    #     generation_params['pad_token_id'] = pad_id

    #     # ---- Gemma 的缓存兼容（你原来的特殊处理保留）----
    #     config_name_lower = str(getattr(model.config, 'model_family', '')).lower()
    #     if "gemma" in class_name or "gemma" in config_name_lower:
    #         generation_params['use_cache'] = kwargs.get('use_cache', False)

    #     # ---- 生成 ----
    #     outputs = model.generate(
    #         **inputs,
    #         **generation_params
    #     )

    #     # ---- 解码：只取新生成的部分 ----
    #     generated_texts = []
    #     input_lens = inputs['input_ids'].shape[1] if inputs['input_ids'].ndim == 2 else None
    #     for i, output in enumerate(outputs):
    #         # 更稳妥的做法：按每条输入长度裁切（考虑到 padding）
    #         in_len_i = (inputs['input_ids'][i] != pad_id).sum().item() if input_lens is not None else 0
    #         gen_tokens = output[in_len_i:]
    #         text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    #         generated_texts.append(text)

    #     return generated_texts

    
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
