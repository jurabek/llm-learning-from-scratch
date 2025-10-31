# LLM Projects Implementation Guide
*Detailed code scaffolding and technical specifications*

## Project 1: LLM Playground - Implementation Details

### Core Architecture

```python
# project_structure.py
"""
llm-playground/
├── src/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── transformer.py      # Core transformer implementation
│   │   ├── gpt.py             # GPT model variants
│   │   ├── generation.py      # Text generation algorithms
│   │   └── tokenizer.py       # Custom tokenizer
│   ├── training/
│   │   ├── __init__.py
│   │   ├── pretrain.py        # Pre-training loop
│   │   ├── finetune.py        # SFT implementation
│   │   ├── rlhf.py            # RLHF components
│   │   └── datasets.py        # Data loaders
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py         # Evaluation metrics
│   │   ├── benchmarks.py      # Benchmark runners
│   │   └── visualize.py       # Visualization tools
│   ├── ui/
│   │   ├── __init__.py
│   │   ├── app.py            # Gradio/Streamlit app
│   │   ├── components.py     # UI components
│   │   └── callbacks.py      # Event handlers
│   └── utils/
│       ├── __init__.py
│       ├── config.py         # Configuration management
│       ├── logging_utils.py  # Logging setup
│       └── data_utils.py     # Data processing utilities
├── data/
│   ├── raw/                  # Raw datasets
│   ├── processed/            # Processed data
│   └── models/              # Saved models
├── configs/
│   ├── model_configs.yaml   # Model configurations
│   ├── training_configs.yaml # Training parameters
│   └── generation_configs.yaml # Generation settings
├── tests/
│   ├── test_models.py
│   ├── test_generation.py
│   └── test_tokenizer.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_evaluation.ipynb
├── requirements.txt
├── setup.py
└── README.md
"""

# src/models/transformer.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        
        # Linear transformations and split into heads
        Q = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.d_k)
        K = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.d_k)
        V = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.d_k)
        
        # Transpose for attention computation
        Q = Q.transpose(1, 2)  # (batch, n_heads, seq_len, d_k)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        context = torch.matmul(attn_weights, V)
        
        # Reshape and apply output projection
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        output = self.W_o(context)
        
        return output, attn_weights

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # Self-attention with residual connection
        attn_output, attn_weights = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward with residual connection
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        
        return x, attn_weights

# src/models/gpt.py
class GPTModel(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_heads=8, 
                 n_layers=6, d_ff=2048, max_len=512, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        self._init_weights()
    
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, input_ids, attention_mask=None):
        batch_size, seq_len = input_ids.shape
        
        # Token and position embeddings
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(positions)
        
        x = self.dropout(tok_emb + pos_emb)
        
        # Create causal mask
        if attention_mask is None:
            attention_mask = torch.tril(
                torch.ones(seq_len, seq_len, device=input_ids.device)
            ).unsqueeze(0).unsqueeze(0)
        
        # Pass through transformer layers
        attention_weights = []
        for layer in self.layers:
            x, attn = layer(x, attention_mask)
            attention_weights.append(attn)
        
        x = self.norm(x)
        logits = self.output_projection(x)
        
        return logits, attention_weights

# src/models/generation.py
import torch
import torch.nn.functional as F
from typing import Optional, List, Tuple

class TextGenerator:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        
    def generate(
        self,
        prompt: str,
        max_length: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        num_beams: int = 1,
        do_sample: bool = True,
        repetition_penalty: float = 1.0
    ) -> str:
        """
        Generate text using various decoding strategies
        """
        self.model.eval()
        
        # Tokenize prompt
        input_ids = self.tokenizer.encode(prompt)
        input_ids = torch.tensor([input_ids])
        
        if num_beams > 1:
            return self._beam_search(input_ids, max_length, num_beams)
        
        generated = input_ids
        past_tokens = []
        
        with torch.no_grad():
            for _ in range(max_length):
                logits, _ = self.model(generated)
                next_token_logits = logits[0, -1, :]
                
                # Apply repetition penalty
                if repetition_penalty != 1.0:
                    for token_id in past_tokens:
                        next_token_logits[token_id] /= repetition_penalty
                
                # Apply temperature
                next_token_logits = next_token_logits / temperature
                
                if do_sample:
                    # Apply top-k filtering
                    if top_k is not None:
                        next_token_logits = self._top_k_filtering(
                            next_token_logits, top_k
                        )
                    
                    # Apply top-p (nucleus) filtering
                    if top_p is not None:
                        next_token_logits = self._top_p_filtering(
                            next_token_logits, top_p
                        )
                    
                    # Sample from distribution
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    # Greedy decoding
                    next_token = torch.argmax(next_token_logits, dim=-1)
                
                # Append token and check for EOS
                generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)
                past_tokens.append(next_token.item())
                
                if next_token.item() == self.tokenizer.eos_token_id:
                    break
        
        return self.tokenizer.decode(generated[0].tolist())
    
    def _top_k_filtering(self, logits, top_k):
        """Filter logits to keep only top k tokens"""
        if top_k == 0:
            return logits
        
        values, indices = torch.topk(logits, top_k)
        min_value = values[-1]
        logits[logits < min_value] = float('-inf')
        return logits
    
    def _top_p_filtering(self, logits, top_p):
        """Filter logits using nucleus (top-p) filtering"""
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        
        # Find cutoff index
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        
        # Scatter sorted tensors to original indexing
        indices_to_remove = sorted_indices_to_remove.scatter(
            0, sorted_indices, sorted_indices_to_remove
        )
        logits[indices_to_remove] = float('-inf')
        return logits
    
    def _beam_search(self, input_ids, max_length, num_beams):
        """Implement beam search decoding"""
        batch_size = input_ids.shape[0]
        
        # Initialize beams
        beam_scores = torch.zeros(batch_size * num_beams)
        beam_scores[1:] = -1e9  # Set all beams except first to -inf
        
        # Expand input for all beams
        input_ids = input_ids.repeat_interleave(num_beams, dim=0)
        
        for step in range(max_length):
            logits, _ = self.model(input_ids)
            next_token_logits = logits[:, -1, :]
            
            # Calculate scores for all possible next tokens
            next_scores = F.log_softmax(next_token_logits, dim=-1)
            next_scores = next_scores + beam_scores.unsqueeze(-1)
            next_scores = next_scores.view(batch_size, -1)
            
            # Select top k candidates
            next_scores, next_tokens = torch.topk(
                next_scores, 2 * num_beams, dim=1, largest=True, sorted=True
            )
            
            # Reconstruct beams
            next_batch_beam = []
            for batch_idx in range(batch_size):
                next_sent_beam = []
                for beam_token_rank in range(2 * num_beams):
                    beam_token_id = next_tokens[batch_idx, beam_token_rank]
                    beam_token_score = next_scores[batch_idx, beam_token_rank]
                    beam_id = beam_token_id // self.tokenizer.vocab_size
                    token_id = beam_token_id % self.tokenizer.vocab_size
                    
                    next_sent_beam.append((
                        beam_token_score,
                        token_id,
                        beam_id
                    ))
                    
                    if len(next_sent_beam) == num_beams:
                        break
                
                next_batch_beam.extend(next_sent_beam)
            
            # Update input_ids with selected beams
            beam_scores = torch.tensor([x[0] for x in next_batch_beam])
            beam_tokens = torch.tensor([x[1] for x in next_batch_beam])
            beam_idx = torch.tensor([x[2] for x in next_batch_beam])
            
            input_ids = torch.cat([
                input_ids[beam_idx, :],
                beam_tokens.unsqueeze(1)
            ], dim=-1)
            
            # Check for EOS in all beams
            if all(token.item() == self.tokenizer.eos_token_id 
                   for token in beam_tokens):
                break
        
        # Select best beam
        best_beam_idx = torch.argmax(beam_scores)
        best_sequence = input_ids[best_beam_idx]
        
        return self.tokenizer.decode(best_sequence.tolist())

# src/ui/app.py
import gradio as gr
import torch
from models.gpt import GPTModel
from models.generation import TextGenerator
from evaluation.metrics import calculate_perplexity, calculate_bleu
import plotly.graph_objects as go

class LLMPlaygroundApp:
    def __init__(self):
        self.models = {}
        self.generators = {}
        self.current_model = None
        
    def load_model(self, model_name, model_path):
        """Load a model from checkpoint"""
        checkpoint = torch.load(model_path, map_location='cpu')
        model = GPTModel(**checkpoint['config'])
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        self.models[model_name] = model
        tokenizer = checkpoint.get('tokenizer')  # Load tokenizer
        self.generators[model_name] = TextGenerator(model, tokenizer)
        
        return f"Model {model_name} loaded successfully!"
    
    def generate_text(
        self, 
        model_name, 
        prompt, 
        max_length, 
        temperature, 
        top_k, 
        top_p,
        num_beams,
        repetition_penalty
    ):
        """Generate text with selected model and parameters"""
        if model_name not in self.generators:
            return "Please load a model first!"
        
        generator = self.generators[model_name]
        
        # Generate text
        output = generator.generate(
            prompt=prompt,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k if top_k > 0 else None,
            top_p=top_p if top_p < 1.0 else None,
            num_beams=num_beams,
            do_sample=temperature > 0,
            repetition_penalty=repetition_penalty
        )
        
        return output
    
    def compare_models(self, prompt, model_names, **generation_kwargs):
        """Compare outputs from multiple models"""
        results = {}
        for model_name in model_names:
            if model_name in self.generators:
                output = self.generate_text(model_name, prompt, **generation_kwargs)
                results[model_name] = output
        return results
    
    def visualize_attention(self, model_name, text):
        """Create attention heatmap visualization"""
        if model_name not in self.models:
            return None
        
        model = self.models[model_name]
        tokenizer = self.generators[model_name].tokenizer
        
        # Get attention weights
        input_ids = torch.tensor([tokenizer.encode(text)])
        with torch.no_grad():
            _, attention_weights = model(input_ids)
        
        # Create heatmap for last layer
        last_layer_attention = attention_weights[-1][0].mean(dim=0).cpu().numpy()
        
        tokens = tokenizer.tokenize(text)
        
        fig = go.Figure(data=go.Heatmap(
            z=last_layer_attention,
            x=tokens,
            y=tokens,
            colorscale='Viridis'
        ))
        
        fig.update_layout(
            title="Attention Weights Visualization",
            xaxis_title="Keys",
            yaxis_title="Queries"
        )
        
        return fig
    
    def create_interface(self):
        """Create Gradio interface"""
        with gr.Blocks(title="LLM Playground") as interface:
            gr.Markdown("# 🤖 LLM Playground")
            
            with gr.Tab("Model Loading"):
                with gr.Row():
                    model_name_input = gr.Textbox(
                        label="Model Name",
                        placeholder="my_gpt_model"
                    )
                    model_path_input = gr.Textbox(
                        label="Model Path",
                        placeholder="/path/to/checkpoint.pt"
                    )
                    load_btn = gr.Button("Load Model")
                
                load_output = gr.Textbox(label="Status")
                
                load_btn.click(
                    fn=self.load_model,
                    inputs=[model_name_input, model_path_input],
                    outputs=load_output
                )
            
            with gr.Tab("Text Generation"):
                with gr.Row():
                    with gr.Column(scale=3):
                        model_dropdown = gr.Dropdown(
                            choices=list(self.models.keys()),
                            label="Select Model",
                            interactive=True
                        )
                        prompt_input = gr.Textbox(
                            label="Prompt",
                            placeholder="Enter your prompt here...",
                            lines=3
                        )
                    
                    with gr.Column(scale=2):
                        max_length_slider = gr.Slider(
                            minimum=10, maximum=500, value=100, step=10,
                            label="Max Length"
                        )
                        temperature_slider = gr.Slider(
                            minimum=0.1, maximum=2.0, value=1.0, step=0.1,
                            label="Temperature"
                        )
                        top_k_slider = gr.Slider(
                            minimum=0, maximum=100, value=50, step=5,
                            label="Top-K (0 = disabled)"
                        )
                        top_p_slider = gr.Slider(
                            minimum=0.1, maximum=1.0, value=0.95, step=0.05,
                            label="Top-P (Nucleus)"
                        )
                        num_beams_slider = gr.Slider(
                            minimum=1, maximum=10, value=1, step=1,
                            label="Num Beams"
                        )
                        repetition_penalty_slider = gr.Slider(
                            minimum=1.0, maximum=2.0, value=1.0, step=0.1,
                            label="Repetition Penalty"
                        )
                
                generate_btn = gr.Button("Generate", variant="primary")
                output_text = gr.Textbox(label="Generated Text", lines=10)
                
                generate_btn.click(
                    fn=self.generate_text,
                    inputs=[
                        model_dropdown, prompt_input, max_length_slider,
                        temperature_slider, top_k_slider, top_p_slider,
                        num_beams_slider, repetition_penalty_slider
                    ],
                    outputs=output_text
                )
            
            with gr.Tab("Model Comparison"):
                gr.Markdown("### Compare Multiple Models")
                
                comparison_prompt = gr.Textbox(
                    label="Prompt for Comparison",
                    lines=3
                )
                
                model_checkboxes = gr.CheckboxGroup(
                    choices=list(self.models.keys()),
                    label="Select Models to Compare"
                )
                
                compare_btn = gr.Button("Compare Models")
                
                comparison_outputs = gr.JSON(label="Comparison Results")
                
                compare_btn.click(
                    fn=self.compare_models,
                    inputs=[comparison_prompt, model_checkboxes],
                    outputs=comparison_outputs
                )
            
            with gr.Tab("Attention Visualization"):
                gr.Markdown("### Visualize Attention Weights")
                
                vis_model_dropdown = gr.Dropdown(
                    choices=list(self.models.keys()),
                    label="Select Model"
                )
                
                vis_text_input = gr.Textbox(
                    label="Text to Analyze",
                    placeholder="Enter text to visualize attention..."
                )
                
                visualize_btn = gr.Button("Visualize Attention")
                
                attention_plot = gr.Plot(label="Attention Heatmap")
                
                visualize_btn.click(
                    fn=self.visualize_attention,
                    inputs=[vis_model_dropdown, vis_text_input],
                    outputs=attention_plot
                )
        
        return interface

# src/evaluation/metrics.py
import torch
import numpy as np
from typing import List, Optional
from nltk.translate.bleu_score import sentence_bleu
from collections import Counter
import math

def calculate_perplexity(model, data_loader, device='cpu'):
    """Calculate perplexity on a dataset"""
    model.eval()
    model.to(device)
    
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            attention_mask = batch.get('attention_mask')
            
            logits, _ = model(input_ids, attention_mask)
            
            # Calculate cross-entropy loss
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
                reduction='sum'
            )
            
            total_loss += loss.item()
            total_tokens += (labels != -100).sum().item()
    
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    
    return perplexity

def calculate_bleu(predictions: List[str], references: List[str]) -> float:
    """Calculate BLEU score for generated text"""
    scores = []
    
    for pred, ref in zip(predictions, references):
        # Tokenize (simple split)
        pred_tokens = pred.split()
        ref_tokens = ref.split()
        
        # Calculate BLEU
        score = sentence_bleu([ref_tokens], pred_tokens)
        scores.append(score)
    
    return np.mean(scores)

def calculate_generation_metrics(
    model,
    generator,
    test_prompts: List[str],
    reference_completions: Optional[List[str]] = None,
    max_length: int = 100
) -> dict:
    """Calculate various generation metrics"""
    
    metrics = {
        'avg_generation_time': [],
        'avg_tokens_per_second': [],
        'diversity_score': [],
        'repetition_rate': []
    }
    
    import time
    
    generated_texts = []
    
    for prompt in test_prompts:
        start_time = time.time()
        
        # Generate text
        generated = generator.generate(
            prompt=prompt,
            max_length=max_length,
            temperature=1.0,
            do_sample=True
        )
        
        generation_time = time.time() - start_time
        
        # Calculate metrics
        tokens = generated.split()
        num_tokens = len(tokens)
        
        metrics['avg_generation_time'].append(generation_time)
        metrics['avg_tokens_per_second'].append(num_tokens / generation_time)
        
        # Calculate repetition rate
        token_counts = Counter(tokens)
        repetition_rate = sum(count - 1 for count in token_counts.values()) / num_tokens
        metrics['repetition_rate'].append(repetition_rate)
        
        generated_texts.append(generated)
    
    # Calculate diversity (unique n-grams)
    all_bigrams = []
    all_trigrams = []
    
    for text in generated_texts:
        tokens = text.split()
        bigrams = [f"{tokens[i]} {tokens[i+1]}" 
                   for i in range(len(tokens)-1)]
        trigrams = [f"{tokens[i]} {tokens[i+1]} {tokens[i+2]}" 
                    for i in range(len(tokens)-2)]
        all_bigrams.extend(bigrams)
        all_trigrams.extend(trigrams)
    
    diversity_2 = len(set(all_bigrams)) / len(all_bigrams) if all_bigrams else 0
    diversity_3 = len(set(all_trigrams)) / len(all_trigrams) if all_trigrams else 0
    
    # Aggregate metrics
    final_metrics = {
        'avg_generation_time': np.mean(metrics['avg_generation_time']),
        'avg_tokens_per_second': np.mean(metrics['avg_tokens_per_second']),
        'diversity_score_2gram': diversity_2,
        'diversity_score_3gram': diversity_3,
        'avg_repetition_rate': np.mean(metrics['repetition_rate'])
    }
    
    # Calculate BLEU if references provided
    if reference_completions:
        bleu_score = calculate_bleu(generated_texts, reference_completions)
        final_metrics['bleu_score'] = bleu_score
    
    return final_metrics

# requirements.txt
"""
torch>=2.0.0
transformers>=4.30.0
tokenizers>=0.13.0
datasets>=2.13.0
numpy>=1.24.0
gradio>=3.35.0
streamlit>=1.24.0
plotly>=5.14.0
scikit-learn>=1.3.0
nltk>=3.8.0
tqdm>=4.65.0
pyyaml>=6.0
pytest>=7.4.0
black>=23.3.0
"""

# configs/model_configs.yaml
"""
gpt_small:
  vocab_size: 50257
  d_model: 512
  n_heads: 8
  n_layers: 6
  d_ff: 2048
  max_len: 512
  dropout: 0.1

gpt_medium:
  vocab_size: 50257
  d_model: 768
  n_heads: 12
  n_layers: 12
  d_ff: 3072
  max_len: 1024
  dropout: 0.1

gpt_large:
  vocab_size: 50257
  d_model: 1024
  n_heads: 16
  n_layers: 24
  d_ff: 4096
  max_len: 1024
  dropout: 0.1
"""

# configs/training_configs.yaml
"""
pretrain:
  batch_size: 32
  learning_rate: 3e-4
  warmup_steps: 1000
  total_steps: 100000
  gradient_accumulation_steps: 4
  gradient_clipping: 1.0
  save_every: 5000
  eval_every: 1000
  
finetune:
  batch_size: 16
  learning_rate: 1e-4
  epochs: 3
  warmup_ratio: 0.1
  gradient_accumulation_steps: 2
  gradient_clipping: 1.0
"""

# configs/generation_configs.yaml
"""
default:
  max_length: 100
  temperature: 1.0
  top_k: 50
  top_p: 0.95
  num_beams: 1
  repetition_penalty: 1.0
  do_sample: true

creative:
  max_length: 200
  temperature: 1.2
  top_k: 100
  top_p: 0.98
  num_beams: 1
  repetition_penalty: 1.1
  do_sample: true

factual:
  max_length: 150
  temperature: 0.7
  top_k: 30
  top_p: 0.9
  num_beams: 3
  repetition_penalty: 1.2
  do_sample: false
"""
```

---

## Project 2: Ask-the-Web Agent - Implementation Details

```python
# Project Structure
"""
web-agent/
├── src/
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py        # Base agent class
│   │   ├── react_agent.py       # ReACT implementation
│   │   ├── planner_agent.py     # Planning agent
│   │   └── web_agent.py         # Main web intelligence agent
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── base_tool.py         # Tool interface
│   │   ├── web_search.py        # Search tool
│   │   ├── web_scraper.py       # Scraping tool
│   │   ├── calculator.py        # Math tool
│   │   ├── wikipedia.py         # Wikipedia tool
│   │   └── tool_registry.py     # Tool management
│   ├── memory/
│   │   ├── __init__.py
│   │   ├── conversation.py      # Conversation memory
│   │   ├── knowledge_base.py    # Knowledge storage
│   │   └── vector_store.py      # Vector memory
│   ├── synthesis/
│   │   ├── __init__.py
│   │   ├── answer_generator.py  # Answer synthesis
│   │   ├── citation_manager.py  # Citation handling
│   │   └── fact_checker.py      # Fact verification
│   ├── api/
│   │   ├── __init__.py
│   │   ├── app.py              # FastAPI application
│   │   ├── routes.py           # API routes
│   │   ├── models.py           # Pydantic models
│   │   └── websocket.py        # Real-time updates
│   └── frontend/
│       ├── components/         # React components
│       ├── pages/             # Next.js pages
│       └── styles/            # CSS modules
├── tests/
├── docker/
├── .env.example
└── README.md
"""

# src/agents/base_agent.py
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import logging
from enum import Enum

class AgentState(Enum):
    IDLE = "idle"
    THINKING = "thinking"
    ACTING = "acting"
    OBSERVING = "observing"
    COMPLETE = "complete"
    ERROR = "error"

@dataclass
class AgentMemory:
    conversation_history: List[Dict[str, Any]]
    action_history: List[Dict[str, Any]]
    observations: List[Dict[str, Any]]
    current_plan: Optional[List[str]] = None
    
class BaseAgent(ABC):
    def __init__(self, llm, tools=None, memory=None, config=None):
        self.llm = llm
        self.tools = tools or {}
        self.memory = memory or AgentMemory([], [], [])
        self.config = config or {}
        self.state = AgentState.IDLE
        self.logger = logging.getLogger(self.__class__.__name__)
    
    @abstractmethod
    async def think(self, input_text: str) -> str:
        """Generate thoughts about the input"""
        pass
    
    @abstractmethod
    async def act(self, thought: str) -> Dict[str, Any]:
        """Decide and execute an action based on thought"""
        pass
    
    @abstractmethod
    async def observe(self, action_result: Any) -> str:
        """Process the result of an action"""
        pass
    
    async def run(self, input_text: str, max_steps: int = 10) -> str:
        """Main agent loop"""
        self.state = AgentState.THINKING
        self.memory.conversation_history.append({"role": "user", "content": input_text})
        
        for step in range(max_steps):
            try:
                # Think
                thought = await self.think(input_text)
                self.logger.info(f"Step {step + 1} - Thought: {thought}")
                
                # Check if task is complete
                if self._is_complete(thought):
                    self.state = AgentState.COMPLETE
                    return self._extract_final_answer(thought)
                
                # Act
                self.state = AgentState.ACTING
                action_result = await self.act(thought)
                self.memory.action_history.append(action_result)
                
                # Observe
                self.state = AgentState.OBSERVING
                observation = await self.observe(action_result)
                self.memory.observations.append({"step": step, "observation": observation})
                
                # Update input for next iteration
                input_text = self._update_context(input_text, thought, observation)
                
            except Exception as e:
                self.logger.error(f"Error in step {step + 1}: {str(e)}")
                self.state = AgentState.ERROR
                return f"Error occurred: {str(e)}"
        
        return "Max steps reached. Task incomplete."
    
    def _is_complete(self, thought: str) -> bool:
        """Check if the task is complete"""
        completion_indicators = ["Final Answer:", "Task Complete:", "DONE:"]
        return any(indicator in thought for indicator in completion_indicators)
    
    def _extract_final_answer(self, thought: str) -> str:
        """Extract the final answer from thought"""
        for indicator in ["Final Answer:", "Task Complete:", "DONE:"]:
            if indicator in thought:
                return thought.split(indicator)[1].strip()
        return thought
    
    def _update_context(self, input_text: str, thought: str, observation: str) -> str:
        """Update context for next iteration"""
        return f"{input_text}\nThought: {thought}\nObservation: {observation}"

# src/agents/react_agent.py
import re
from typing import Dict, Any
from agents.base_agent import BaseAgent

class ReACTAgent(BaseAgent):
    """
    Implementation of ReACT (Reasoning and Acting) agent
    """
    
    def __init__(self, llm, tools=None, memory=None, config=None):
        super().__init__(llm, tools, memory, config)
        self.react_prompt_template = """
You are a ReACT agent that must answer the following question/task: {input}

You have access to the following tools:
{tools_description}

Use the following format:
Thought: Think about what you need to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Previous conversation:
{history}

Begin! Remember to be thorough in your reasoning.

Question: {input}
Thought: """
    
    async def think(self, input_text: str) -> str:
        """Generate reasoning about the current state"""
        tools_description = self._format_tools_description()
        tool_names = ", ".join(self.tools.keys())
        history = self._format_history()
        
        prompt = self.react_prompt_template.format(
            input=input_text,
            tools_description=tools_description,
            tool_names=tool_names,
            history=history
        )
        
        response = await self.llm.generate(prompt)
        return response
    
    async def act(self, thought: str) -> Dict[str, Any]:
        """Parse thought and execute action"""
        action_pattern = r"Action: (.*?)\nAction Input: (.*?)(?:\n|$)"
        match = re.search(action_pattern, thought, re.DOTALL)
        
        if not match:
            return {"error": "Could not parse action from thought"}
        
        action_name = match.group(1).strip()
        action_input = match.group(2).strip()
        
        if action_name not in self.tools:
            return {"error": f"Tool '{action_name}' not found"}
        
        try:
            tool = self.tools[action_name]
            result = await tool.execute(action_input)
            return {
                "tool": action_name,
                "input": action_input,
                "output": result
            }
        except Exception as e:
            return {"error": f"Tool execution failed: {str(e)}"}
    
    async def observe(self, action_result: Any) -> str:
        """Process action result into observation"""
        if "error" in action_result:
            return f"Error: {action_result['error']}"
        
        return f"Tool '{action_result['tool']}' returned: {action_result['output']}"
    
    def _format_tools_description(self) -> str:
        """Format tool descriptions for prompt"""
        descriptions = []
        for name, tool in self.tools.items():
            descriptions.append(f"- {name}: {tool.description}")
        return "\n".join(descriptions)
    
    def _format_history(self) -> str:
        """Format conversation history"""
        history = []
        for item in self.memory.conversation_history[-5:]:  # Last 5 items
            history.append(f"{item['role']}: {item['content']}")
        return "\n".join(history)

# src/tools/base_tool.py
from abc import ABC, abstractmethod
from typing import Any, Dict, List
from pydantic import BaseModel, Field

class ToolParameter(BaseModel):
    name: str
    type: str
    description: str
    required: bool = True
    default: Any = None

class BaseTool(ABC):
    def __init__(self):
        self.name = self.__class__.__name__
        self.description = self.__doc__ or "No description provided"
        
    @abstractmethod
    async def execute(self, *args, **kwargs) -> Any:
        """Execute the tool with given parameters"""
        pass
    
    @property
    @abstractmethod
    def parameters(self) -> List[ToolParameter]:
        """Define tool parameters"""
        pass
    
    def validate_parameters(self, params: Dict[str, Any]) -> bool:
        """Validate input parameters"""
        required_params = [p.name for p in self.parameters if p.required]
        for param in required_params:
            if param not in params:
                raise ValueError(f"Missing required parameter: {param}")
        return True
    
    def format_for_llm(self) -> Dict[str, Any]:
        """Format tool information for LLM consumption"""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": [p.dict() for p in self.parameters]
        }

# src/tools/web_search.py
import aiohttp
import asyncio
from typing import List, Dict, Any
from tools.base_tool import BaseTool, ToolParameter
import os

class WebSearchTool(BaseTool):
    """Search the web for information using search APIs"""
    
    def __init__(self, api_key: str = None):
        super().__init__()
        self.api_key = api_key or os.getenv("SEARCH_API_KEY")
        self.base_url = "https://api.bing.microsoft.com/v7.0/search"
        
    @property
    def parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="query",
                type="string",
                description="The search query",
                required=True
            ),
            ToolParameter(
                name="num_results",
                type="integer",
                description="Number of results to return",
                required=False,
                default=5
            )
        ]
    
    async def execute(self, query: str, num_results: int = 5) -> List[Dict[str, Any]]:
        """Execute web search"""
        headers = {"Ocp-Apim-Subscription-Key": self.api_key}
        params = {"q": query, "count": num_results}
        
        async with aiohttp.ClientSession() as session:
            async with session.get(
                self.base_url,
                headers=headers,
                params=params
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    return self._parse_results(data)
                else:
                    raise Exception(f"Search failed with status {response.status}")
    
    def _parse_results(self, data: Dict) -> List[Dict[str, Any]]:
        """Parse search results"""
        results = []
        
        if "webPages" in data and "value" in data["webPages"]:
            for item in data["webPages"]["value"]:
                results.append({
                    "title": item.get("name", ""),
                    "url": item.get("url", ""),
                    "snippet": item.get("snippet", ""),
                    "display_url": item.get("displayUrl", "")
                })
        
        return results

# src/tools/web_scraper.py
from bs4 import BeautifulSoup
import aiohttp
from typing import Dict, Any, List, Optional
from tools.base_tool import BaseTool, ToolParameter
import re

class WebScraperTool(BaseTool):
    """Extract content from web pages"""
    
    @property
    def parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="url",
                type="string",
                description="URL to scrape",
                required=True
            ),
            ToolParameter(
                name="extract_type",
                type="string",
                description="Type of content to extract: 'text', 'links', 'all'",
                required=False,
                default="text"
            )
        ]
    
    async def execute(self, url: str, extract_type: str = "text") -> Dict[str, Any]:
        """Scrape web page content"""
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                if response.status != 200:
                    raise Exception(f"Failed to fetch {url}: {response.status}")
                
                html = await response.text()
                soup = BeautifulSoup(html, 'html.parser')
                
                result = {"url": url}
                
                if extract_type in ["text", "all"]:
                    result["text"] = self._extract_text(soup)
                
                if extract_type in ["links", "all"]:
                    result["links"] = self._extract_links(soup, url)
                
                result["title"] = soup.title.string if soup.title else ""
                result["meta_description"] = self._extract_meta_description(soup)
                
                return result
    
    def _extract_text(self, soup: BeautifulSoup) -> str:
        """Extract readable text from HTML"""
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Get text and clean it
        text = soup.get_text()
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        # Limit text length
        max_length = 5000
        if len(text) > max_length:
            text = text[:max_length] + "..."
        
        return text
    
    def _extract_links(self, soup: BeautifulSoup, base_url: str) -> List[Dict[str, str]]:
        """Extract all links from page"""
        links = []
        for link in soup.find_all('a', href=True):
            href = link['href']
            # Make relative links absolute
            if not href.startswith(('http://', 'https://')):
                from urllib.parse import urljoin
                href = urljoin(base_url, href)
            
            links.append({
                "text": link.get_text(strip=True),
                "href": href
            })
        
        return links[:50]  # Limit to 50 links
    
    def _extract_meta_description(self, soup: BeautifulSoup) -> str:
        """Extract meta description"""
        meta = soup.find('meta', attrs={'name': 'description'})
        if meta:
            return meta.get('content', '')
        return ''

# src/synthesis/answer_generator.py
from typing import List, Dict, Any, Optional
import re

class AnswerSynthesizer:
    def __init__(self, llm):
        self.llm = llm
        
    async def synthesize(
        self,
        query: str,
        search_results: List[Dict[str, Any]],
        context: Optional[str] = None
    ) -> Dict[str, Any]:
        """Synthesize answer from multiple sources"""
        
        # Prepare source documents
        sources = self._prepare_sources(search_results)
        
        # Generate synthesis prompt
        prompt = self._create_synthesis_prompt(query, sources, context)
        
        # Generate answer
        response = await self.llm.generate(prompt)
        
        # Extract and format answer with citations
        answer = self._format_answer_with_citations(response, search_results)
        
        # Verify facts
        verified_answer = await self._verify_facts(answer, sources)
        
        return {
            "answer": verified_answer,
            "sources": search_results[:5],  # Top 5 sources
            "confidence": self._calculate_confidence(search_results)
        }
    
    def _prepare_sources(self, search_results: List[Dict[str, Any]]) -> str:
        """Prepare source documents for synthesis"""
        sources = []
        for i, result in enumerate(search_results[:10]):  # Use top 10 results
            source_text = f"[Source {i+1}] {result.get('title', 'Untitled')}\n"
            source_text += f"URL: {result.get('url', 'N/A')}\n"
            source_text += f"Content: {result.get('snippet', result.get('text', ''))}\n"
            sources.append(source_text)
        
        return "\n---\n".join(sources)
    
    def _create_synthesis_prompt(
        self,
        query: str,
        sources: str,
        context: Optional[str]
    ) -> str:
        """Create prompt for answer synthesis"""
        
        prompt = f"""
You are a helpful AI assistant that provides accurate, well-sourced answers.
        
Question: {query}

Available Sources:
{sources}

{f"Additional Context: {context}" if context else ""}

Instructions:
1. Synthesize a comprehensive answer using the provided sources
2. Cite sources using [Source N] notation
3. Be factual and avoid speculation
4. If sources conflict, mention the disagreement
5. If information is insufficient, acknowledge limitations

Please provide a well-structured answer with proper citations.
"""
        return prompt
    
    def _format_answer_with_citations(
        self,
        response: str,
        search_results: List[Dict[str, Any]]
    ) -> str:
        """Format answer with proper citations"""
        
        # Replace [Source N] with actual URLs
        formatted = response
        
        for i, result in enumerate(search_results[:10]):
            source_marker = f"[Source {i+1}]"
            if source_marker in formatted:
                url = result.get('url', '#')
                title = result.get('title', 'Source')
                citation = f"[{title}]({url})"
                formatted = formatted.replace(source_marker, citation)
        
        return formatted
    
    async def _verify_facts(self, answer: str, sources: str) -> str:
        """Verify facts in the answer against sources"""
        
        verification_prompt = f"""
Review this answer for accuracy against the sources:

Answer: {answer}

Sources: {sources}

Check for:
1. Factual accuracy
2. Proper attribution
3. No hallucinations or unsupported claims

If any issues found, provide corrected version. Otherwise, return the original answer.
"""
        
        verified = await self.llm.generate(verification_prompt)
        return verified
    
    def _calculate_confidence(self, search_results: List[Dict[str, Any]]) -> float:
        """Calculate confidence score based on source quality and agreement"""
        
        if not search_results:
            return 0.0
        
        # Simple confidence calculation
        # In production, use more sophisticated metrics
        base_confidence = min(len(search_results) / 10, 1.0) * 0.5
        
        # Boost confidence if sources are from authoritative domains
        authoritative_domains = [
            'wikipedia.org', 'gov', 'edu', 'nature.com',
            'science.org', 'ieee.org', 'acm.org'
        ]
        
        authority_boost = 0
        for result in search_results[:5]:
            url = result.get('url', '')
            if any(domain in url for domain in authoritative_domains):
                authority_boost += 0.1
        
        return min(base_confidence + authority_boost, 1.0)

# src/api/app.py
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import asyncio
from agents.web_agent import WebIntelligenceAgent
import json

app = FastAPI(title="Web Intelligence Agent API")

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global agent instance
agent = None

class QueryRequest(BaseModel):
    query: str
    max_steps: Optional[int] = 10
    return_sources: Optional[bool] = True
    streaming: Optional[bool] = False

class QueryResponse(BaseModel):
    answer: str
    sources: Optional[List[Dict[str, Any]]]
    confidence: float
    execution_time: float
    steps: Optional[List[Dict[str, Any]]]

@app.on_event("startup")
async def startup_event():
    global agent
    # Initialize agent with configured tools
    from tools.tool_registry import ToolRegistry
    from tools.web_search import WebSearchTool
    from tools.web_scraper import WebScraperTool
    
    registry = ToolRegistry()
    registry.register(WebSearchTool())
    registry.register(WebScraperTool())
    
    agent = WebIntelligenceAgent(
        llm=None,  # Initialize with your LLM
        tools=registry.get_all_tools()
    )

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """Process a query and return synthesized answer"""
    
    if not agent:
        raise HTTPException(status_code=500, detail="Agent not initialized")
    
    import time
    start_time = time.time()
    
    try:
        # Process query
        result = await agent.process_query(
            query=request.query,
            max_steps=request.max_steps
        )
        
        execution_time = time.time() - start_time
        
        return QueryResponse(
            answer=result["answer"],
            sources=result.get("sources") if request.return_sources else None,
            confidence=result.get("confidence", 0.0),
            execution_time=execution_time,
            steps=result.get("steps") if request.return_sources else None
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.websocket("/ws/query")
async def websocket_query(websocket: WebSocket):
    """WebSocket endpoint for streaming responses"""
    await websocket.accept()
    
    try:
        while True:
            # Receive query
            data = await websocket.receive_text()
            query_data = json.loads(data)
            
            # Process with streaming
            async for update in agent.process_query_stream(query_data["query"]):
                await websocket.send_json({
                    "type": update["type"],
                    "content": update["content"]
                })
            
            # Send completion message
            await websocket.send_json({
                "type": "complete",
                "content": "Query processing complete"
            })
            
    except Exception as e:
        await websocket.send_json({
            "type": "error",
            "content": str(e)
        })
    finally:
        await websocket.close()

@app.get("/tools")
async def list_tools():
    """List available tools"""
    if not agent:
        raise HTTPException(status_code=500, detail="Agent not initialized")
    
    tools_info = []
    for name, tool in agent.tools.items():
        tools_info.append({
            "name": name,
            "description": tool.description,
            "parameters": [p.dict() for p in tool.parameters]
        })
    
    return {"tools": tools_info}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "agent_initialized": agent is not None
    }

# Docker configuration for deployment
"""
# Dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
"""

# Frontend Next.js component example
"""
// components/QueryInterface.tsx
import { useState } from 'react';
import axios from 'axios';

export default function QueryInterface() {
    const [query, setQuery] = useState('');
    const [answer, setAnswer] = useState('');
    const [sources, setSources] = useState([]);
    const [loading, setLoading] = useState(false);
    
    const handleQuery = async () => {
        setLoading(true);
        try {
            const response = await axios.post('http://localhost:8000/query', {
                query,
                return_sources: true
            });
            
            setAnswer(response.data.answer);
            setSources(response.data.sources);
        } catch (error) {
            console.error('Query failed:', error);
        } finally {
            setLoading(false);
        }
    };
    
    return (
        <div>
            <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ask anything..."
            />
            <button onClick={handleQuery} disabled={loading}>
                {loading ? 'Thinking...' : 'Search'}
            </button>
            
            {answer && (
                <div>
                    <h3>Answer:</h3>
                    <p>{answer}</p>
                    
                    <h4>Sources:</h4>
                    {sources.map((source, idx) => (
                        <div key={idx}>
                            <a href={source.url}>{source.title}</a>
                        </div>
                    ))}
                </div>
            )}
        </div>
    );
}
"""
```

---

## Project 3: Customer Support RAG Bot - Implementation Details

```python
# Project Structure
"""
rag-support-bot/
├── src/
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── document_processor.py    # Document processing
│   │   ├── chunking.py             # Chunking strategies
│   │   ├── embeddings.py           # Embedding generation
│   │   ├── retriever.py            # Retrieval system
│   │   └── generator.py            # Response generation
│   ├── knowledge_base/
│   │   ├── __init__.py
│   │   ├── loader.py               # Document loaders
│   │   ├── indexer.py              # Index management
│   │   └── vector_store.py         # Vector database
│   ├── prompts/
│   │   ├── __init__.py
│   │   ├── templates.py            # Prompt templates
│   │   └── few_shot_examples.py   # Example store
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py              # RAG metrics
│   │   ├── test_sets.py           # Test datasets
│   │   └── evaluator.py           # Evaluation pipeline
│   ├── bot/
│   │   ├── __init__.py
│   │   ├── chatbot.py             # Main chatbot
│   │   ├── conversation.py        # Conversation management
│   │   └── escalation.py          # Escalation logic
│   └── ui/
│       ├── streamlit_app.py       # Streamlit interface
│       └── components/
├── data/
│   ├── documents/                  # Source documents
│   ├── processed/                  # Processed chunks
│   └── vector_db/                  # Vector index
├── configs/
├── tests/
└── README.md
"""

# src/rag/document_processor.py
import os
from typing import List, Dict, Any, Optional
from pathlib import Path
import PyPDF2
from bs4 import BeautifulSoup
import pandas as pd
from dataclasses import dataclass

@dataclass
class Document:
    content: str
    metadata: Dict[str, Any]
    doc_id: str
    source: str
    
class DocumentProcessor:
    def __init__(self):
        self.parsers = {
            '.pdf': self._parse_pdf,
            '.html': self._parse_html,
            '.txt': self._parse_text,
            '.md': self._parse_markdown,
            '.csv': self._parse_csv,
            '.docx': self._parse_docx
        }
    
    def process_directory(self, directory_path: str) -> List[Document]:
        """Process all documents in a directory"""
        documents = []
        path = Path(directory_path)
        
        for file_path in path.rglob('*'):
            if file_path.is_file():
                doc = self.process_file(str(file_path))
                if doc:
                    documents.append(doc)
        
        return documents
    
    def process_file(self, file_path: str) -> Optional[Document]:
        """Process a single file"""
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext not in self.parsers:
            print(f"Unsupported file type: {file_ext}")
            return None
        
        try:
            content, metadata = self.parsers[file_ext](file_path)
            
            doc = Document(
                content=content,
                metadata=metadata,
                doc_id=self._generate_doc_id(file_path),
                source=file_path
            )
            
            return doc
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
            return None
    
    def _parse_pdf(self, file_path: str) -> tuple:
        """Parse PDF documents"""
        content = []
        metadata = {"file_type": "pdf"}
        
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            metadata["num_pages"] = len(pdf_reader.pages)
            
            for page_num, page in enumerate(pdf_reader.pages):
                text = page.extract_text()
                content.append(text)
                
        return "\n".join(content), metadata
    
    def _parse_html(self, file_path: str) -> tuple:
        """Parse HTML documents"""
        with open(file_path, 'r', encoding='utf-8') as file:
            html = file.read()
        
        soup = BeautifulSoup(html, 'html.parser')
        
        # Extract text
        text = soup.get_text(separator=' ', strip=True)
        
        # Extract metadata
        metadata = {
            "file_type": "html",
            "title": soup.title.string if soup.title else "",
            "links": len(soup.find_all('a'))
        }
        
        return text, metadata
    
    def _parse_text(self, file_path: str) -> tuple:
        """Parse text files"""
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        metadata = {
            "file_type": "text",
            "char_count": len(content),
            "line_count": len(content.splitlines())
        }
        
        return content, metadata
    
    def _parse_markdown(self, file_path: str) -> tuple:
        """Parse Markdown files"""
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # Simple markdown to text conversion
        # In production, use a proper markdown parser
        import re
        
        # Remove markdown syntax
        text = re.sub(r'#{1,6}\s*', '', content)  # Headers
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)  # Bold
        text = re.sub(r'\*(.+?)\*', r'\1', text)  # Italic
        text = re.sub(r'\[(.+?)\]\(.+?\)', r'\1', text)  # Links
        
        metadata = {
            "file_type": "markdown",
            "has_code_blocks": '```' in content,
            "has_tables": '|' in content
        }
        
        return text, metadata
    
    def _parse_csv(self, file_path: str) -> tuple:
        """Parse CSV files"""
        df = pd.read_csv(file_path)
        
        # Convert to text representation
        content = df.to_string()
        
        metadata = {
            "file_type": "csv",
            "rows": len(df),
            "columns": list(df.columns)
        }
        
        return content, metadata
    
    def _parse_docx(self, file_path: str) -> tuple:
        """Parse DOCX files"""
        try:
            import docx
            doc = docx.Document(file_path)
            
            content = []
            for paragraph in doc.paragraphs:
                content.append(paragraph.text)
            
            metadata = {
                "file_type": "docx",
                "num_paragraphs": len(doc.paragraphs),
                "num_tables": len(doc.tables)
            }
            
            return "\n".join(content), metadata
        except ImportError:
            return "DOCX parsing requires python-docx package", {"error": "missing_dependency"}
    
    def _generate_doc_id(self, file_path: str) -> str:
        """Generate unique document ID"""
        import hashlib
        return hashlib.md5(file_path.encode()).hexdigest()

# src/rag/chunking.py
from typing import List, Optional
from dataclasses import dataclass
import re

@dataclass
class Chunk:
    text: str
    metadata: dict
    chunk_id: str
    doc_id: str
    position: int

class ChunkingStrategy:
    def chunk(self, text: str, **kwargs) -> List[str]:
        raise NotImplementedError

class FixedSizeChunking(ChunkingStrategy):
    def chunk(self, text: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
        """Split text into fixed-size chunks with overlap"""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - overlap
        
        return chunks

class SentenceChunking(ChunkingStrategy):
    def chunk(self, text: str, sentences_per_chunk: int = 5) -> List[str]:
        """Split text by sentences"""
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        for i in range(0, len(sentences), sentences_per_chunk):
            chunk = ' '.join(sentences[i:i+sentences_per_chunk])
            chunks.append(chunk)
        
        return chunks

class SemanticChunking(ChunkingStrategy):
    def __init__(self, embedding_model):
        self.embedding_model = embedding_model
    
    def chunk(self, text: str, max_chunk_size: int = 512, similarity_threshold: float = 0.8) -> List[str]:
        """Split text based on semantic similarity"""
        # Split into sentences first
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence_size = len(sentence.split())
            
            if current_size + sentence_size > max_chunk_size:
                # Check semantic similarity
                if current_chunk:
                    similarity = self._calculate_similarity(
                        ' '.join(current_chunk),
                        sentence
                    )
                    
                    if similarity < similarity_threshold:
                        # Start new chunk
                        chunks.append(' '.join(current_chunk))
                        current_chunk = [sentence]
                        current_size = sentence_size
                    else:
                        # Add to current chunk despite size
                        current_chunk.append(sentence)
                        current_size += sentence_size
            else:
                current_chunk.append(sentence)
                current_size += sentence_size
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between texts"""
        emb1 = self.embedding_model.encode(text1)
        emb2 = self.embedding_model.encode(text2)
        
        # Cosine similarity
        import numpy as np
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return float(similarity)

class DocumentChunker:
    def __init__(self, strategy: ChunkingStrategy):
        self.strategy = strategy
    
    def chunk_document(self, document: Document, **kwargs) -> List[Chunk]:
        """Chunk a document using the selected strategy"""
        text_chunks = self.strategy.chunk(document.content, **kwargs)
        
        chunks = []
        for i, text in enumerate(text_chunks):
            chunk = Chunk(
                text=text,
                metadata={
                    **document.metadata,
                    "chunk_index": i,
                    "total_chunks": len(text_chunks)
                },
                chunk_id=f"{document.doc_id}_{i}",
                doc_id=document.doc_id,
                position=i
            )
            chunks.append(chunk)
        
        return chunks

# src/rag/retriever.py
import numpy as np
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
import faiss
import pickle

class HybridRetriever:
    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        vector_index_path: Optional[str] = None
    ):
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.vector_index = None
        self.chunk_store = {}
        self.keyword_index = {}
        
        if vector_index_path:
            self.load_index(vector_index_path)
    
    def build_index(self, chunks: List[Chunk]):
        """Build vector and keyword indices"""
        
        # Generate embeddings
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        
        # Build FAISS index
        dimension = embeddings.shape[1]
        self.vector_index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        self.vector_index.add(embeddings)
        
        # Store chunks
        for i, chunk in enumerate(chunks):
            self.chunk_store[i] = chunk
        
        # Build keyword index (simple inverted index)
        self._build_keyword_index(chunks)
    
    def _build_keyword_index(self, chunks: List[Chunk]):
        """Build inverted keyword index"""
        from collections import defaultdict
        import re
        
        self.keyword_index = defaultdict(set)
        
        for i, chunk in enumerate(chunks):
            # Simple tokenization
            tokens = re.findall(r'\w+', chunk.text.lower())
            for token in tokens:
                self.keyword_index[token].add(i)
    
    def search(
        self,
        query: str,
        k: int = 5,
        alpha: float = 0.7,
        rerank: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search combining vector and keyword search
        
        Args:
            query: Search query
            k: Number of results to return
            alpha: Weight for vector search (1-alpha for keyword search)
            rerank: Whether to rerank results
        """
        
        # Vector search
        vector_results = self._vector_search(query, k * 2)
        
        # Keyword search
        keyword_results = self._keyword_search(query, k * 2)
        
        # Combine results
        combined_results = self._combine_results(
            vector_results,
            keyword_results,
            alpha
        )
        
        # Rerank if requested
        if rerank:
            combined_results = self._rerank_results(query, combined_results)
        
        return combined_results[:k]
    
    def _vector_search(self, query: str, k: int) -> List[Dict[str, Any]]:
        """Perform vector similarity search"""
        if self.vector_index is None:
            return []
        
        # Encode query
        query_embedding = self.embedding_model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        # Search
        distances, indices = self.vector_index.search(query_embedding, k)
        
        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx != -1:  # Valid result
                chunk = self.chunk_store[idx]
                results.append({
                    "chunk": chunk,
                    "score": float(dist),
                    "rank": i
                })
        
        return results
    
    def _keyword_search(self, query: str, k: int) -> List[Dict[str, Any]]:
        """Perform keyword-based search"""
        import re
        from collections import Counter
        
        # Tokenize query
        query_tokens = set(re.findall(r'\w+', query.lower()))
        
        # Find matching chunks
        chunk_scores = Counter()
        
        for token in query_tokens:
            if token in self.keyword_index:
                for chunk_id in self.keyword_index[token]:
                    chunk_scores[chunk_id] += 1
        
        # Get top k chunks
        top_chunks = chunk_scores.most_common(k)
        
        results = []
        for i, (chunk_id, score) in enumerate(top_chunks):
            chunk = self.chunk_store[chunk_id]
            results.append({
                "chunk": chunk,
                "score": score / len(query_tokens),  # Normalize score
                "rank": i
            })
        
        return results
    
    def _combine_results(
        self,
        vector_results: List[Dict],
        keyword_results: List[Dict],
        alpha: float
    ) -> List[Dict[str, Any]]:
        """Combine vector and keyword search results"""
        
        combined_scores = {}
        all_chunks = {}
        
        # Process vector results
        for result in vector_results:
            chunk_id = result["chunk"].chunk_id
            combined_scores[chunk_id] = alpha * result["score"]
            all_chunks[chunk_id] = result["chunk"]
        
        # Process keyword results
        for result in keyword_results:
            chunk_id = result["chunk"].chunk_id
            if chunk_id in combined_scores:
                combined_scores[chunk_id] += (1 - alpha) * result["score"]
            else:
                combined_scores[chunk_id] = (1 - alpha) * result["score"]
                all_chunks[chunk_id] = result["chunk"]
        
        # Sort by combined score
        sorted_results = sorted(
            combined_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        results = []
        for chunk_id, score in sorted_results:
            results.append({
                "chunk": all_chunks[chunk_id],
                "score": score,
                "rank": len(results)
            })
        
        return results
    
    def _rerank_results(
        self,
        query: str,
        results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Rerank results using cross-encoder or other method"""
        
        # Simple reranking based on query-document similarity
        # In production, use a cross-encoder model
        
        reranked = []
        for result in results:
            chunk_text = result["chunk"].text
            
            # Calculate more sophisticated similarity
            query_terms = set(query.lower().split())
            chunk_terms = set(chunk_text.lower().split())
            
            # Jaccard similarity
            intersection = query_terms.intersection(chunk_terms)
            union = query_terms.union(chunk_terms)
            jaccard = len(intersection) / len(union) if union else 0
            
            # Adjust score
            result["rerank_score"] = result["score"] * (1 + jaccard)
            reranked.append(result)
        
        # Sort by rerank score
        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        
        return reranked
    
    def save_index(self, path: str):
        """Save index to disk"""
        import os
        os.makedirs(path, exist_ok=True)
        
        # Save FAISS index
        if self.vector_index:
            faiss.write_index(self.vector_index, f"{path}/vector.index")
        
        # Save chunk store and keyword index
        with open(f"{path}/chunks.pkl", 'wb') as f:
            pickle.dump(self.chunk_store, f)
        
        with open(f"{path}/keywords.pkl", 'wb') as f:
            pickle.dump(self.keyword_index, f)
    
    def load_index(self, path: str):
        """Load index from disk"""
        import os
        
        # Load FAISS index
        vector_path = f"{path}/vector.index"
        if os.path.exists(vector_path):
            self.vector_index = faiss.read_index(vector_path)
        
        # Load chunk store
        chunks_path = f"{path}/chunks.pkl"
        if os.path.exists(chunks_path):
            with open(chunks_path, 'rb') as f:
                self.chunk_store = pickle.load(f)
        
        # Load keyword index
        keywords_path = f"{path}/keywords.pkl"
        if os.path.exists(keywords_path):
            with open(keywords_path, 'rb') as f:
                self.keyword_index = pickle.load(f)

# src/bot/chatbot.py
from typing import List, Dict, Any, Optional
from rag.retriever import HybridRetriever
from prompts.templates import PromptTemplates
import logging

class CustomerSupportBot:
    def __init__(
        self,
        retriever: HybridRetriever,
        llm,
        config: Optional[Dict[str, Any]] = None
    ):
        self.retriever = retriever
        self.llm = llm
        self.config = config or {}
        self.prompt_templates = PromptTemplates()
        self.conversation_history = []
        self.logger = logging.getLogger(__name__)
    
    async def process_query(
        self,
        query: str,
        session_id: str,
        customer_profile: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Process customer query and generate response"""
        
        # Extract intent
        intent = await self._extract_intent(query)
        
        # Retrieve relevant documents
        retrieved_docs = self.retriever.search(query, k=5)
        
        # Generate response
        response = await self._generate_response(
            query=query,
            retrieved_docs=retrieved_docs,
            intent=intent,
            customer_profile=customer_profile
        )
        
        # Check if escalation is needed
        needs_escalation = self._check_escalation(query, response, intent)
        
        # Log interaction
        self._log_interaction(
            session_id=session_id,
            query=query,
            response=response,
            intent=intent,
            needs_escalation=needs_escalation
        )
        
        # Update conversation history
        self.conversation_history.append({
            "role": "user",
            "content": query
        })
        self.conversation_history.append({
            "role": "assistant",
            "content": response["answer"]
        })
        
        return {
            "answer": response["answer"],
            "sources": response.get("sources", []),
            "intent": intent,
            "confidence": response.get("confidence", 0.0),
            "needs_escalation": needs_escalation,
            "suggested_articles": self._get_related_articles(retrieved_docs),
            "session_id": session_id
        }
    
    async def _extract_intent(self, query: str) -> str:
        """Extract customer intent from query"""
        
        intent_prompt = f"""
Classify the following customer query into one of these intents:
- technical_support: Technical issues, bugs, errors
- billing: Payment, subscription, pricing questions
- feature_request: New feature suggestions
- account: Account management, login issues
- general_inquiry: General questions about the product
- complaint: Dissatisfaction, complaints
- other: Doesn't fit other categories

Query: {query}

Intent:"""
        
        intent = await self.llm.generate(intent_prompt)
        return intent.strip().lower()
    
    async def _generate_response(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]],
        intent: str,
        customer_profile: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Generate response using RAG"""
        
        # Prepare context from retrieved documents
        context = self._prepare_context(retrieved_docs)
        
        # Get appropriate prompt template
        prompt = self.prompt_templates.get_template(
            intent_type=intent,
            query=query,
            context=context,
            history=self._format_history(),
            customer_profile=customer_profile
        )
        
        # Generate response
        response_text = await self.llm.generate(prompt)
        
        # Extract sources used
        sources = self._extract_sources(response_text, retrieved_docs)
        
        # Calculate confidence
        confidence = self._calculate_confidence(retrieved_docs)
        
        return {
            "answer": response_text,
            "sources": sources,
            "confidence": confidence
        }
    
    def _prepare_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """Prepare context from retrieved documents"""
        context_parts = []
        
        for i, doc in enumerate(retrieved_docs[:3]):  # Use top 3 docs
            chunk = doc["chunk"]
            context_parts.append(f"[Doc {i+1}] {chunk.text}")
        
        return "\n\n".join(context_parts)
    
    def _format_history(self) -> str:
        """Format conversation history"""
        if not self.conversation_history:
            return "No previous conversation."
        
        history = []
        for msg in self.conversation_history[-6:]:  # Last 3 exchanges
            history.append(f"{msg['role'].capitalize()}: {msg['content']}")
        
        return "\n".join(history)
    
    def _extract_sources(
        self,
        response: str,
        retrieved_docs: List[Dict[str, Any]]
    ) -> List[Dict[str, str]]:
        """Extract sources mentioned in response"""
        sources = []
        
        for i, doc in enumerate(retrieved_docs[:3]):
            # Check if this doc was referenced
            if f"[Doc {i+1}]" in response or f"Doc {i+1}" in response:
                chunk = doc["chunk"]
                sources.append({
                    "title": chunk.metadata.get("title", "Source Document"),
                    "url": chunk.metadata.get("url", "#"),
                    "snippet": chunk.text[:200] + "..."
                })
        
        return sources
    
    def _calculate_confidence(self, retrieved_docs: List[Dict[str, Any]]) -> float:
        """Calculate confidence score"""
        if not retrieved_docs:
            return 0.0
        
        # Average of top 3 retrieval scores
        scores = [doc["score"] for doc in retrieved_docs[:3]]
        avg_score = sum(scores) / len(scores) if scores else 0.0
        
        # Normalize to 0-1 range
        confidence = min(avg_score, 1.0)
        
        return confidence
    
    def _check_escalation(
        self,
        query: str,
        response: Dict[str, Any],
        intent: str
    ) -> bool:
        """Check if escalation to human agent is needed"""
        
        escalation_triggers = [
            response.get("confidence", 1.0) < 0.5,
            intent == "complaint",
            "speak to human" in query.lower(),
            "agent" in query.lower() and "human" in query.lower(),
            "escalate" in query.lower(),
            "manager" in query.lower()
        ]
        
        return any(escalation_triggers)
    
    def _get_related_articles(
        self,
        retrieved_docs: List[Dict[str, Any]]
    ) -> List[Dict[str, str]]:
        """Get related help articles"""
        articles = []
        
        # Get unique articles from retrieved docs
        seen_titles = set()
        
        for doc in retrieved_docs[3:8]:  # Skip top 3 (already used), get next 5
            chunk = doc["chunk"]
            title = chunk.metadata.get("title", "")
            
            if title and title not in seen_titles:
                seen_titles.add(title)
                articles.append({
                    "title": title,
                    "url": chunk.metadata.get("url", "#"),
                    "relevance": doc["score"]
                })
        
        return articles[:3]  # Return top 3 related articles
    
    def _log_interaction(
        self,
        session_id: str,
        query: str,
        response: Dict[str, Any],
        intent: str,
        needs_escalation: bool
    ):
        """Log customer interaction for analytics"""
        
        log_entry = {
            "timestamp": self._get_timestamp(),
            "session_id": session_id,
            "query": query,
            "response": response["answer"][:200],  # First 200 chars
            "intent": intent,
            "confidence": response.get("confidence", 0.0),
            "needs_escalation": needs_escalation,
            "sources_used": len(response.get("sources", []))
        }
        
        self.logger.info(f"Interaction logged: {log_entry}")
        
        # In production, save to database
        # self.db.save_interaction(log_entry)
    
    def _get_timestamp(self) -> str:
        """Get current timestamp"""
        from datetime import datetime
        return datetime.utcnow().isoformat()

# src/evaluation/metrics.py
from typing import List, Dict, Any
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

class RAGEvaluator:
    def __init__(self):
        self.metrics = {}
    
    def evaluate_retrieval(
        self,
        queries: List[str],
        retrieved_docs: List[List[Dict]],
        relevant_docs: List[List[str]]
    ) -> Dict[str, float]:
        """Evaluate retrieval performance"""
        
        precisions = []
        recalls = []
        
        for query_retrieved, query_relevant in zip(retrieved_docs, relevant_docs):
            retrieved_ids = [doc["chunk"].doc_id for doc in query_retrieved]
            
            # Calculate precision and recall
            true_positives = len(set(retrieved_ids) & set(query_relevant))
            
            precision = true_positives / len(retrieved_ids) if retrieved_ids else 0
            recall = true_positives / len(query_relevant) if query_relevant else 0
            
            precisions.append(precision)
            recalls.append(recall)
        
        return {
            "avg_precision": np.mean(precisions),
            "avg_recall": np.mean(recalls),
            "f1_score": 2 * np.mean(precisions) * np.mean(recalls) / 
                       (np.mean(precisions) + np.mean(recalls)) 
                       if (np.mean(precisions) + np.mean(recalls)) > 0 else 0
        }
    
    def evaluate_generation(
        self,
        queries: List[str],
        generated_answers: List[str],
        reference_answers: List[str],
        contexts: List[str]
    ) -> Dict[str, float]:
        """Evaluate generation quality"""
        
        faithfulness_scores = []
        relevance_scores = []
        completeness_scores = []
        
        for query, generated, reference, context in zip(
            queries, generated_answers, reference_answers, contexts
        ):
            # Calculate faithfulness (is answer grounded in context?)
            faithfulness = self._calculate_faithfulness(generated, context)
            faithfulness_scores.append(faithfulness)
            
            # Calculate relevance (does answer address the query?)
            relevance = self._calculate_relevance(generated, query)
            relevance_scores.append(relevance)
            
            # Calculate completeness (how complete is the answer?)
            completeness = self._calculate_completeness(generated, reference)
            completeness_scores.append(completeness)
        
        return {
            "avg_faithfulness": np.mean(faithfulness_scores),
            "avg_relevance": np.mean(relevance_scores),
            "avg_completeness": np.mean(completeness_scores)
        }
    
    def _calculate_faithfulness(self, answer: str, context: str) -> float:
        """Calculate how faithful the answer is to the context"""
        # Simple overlap-based metric
        # In production, use NLI models or more sophisticated methods
        
        answer_tokens = set(answer.lower().split())
        context_tokens = set(context.lower().split())
        
        if not answer_tokens:
            return 0.0
        
        overlap = len(answer_tokens & context_tokens)
        faithfulness = overlap / len(answer_tokens)
        
        return min(faithfulness, 1.0)
    
    def _calculate_relevance(self, answer: str, query: str) -> float:
        """Calculate answer relevance to query"""
        # Simple keyword overlap
        # In production, use semantic similarity
        
        query_tokens = set(query.lower().split())
        answer_tokens = set(answer.lower().split())
        
        if not query_tokens:
            return 0.0
        
        overlap = len(query_tokens & answer_tokens)
        relevance = overlap / len(query_tokens)
        
        return min(relevance, 1.0)
    
    def _calculate_completeness(self, generated: str, reference: str) -> float:
        """Calculate answer completeness"""
        # ROUGE-L score approximation
        
        def lcs_length(x, y):
            m, n = len(x), len(y)
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if x[i-1] == y[j-1]:
                        dp[i][j] = dp[i-1][j-1] + 1
                    else:
                        dp[i][j] = max(dp[i-1][j], dp[i][j-1])
            
            return dp[m][n]
        
        generated_tokens = generated.lower().split()
        reference_tokens = reference.lower().split()
        
        if not reference_tokens:
            return 0.0
        
        lcs_len = lcs_length(generated_tokens, reference_tokens)
        
        precision = lcs_len / len(generated_tokens) if generated_tokens else 0
        recall = lcs_len / len(reference_tokens)
        
        if precision + recall == 0:
            return 0.0
        
        f_score = 2 * precision * recall / (precision + recall)
        
        return f_score

# requirements.txt for RAG project
"""
torch>=2.0.0
transformers>=4.30.0
sentence-transformers>=2.2.0
faiss-cpu>=1.7.4  # or faiss-gpu for GPU support
chromadb>=0.4.0
langchain>=0.0.300
llama-index>=0.8.0
openai>=0.28.0
anthropic>=0.5.0
streamlit>=1.25.0
gradio>=3.40.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
beautifulsoup4>=4.12.0
pypdf2>=3.0.0
python-docx>=0.8.11
pytest>=7.4.0
pydantic>=2.0.0
python-dotenv>=1.0.0
"""

# Example test file: tests/test_rag.py
"""
import pytest
from src.rag.chunking import FixedSizeChunking, DocumentChunker
from src.rag.document_processor import DocumentProcessor

def test_fixed_size_chunking():
    chunker = FixedSizeChunking()
    text = "This is a test text. " * 100
    
    chunks = chunker.chunk(text, chunk_size=50, overlap=10)
    
    assert len(chunks) > 0
    assert all(len(chunk) <= 50 for chunk in chunks)

def test_document_processor():
    processor = DocumentProcessor()
    
    # Test text file parsing
    content, metadata = processor._parse_text("test.txt")
    assert isinstance(content, str)
    assert "file_type" in metadata
"""
```

This implementation guide provides:

1. **Complete project structures** for all three projects
2. **Core implementation code** with detailed comments
3. **Configuration files** and templates
4. **Testing frameworks** and evaluation metrics
5. **API implementations** for production deployment
6. **UI components** for user interaction
7. **Docker configurations** for containerization
8. **Comprehensive requirements** for dependencies

Each project builds on the previous one, creating a progressive learning path from understanding LLMs to building production-ready AI applications.
