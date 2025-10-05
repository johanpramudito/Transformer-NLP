## Alexander Johan Pramudito
## NIM: 22/492990/TK/53976

import numpy as np
import math

# --- Fungsi Aktivasi dan Utilitas ---

def softmax(x):
    """Menghitung aktivasi softmax dengan stabilitas numerik."""
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)

def gelu(x):
    """Menghitung aktivasi GELU (Gaussian Error Linear Unit)."""
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))

def create_causal_mask(seq_len):
    """Membuat causal mask untuk mencegah perhatian ke token masa depan."""
    return np.tril(np.ones((seq_len, seq_len)))

# --- Komponen Inti Transformer ---

class TokenEmbedding:
    """Mengonversi ID token menjadi dense vector embeddings."""
    def __init__(self, vocab_size, d_model):
        self.embedding_matrix = np.random.randn(vocab_size, d_model) * 0.02
    
    def forward(self, x):
        return self.embedding_matrix[x]

class PositionalEncoding:
    """Menambahkan informasi posisi menggunakan fungsi sinusoidal."""
    def __init__(self, d_model, max_len=5000):
        self.pe = np.zeros((max_len, d_model))
        position = np.arange(0, max_len, dtype=np.float32).reshape(-1, 1)
        div_term = np.exp(np.arange(0, d_model, 2, dtype=np.float32) * -(math.log(10000.0) / d_model))
        self.pe[:, 0::2] = np.sin(position * div_term)
        self.pe[:, 1::2] = np.cos(position * div_term)
    
    def forward(self, x):
        seq_len = x.shape[1]
        return x + self.pe[:seq_len, :]

class RotaryPositionalEncoding:
    """Menerapkan Rotary Position Embedding (RoPE)."""
    def __init__(self, d_k, max_len=5000):
        self.d_k = d_k
        theta = 10000.0
        # Membuat matriks rotasi
        self.cos_m = np.cos(np.arange(max_len)[:, np.newaxis] / (theta ** (np.arange(0, d_k, 2, dtype=np.float32) / d_k)))
        self.sin_m = np.sin(np.arange(max_len)[:, np.newaxis] / (theta ** (np.arange(0, d_k, 2, dtype=np.float32) / d_k)))

    def apply_rope(self, x):
        # x shape: (batch_size, n_heads, seq_len, d_k)
        _batch_size, _n_heads, seq_len, _d_k = x.shape
        
        x_rotated = np.zeros_like(x)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        
        # Ambil encoding posisi untuk panjang sekuens yang diberikan
        cos = self.cos_m[:seq_len, :]
        sin = self.sin_m[:seq_len, :]
        
        # Ubah bentuk untuk broadcasting ke dimensi batch dan head
        # Shape menjadi (1, 1, seq_len, d_k/2)
        cos = cos[np.newaxis, np.newaxis, :, :]
        sin = sin[np.newaxis, np.newaxis, :, :]

        x_rotated[..., 0::2] = x_even * cos - x_odd * sin
        x_rotated[..., 1::2] = x_even * sin + x_odd * cos
        return x_rotated
        
    def forward(self, q, k):
        return self.apply_rope(q), self.apply_rope(k)

class LayerNormalization:
    """Menerapkan Layer Normalization."""
    def __init__(self, features, epsilon=1e-6):
        self.gamma = np.ones(features)
        self.beta = np.zeros(features)
        self.epsilon = epsilon

    def forward(self, x):
        mean = np.mean(x, axis=-1, keepdims=True)
        std = np.std(x, axis=-1, keepdims=True)
        return self.gamma * (x - mean) / (std + self.epsilon) + self.beta

class MultiHeadAttention:
    """Menerapkan Multi-Head Self-Attention."""
    def __init__(self, d_model, n_heads, positional_encoding_type='sinusoidal'):
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.positional_encoding_type = positional_encoding_type

        self.W_q = np.random.randn(d_model, d_model)
        self.W_k = np.random.randn(d_model, d_model)
        self.W_v = np.random.randn(d_model, d_model)
        self.W_o = np.random.randn(d_model, d_model)
        
        if self.positional_encoding_type == 'rope':
            # FIX: RoPE diinisialisasi dengan dimensi per head (d_k)
            self.rope = RotaryPositionalEncoding(self.d_k)

    def split_heads(self, x):
        batch_size, seq_len, _ = x.shape
        return x.reshape(batch_size, seq_len, self.n_heads, self.d_k).transpose(0, 2, 1, 3)

    def forward(self, x, mask):
        batch_size, seq_len, _ = x.shape
        q, k, v = x @ self.W_q, x @ self.W_k, x @ self.W_v
        
        # Shape: (batch_size, n_heads, seq_len, d_k)
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        if self.positional_encoding_type == 'rope':
             q, k = self.rope.forward(q, k)

        scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.d_k)
        if mask is not None:
            # FIX: Mask perlu di-broadcast ke dimensi batch dan head
            scores = np.where(mask[np.newaxis, np.newaxis, :, :] == 0, -1e9, scores)
        
        attention_weights = softmax(scores)
        attention_output = attention_weights @ v
        
        # Menggabungkan kembali heads
        attention_output = attention_output.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.d_model)
        
        # FIX: Proyeksi output yang benar
        return attention_output @ self.W_o, attention_weights

class FeedForwardNetwork:
    """Menerapkan Feed-Forward Network."""
    def __init__(self, d_model, d_ff):
        self.W1 = np.random.randn(d_model, d_ff)
        self.b1 = np.zeros(d_ff)
        self.W2 = np.random.randn(d_ff, d_model)
        self.b2 = np.zeros(d_model)

    def forward(self, x):
        return gelu(x @ self.W1 + self.b1) @ self.W2 + self.b2

class TransformerBlock:
    """Satu blok Transformer lengkap."""
    def __init__(self, d_model, n_heads, d_ff, positional_encoding_type='sinusoidal'):
        self.attention = MultiHeadAttention(d_model, n_heads, positional_encoding_type)
        self.ffn = FeedForwardNetwork(d_model, d_ff)
        self.ln1 = LayerNormalization(d_model)
        self.ln2 = LayerNormalization(d_model)

    def forward(self, x, mask):
        # Pre-normalization
        x_norm1 = self.ln1.forward(x)
        attn_output, attn_weights = self.attention.forward(x_norm1, mask)
        # FIX: Koneksi residual yang benar
        x = x + attn_output

        x_norm2 = self.ln2.forward(x)
        ffn_output = self.ffn.forward(x_norm2)
        x = x + ffn_output
        return x, attn_weights

class GPTTransformer:
    """Model GPT Transformer lengkap."""
    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers, positional_encoding_type='sinusoidal', use_weight_tying=False):
        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.positional_encoding_type = positional_encoding_type
        if self.positional_encoding_type == 'sinusoidal':
            self.positional_encoding = PositionalEncoding(d_model)
        
        self.blocks = [TransformerBlock(d_model, n_heads, d_ff, positional_encoding_type) for _ in range(n_layers)]
        self.final_ln = LayerNormalization(d_model)
        
        self.use_weight_tying = use_weight_tying
        if self.use_weight_tying:
            self.output_projection = self.token_embedding.embedding_matrix.T
        else:
            self.output_projection = np.random.randn(d_model, vocab_size)

    def forward(self, x):
        _batch_size, seq_len = x.shape
        mask = create_causal_mask(seq_len)
        
        x = self.token_embedding.forward(x)
        if self.positional_encoding_type == 'sinusoidal':
            x = self.positional_encoding.forward(x)

        all_attention_weights = []
        for block in self.blocks:
            x, attn_weights = block.forward(x, mask)
            all_attention_weights.append(attn_weights)

        x = self.final_ln.forward(x)
        logits = x @ self.output_projection
        return logits, all_attention_weights
        
    def generate_next_token_probabilities(self, x):
        logits, _ = self.forward(x)
        last_logits = logits[:, -1, :]
        return softmax(last_logits)

