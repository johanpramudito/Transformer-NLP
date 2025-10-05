## Alexander Johan Pramudito
## NIM: 22/492990/TK/53976

import numpy as np

def visualize_attention_patterns(model, tokenizer, text, layer_idx=0, head_idx=0):
    """Memvisualisasikan matriks perhatian untuk teks yang diberikan."""
    token_ids = tokenizer.encode(text)
    input_batch = np.array([token_ids])
    
    _, all_attention_weights = model.forward(input_batch)
    
    attention_matrix = all_attention_weights[layer_idx][0, head_idx] # batch 0, head x
    
    chars = [tokenizer.id_to_char.get(tid, '<UNK>') for tid in token_ids]
    
    print(f"Visualizing attention patterns for: '{text}'")
    print(f"Layer: {layer_idx}, Head: {head_idx}")
    print("="*60)
    print(f"Tokens: {' '.join([f'{c!r}' for c in chars])}")
    print(f"Token IDs: {token_ids}")
    print("\nAttention Matrix (rows = query, columns = key):")
    
    # Header
    header = "      " + " ".join([f"{token:<5}" for token in chars])
    print(header)
    print("      " + "-" * (len(chars) * 6 - 1))

    # Rows
    for i, char_from in enumerate(chars):
        row_str = f"{char_from:<5} |"
        for j, char_to in enumerate(chars):
            if j > i:
                row_str += " --    "
            else:
                weight = attention_matrix[i, j]
                row_str += f" {weight:.3f} "
        print(row_str)

    print("\nStrongest attention connections:")
    top_indices = np.argsort(attention_matrix.flatten())[::-1][:5]
    for idx in top_indices:
        i, j = np.unravel_index(idx, attention_matrix.shape)
        if j <= i:
            print(f"  {i+1}. '{chars[i]}' (pos {i}) -> '{chars[j]}' (pos {j}): {attention_matrix[i, j]:.4f}")
