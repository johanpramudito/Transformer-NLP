## Alexander Johan Pramudito
## NIM: 22/492990/TK/53976

import numpy as np

class SimpleTokenizer:
    """Tokenizer tingkat karakter sederhana."""
    def __init__(self, corpus):
        self.special_tokens = ['<PAD>', '<UNK>', '<BOS>', '<EOS>']
        chars = sorted(list(set(corpus)))
        self.chars = self.special_tokens + chars
        self.char_to_id = {ch: i for i, ch in enumerate(self.chars)}
        self.id_to_char = {i: ch for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    def encode(self, text):
        return [self.char_to_id.get(c, self.char_to_id['<UNK>']) for c in text]

    def decode(self, ids):
        return "".join([self.id_to_char.get(i, '<UNK>') for i in ids])
