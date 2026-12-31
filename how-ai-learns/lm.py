"""Loads the GPT-2 models that OpenAI trained. The first run downloads them from Hugging Face."""
import os
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Model, GPT2Tokenizer

# To use a copy on your disk, set these to folders with the model files.
NAMES = dict(gpt2=os.environ.get('GPT2_SMALL', 'openai-community/gpt2'),
             medium=os.environ.get('GPT2_MEDIUM', 'openai-community/gpt2-medium'))


def tokenizer():
    return GPT2Tokenizer.from_pretrained(NAMES['gpt2'])


def load(n='gpt2'):
    """Tokenizer and pretrained model."""
    return tokenizer(), GPT2LMHeadModel.from_pretrained(NAMES[n], attn_implementation='eager', dtype='float32').eval()
