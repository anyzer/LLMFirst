import torch
import torch.nn.functional as F
from torch.autograd import grad
from pathlib import Path
import re
from importlib.metadata import version
import tiktoken

class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab #A
        self.int_to_str = {i:s for s,i in vocab.items()} #B

    def encode(self, text):
        preprocessed = re.split(r'([,.?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        preprocessed = [item if item in self.str_to_int #A
                        else "<|unk|>" for item in preprocessed]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids
    
    def decode(self, ids): #D
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text) #E
        return text
        
from readVerdict import vocab

tokenizer = SimpleTokenizerV1(vocab)
text = """"It's the last he painted, you know," Mrs. Gisburn said."""
ids = tokenizer.encode(text)
print(ids)
print(tokenizer.decode(ids))

text1 = "Hello, do you like tea?"
text2 = "In the sunlit terraces of the palace."
text = " <|endoftext|> ".join((text1, text2))
print(tokenizer.encode(text1))
print(tokenizer.encode(text2))
print(tokenizer.encode(text))
print(tokenizer.decode(tokenizer.encode(text)))

print("tiktoken version: ", version("tiktoken"))
tokenizer = tiktoken.get_encoding("gpt2")
integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
print(integers)   
strings = tokenizer.decode(integers)
print(strings)

file_path = Path.cwd() / "data" / "TEXT" / "the-verdict.txt"

with file_path.open("r") as file:
    raw_text = file.read()

enc_text=tokenizer.encode(raw_text)
print("enc_text length: ", len(enc_text))

enc_sample = enc_text[50:]
context_size = 4
x = enc_sample[:context_size]
y = enc_sample[1:context_size+1]

print(f"x: {x}")
print(f"y:      {y}")


