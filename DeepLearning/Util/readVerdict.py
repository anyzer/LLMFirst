import torch
import torch.nn.functional as F
from torch.autograd import grad
from pathlib import Path
import re

file_path = Path.cwd() / "data" / "TEXT" / "the-verdict.txt"
print(file_path)

with file_path.open("r") as file:
    raw_text = file.read()

print("Total Number: ", len(raw_text))
print(raw_text[:30])

preprocessed = re.split(r'([,.?_!"()\']|--|\s)', raw_text)
preprocessed = [item.strip() for item in preprocessed if item.strip()]
print("Preprocessed: ", len(preprocessed))
print(preprocessed[:30])

all_words = sorted(list(set(preprocessed)))
all_words.extend(["<|endoftext|>","<|unk|>"])
vocab_size = len(all_words)
print("vocab_size: " ,vocab_size)

vocab = {token:integer for integer,token in enumerate(all_words)}
for i, item in enumerate(vocab.items()):
    print(item)
    if i > 10:
        break

