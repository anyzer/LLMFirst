import torch
import torch.nn.functional as F
from torch.autograd import grad
from pathlib import Path
import re
from importlib.metadata import version
import tiktoken
from torch.utils.data import Dataset
from torch.utils.data import DataLoader #changchone
from multiprocessing import Process, freeze_support, set_start_method

import threading

class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride): 
        self.tokenizer = tokenizer
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt) #A

        for i in range(0, len(token_ids) - max_length, stride): 
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self): #C
        return len(self.input_ids)

    def __getitem__(self, idx): #D
        return self.input_ids[idx], self.target_ids[idx]
    
def create_dataloader_v1(
        txt, batch_size = 4,max_length=256, 
        stride=128, shuffle=True, drop_last=True):
    tokenizer = tiktoken.get_encoding("gpt2") #A
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride) #B
    dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=True)
    return dataloader

 
stop_event = threading.Event


try:
    vocab_size = 50257
    output_dim = 256
    token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

    stop_event.wait

    file_path = Path.cwd() / "data" / "TEXT" / "the-verdict.txt"
    with file_path.open("r") as file:
        raw_text = file.read()

    dataloader = create_dataloader_v1(
        raw_text, batch_size=8, max_length=4, stride=4, shuffle=False)
        
    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)

    print("Token IDs:\n", inputs)
    print("\nInputs shape:\n", inputs.shape)
    print("Input Size: ", len(inputs))

    token_embeddings = token_embedding_layer(inputs)
    print(token_embeddings.shape)

except KeyboardInterrupt:
    print("Main thread exiting ...")
    stop_event.set




