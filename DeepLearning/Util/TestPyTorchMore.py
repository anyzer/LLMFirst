import torch
from torch import nn, optim
import numpy as np
from torchvision.datasets import MNIST
import tiktoken
from GPTDatasetV1 import create_dataloader_v1

vocab_size = 50257
output_dim = 256

token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

token_embedding_layer

# embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
# print(embedding_layer.weight)

# # print(embedding_layer(torch.tensor([3])))
# print(embedding_layer(input_ids))


# tokenizer = tiktoken.get_encoding("gpt2")
# print(tokenizer.n_vocab)