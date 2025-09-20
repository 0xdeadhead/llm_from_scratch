from torch.utils.data import Dataset
import torch


class TokenDataSet(Dataset):
    def __init__(self, tokens: list[int], context_len: int):
        total_tokens = len(tokens)
        dataset = []
        for i in range(0, total_tokens - context_len - 1):
            dataset.append(
                [tokens[i : i + context_len], tokens[i + 1 : i + context_len + 1]]
            )
        self.dataset = torch.tensor(dataset)

    def __getitem__(self, _idx):
        return self.dataset[_idx][0], self.dataset[_idx][1]

    def __len__(self):
        return self.dataset.shape[0]
