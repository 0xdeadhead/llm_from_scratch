import tiktoken
import re
import PyPDF2
import torch
from src.components.GPT2Model import GPT2
from src.components.TokenDataSet import TokenDataSet
from torch.utils.data import DataLoader
from torch.nn.functional import cross_entropy


def tokenize(text: str):
    tokenizer = tiktoken.get_encoding("gpt2")
    return tokenizer, tokenizer.encode(text)


def init_token_dataset(text: str, context_len: int):
    tokenizer, tokens = tokenize(text)
    token_dataset = TokenDataSet(context_len=context_len, tokens=tokens)
    return tokenizer, token_dataset


def init_token_dataloader(token_dataset: TokenDataSet, batch_size: int, shuffle: bool):
    return DataLoader(dataset=token_dataset, batch_size=batch_size, shuffle=shuffle)


def sample_text_dataset():
    with open(
        "/Users/ragulasaikumar/Downloads/crime-and-punishment.pdf", "rb"
    ) as pdf_file:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        page_num = 0
        for page in pdf_reader.pages:
            if page_num >= 6 and page_num <= 20:
                curr_page_text = page.extract_text()
                text += curr_page_text
            page_num += 1
    heading_pattern = "\d* Free eBooks at Planet eBook\.com|Crime and Punishment\s*\d*"
    text = re.sub(heading_pattern, "", text)
    text = re.sub("Chapter [A-Z]{1,3}", "", text)
    text = text.replace(" -\n", "").replace("\n", "").replace("\x18", "")
    return text.lower()


def generate_text(
    model: GPT2, max_new_tokens: int, tokens: torch.Tensor, context_len: int
):
    for _ in range(max_new_tokens):
        tokens_in_ctx = tokens[:, -context_len:]
        logits = model(tokens_in_ctx)  # b_size * context_len * vocab_size
        probs = torch.softmax(logits[:, -1, :], dim=-1)
        new_tokens = torch.argmax(probs, dim=-1, keepdim=True)
        tokens = torch.cat((tokens, new_tokens), dim=-1)
    return tokens


def calculate_loss(out_logits: torch.Tensor, targets: torch.Tensor):
    return cross_entropy(out_logits.flatten(0, 1), targets.flatten())


if __name__ == "__main__":
    model = torch.load("gpt2_underground", map_location="mps", weights_only=False)
    text = "Hello, how are"
    tokenizer = tiktoken.get_encoding("gpt2")
    sample_encodings = (
        torch.tensor(tokenizer.encode(text)).unsqueeze(0).to(torch.device("mps"))
    )
    encodings = generate_text(
        model=model, max_new_tokens=100, tokens=sample_encodings, context_len=256
    )
    print(tokenizer.decode(encodings.squeeze(0).tolist()))

if __name__ == "__main_":
    sample_text = sample_text_dataset()
    context_len = 256
    batch_size = 4
    embedding_dim = 768
    tokenizer, token_dataset = init_token_dataset(
        text=sample_text, context_len=context_len
    )
    token_dataloader = init_token_dataloader(
        token_dataset=token_dataset, batch_size=batch_size, shuffle=True
    )
    model = GPT2(
        dropout_rate=0.3,
        context_len=context_len,
        vocab_size=tokenizer.n_vocab,
        embedding_dim=embedding_dim,
        include_bias=False,
        n_heads=12,
        n_layers=12,
    )

    device = torch.device("mps")
    text = "Hello, how are"
    sample_encodings = tokenizer.encode(text)
    tokenizer = tiktoken.get_encoding("gpt2")
    encodings = torch.tensor(tokenizer.encode(text=text)).unsqueeze(0)
    optimizer = torch.optim.AdamW(
        params=model.parameters(), lr=0.00001, weight_decay=0.0005
    )
    # print(torch.backends.mps.is_available())
    model.to(device=device)
    epochs = 10
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        batches = 0
        for x, y in token_dataloader:
            x = x.to(device)
            y = y.to(device)
            loss = calculate_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss
            batches += 1
        print(f"Loss:{total_loss/batches}")
        model.eval()
        print(
            generate_text(
                model=model,
                max_new_tokens=10,
                context_len=context_len,
                tokens=torch.tensor(sample_encodings).unsqueeze(0).to(device=device),
            )
        )
    print("just kept")
