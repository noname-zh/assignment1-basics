import torch

def softmax(x: torch.Tensor, i: int = -1) -> torch.Tensor:
    x_max = torch.max(x, dim=i, keepdim=True)[0]
    e_x = torch.exp(x - x_max)
    return e_x / e_x.sum(dim=i, keepdim=True)


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logsumexp = torch.logsumexp(logits, dim=-1)
    targets_logits = logits.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return (logsumexp - targets_logits).mean()