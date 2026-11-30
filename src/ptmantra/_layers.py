import torch


def masked_mean(x, mask, dim):
    return torch.where(mask[..., None], x, 0).sum(dim) / mask.sum(dim).clamp_min(1)[..., None]


def masked_softmax(scores, mask, dim=-1):
    scores = scores.float().masked_fill(~mask, -torch.inf)
    scores = torch.where(mask.any(dim, keepdim=True), scores, torch.zeros_like(scores))
    return scores.softmax(dim) * mask


def initialized(factory, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return factory()
