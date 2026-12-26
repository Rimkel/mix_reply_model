from torch.optim import AdamW


def make_optimizer(model, train):
    return AdamW((p for p in model.parameters() if p.requires_grad),
                 lr=train["learning_rate"], weight_decay=train["weight_decay"])
