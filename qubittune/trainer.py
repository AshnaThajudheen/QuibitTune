"""One training loop for every model except ConceptNet."""
import torch
from torch import nn

from .metrics import confusion_matrix, scores
from .models import build
from .reproducibility import get_device, set_seed

OPTIMIZERS = {
    "Adam": lambda p, lr, wd: torch.optim.Adam(p, lr=lr, weight_decay=wd),
    "SGD": lambda p, lr, wd: torch.optim.SGD(p, lr=lr, weight_decay=wd, momentum=0.9),
    "RMSprop": lambda p, lr, wd: torch.optim.RMSprop(p, lr=lr, weight_decay=wd),
    "AdamW": lambda p, lr, wd: torch.optim.AdamW(p, lr=lr, weight_decay=wd),
}


def predict(model, x, device, batch=256):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(part.to(device)).float().cpu() for part in x.split(batch)])


def train(kind, config, data, epochs, seed, metric="accuracy", patience=3, pretrained=True):
    """Returns (model at its best epoch, best validation score, history).

    history has one row per epoch: training loss, validation loss, validation score.
    Training stops early after `patience` epochs without a better score.
    """
    set_seed(seed)
    device = get_device()
    classes = data["n_classes"]
    x, y = data["x_train"], data["y_train"]
    model = build(kind, config, x[:1], classes, pretrained).to(device)
    optimizer = OPTIMIZERS[config["optimizer"]](
        [p for p in model.parameters() if p.requires_grad],
        config["learning_rate"], config["weight_decay"])
    weights = data.get("class_weights")
    loss_fn = nn.CrossEntropyLoss(weight=None if weights is None else weights.to(device))
    amp = device.type == "cuda"                 # mixed precision: faster, less memory
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, best_state, best_epoch, history = -1.0, None, 0, []

    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for index in torch.randperm(len(y)).split(config["batch_size"]):
            if len(index) < 2:                  # batch normalization needs two or more
                continue
            images, labels = x[index].to(device), y[index].to(device)
            if config.get("flip") and torch.rand(1).item() < 0.5:
                images = images.flip(-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                loss = loss_fn(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach() * len(index)
        output = predict(model, data["x_val"], device)
        value = scores(confusion_matrix(data["y_val"], output.argmax(1), classes))[metric]
        val_loss = nn.functional.cross_entropy(output, data["y_val"], weight=weights).item()
        history.append({"epoch": epoch, "train_loss": total.item() / len(y),
                        "val_loss": val_loss, "val_score": value})
        if history[-1]["train_loss"] != history[-1]["train_loss"]:
            raise RuntimeError("the loss became NaN (learning rate too high?)")
        if value > best:
            best, best_epoch = value, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model, best, history


def free_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_and_save(model, kind, config, data, path):
    """Score the held-out test set once, then save the model as .pt and .onnx."""
    device = get_device()
    output = predict(model, data["x_test"], device)
    matrix = confusion_matrix(data["y_test"], output.argmax(1), data["n_classes"])
    result = {"test_metrics": scores(matrix), "confusion": matrix.tolist(),
              "classes": data["classes"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    torch.save({"kind": kind, "config": config, "classes": data["classes"],
                "state": model.state_dict()}, path.with_suffix(".pt"))
    try:
        torch.onnx.export(model, (data["x_test"][:1],), str(path.with_suffix(".onnx")),
                          input_names=["input"], output_names=["output"])
    except Exception as error:                  # the .pt file is still saved
        print(f"  ONNX export skipped: {type(error).__name__}: {error}", flush=True)
    return result
