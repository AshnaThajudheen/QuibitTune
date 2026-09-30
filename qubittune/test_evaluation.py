import torch
from torchvision import datasets, transforms

from qubittune.search_space import decode
from qubittune.evaluate_candidate import evaluate_candidate


torch.manual_seed(42)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

dataset = datasets.MNIST(
    "data",
    train=True,
    download=True,
    transform=transform,
)

train_images = []
train_labels = []

val_images = []
val_labels = []

for i in range(1000):
    image, label = dataset[i]

    if i < 800:
        train_images.append(image)
        train_labels.append(label)
    else:
        val_images.append(image)
        val_labels.append(label)

x_train = torch.stack(train_images)
y_train = torch.tensor(train_labels)

x_val = torch.stack(val_images)
y_val = torch.tensor(val_labels)


# Test chromosome
bits = [0] * 16

config = decode(bits)

print("Configuration:")
print(config)

accuracy = evaluate_candidate(
    config,
    x_train,
    y_train,
    x_val,
    y_val,
    epochs=1,
    seed=42,
)

print(f"Validation accuracy: {accuracy:.2%}")