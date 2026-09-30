from qubittune.data import load_mnist


x_train, y_train, x_val, y_val = load_mnist(
    train_samples=800,
    val_samples=200,
    seed=42
)

print("Training images:", x_train.shape)
print("Training labels:", y_train.shape)
print("Validation images:", x_val.shape)
print("Validation labels:", y_val.shape)