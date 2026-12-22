from torch.utils.data import TensorDataset, DataLoader

train_dataset = TensorDataset(X, Y)

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True
)

for images, masks in train_loader:
    print(images.shape)
    print(masks.shape)
    break