import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


def load_emnist(visualize=False, num_samples=10):
    """
    Load EMNIST (digits + letters) dataset.
    Uses 'byclass' split → 62 classes.
    """
    print("Starting EMNIST data loading...")


    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: torch.rot90(x, -1, [1, 2])),
        transforms.Lambda(lambda x: torch.flip(x, [1]))
    ])

    print("Loading EMNIST dataset...")
    train_dataset = datasets.EMNIST(
        root="./data",
        split="byclass",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.EMNIST(
        root="./data",
        split="byclass",
        train=False,
        download=True,
        transform=transform
    )

    print(f"✓ Training images: {len(train_dataset)}")
    print(f"✓ Test images: {len(test_dataset)}")
    print("✓ Total classes: 62")

    image, label = train_dataset[0]
    print("\nDataset Info:")
    print(f"  Image shape: {image.shape}")
    print(f"  Label: {label}")
    
    visualize=True

    if visualize:
        visualize_samples(train_dataset, num_samples)

    print("\n✅ SUCCESS! EMNIST loaded correctly!")
    return train_dataset, test_dataset


def visualize_samples(dataset, num_samples=10, save_path="emnist_samples.png"):
    rows = 2
    cols = (num_samples + 1) // 2

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    fig.suptitle("Sample EMNIST Characters", fontsize=16)

    for i in range(num_samples):
        r = i // cols
        c = i % cols
        ax = axes[r, c] if rows > 1 else axes[c]

        image, label = dataset[i]
        ax.imshow(image.squeeze(), cmap="gray")
        ax.set_title(f"Label: {label}")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"✓ Saved visualization to {save_path}")


load_emnist()