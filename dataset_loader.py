import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from PIL import Image

# ---------------------------------------------------------
# MOVED OUTSIDE: Windows requires this to be at the global 
# level so multiprocessing (num_workers > 0) can pickle it.
# ---------------------------------------------------------
class ValSubsetWrapper(torch.utils.data.Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
        
    def __getitem__(self, index):
        # Navigate nested subsets to find the base dataset
        current_subset = self.subset
        indices = [index]
        while hasattr(current_subset, 'dataset'):
            indices.append(current_subset.indices[indices[-1]])
            current_subset = current_subset.dataset
        
        base_dataset = current_subset
        real_index = indices[-1]
        
        # Handle ImageFolder (Tiny-ImageNet) vs Array Data (CIFAR)
        if isinstance(base_dataset, datasets.ImageFolder):
            path, y = base_dataset.samples[real_index]
            x = base_dataset.loader(path)
        else:
            # For CIFAR, data is stored in numpy arrays inside .data
            x, y = base_dataset.data[real_index], base_dataset.targets[real_index]
            x = Image.fromarray(x)
            
        if self.transform: 
            x = self.transform(x)
        return x, y
        
    def __len__(self): 
        return len(self.subset)

# ---------------------------------------------------------

def load_dataset(dataset_name='CIFAR10', batch_size=64, val_split=0.2, subset_fraction=1.0):
    data_dir = os.path.join(os.getcwd(), 'data')
    os.makedirs(data_dir, exist_ok=True)
    dataset_name = dataset_name.upper()

    if dataset_name == 'TINY_IMAGENET':
        tiny_imagenet_path = os.path.join(data_dir, 'tiny-imagenet-200', 'train')
        if not os.path.exists(tiny_imagenet_path):
            raise FileNotFoundError(f"Tiny-ImageNet not found at {tiny_imagenet_path}. Please download and extract it.")
        
        mean, std = (0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262)
        transform_train = transforms.Compose([
            transforms.RandomCrop(64, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), 
            transforms.Normalize(mean, std)
        ])
        transform_val = transforms.Compose([
            transforms.ToTensor(), 
            transforms.Normalize(mean, std)
        ])
        
        full_dataset = datasets.ImageFolder(tiny_imagenet_path, transform=transform_train)
        input_dim = 64 * 64 * 3  # 12,288 flattened
        output_dim = 200         # 200 classes
        
    elif dataset_name == 'CIFAR10':
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        transform_val = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        
        full_dataset = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform_train)
        input_dim = 32 * 32 * 3  # 3072 flattened
        output_dim = 10          # 10 classes

    elif dataset_name == 'CIFAR100':
        mean, std = (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        transform_val = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        
        full_dataset = datasets.CIFAR100(data_dir, train=True, download=True, transform=transform_train)
        input_dim = 32 * 32 * 3  # 3072 flattened
        output_dim = 100         # 100 classes
        
    else:
        raise ValueError(f"Dataset {dataset_name} not supported.")

    generator = torch.Generator().manual_seed(42)

    # Proxy Subsetting
    if subset_fraction < 1.0:
        subset_size = max(1, int(len(full_dataset) * subset_fraction))
        ignore_size = len(full_dataset) - subset_size
        full_dataset, _ = random_split(full_dataset, [subset_size, ignore_size], generator=generator)

    # Train / Val Split
    train_size = int((1 - val_split) * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_subset, val_subset = random_split(full_dataset, [train_size, val_size], generator=generator)

    # Apply the globally defined wrapper
    val_subset = ValSubsetWrapper(val_subset, transform_val)
    
    # Initialize DataLoaders
    # Initialize DataLoaders
    # FIX: Set num_workers=0 to prevent Windows background worker crashes
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    
    return train_loader, val_loader, input_dim, output_dim
