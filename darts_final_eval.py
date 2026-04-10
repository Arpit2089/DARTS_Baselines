import torch
import torch.nn as nn
from src.dataset_loader import load_dataset
from src.final_darts_network import StackedDartsModel

def run_complete_training_and_eval(blueprint, target_dataset='TINY_IMAGENET', layers=12, epochs=50):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Data
    # Using 1.0 fraction to ensure the model sees the entire dataset for final training
    train_loader, val_loader, _, n_classes = load_dataset(target_dataset, subset_fraction=1.0)
    
    # 2. Build the full-scale stacked model
    model = StackedDartsModel(blueprint=blueprint, num_classes=n_classes, layers=layers).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # --- PHASE 1: FULL TRAINING ---
    print(f"🔄 Training {blueprint} (Layers: {layers}) for {epochs} epochs...")
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        
        # Simple progress update
        if (epoch + 1) % 5 == 0:
            print(f"   > Progress: Epoch {epoch+1}/{epochs} complete.")

    # --- PHASE 2: FINAL EVALUATION ---
    print(f"\n🎯 Training finished. Commencing final evaluation on {target_dataset}...")
    model.eval()
    correct, total = 0, 0
    
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            correct += (outputs.argmax(1) == y).sum().item()
            total += y.size(0)
    
    final_acc = correct / total
    final_error = 1.0 - final_acc

    print("-" * 30)
    print(f"FINAL RESULTS FOR {blueprint}")
    print(f"Final Validation Accuracy: {final_acc:.4f}")
    print(f"Final Validation Error:    {final_error:.4f}")
    print("-" * 30)
    
    return final_acc, final_error

if __name__ == "__main__":
    # Example: Run the full process for a specific architecture
    run_complete_training_and_eval(blueprint='3x3 Conv', layers=16, epochs=50)