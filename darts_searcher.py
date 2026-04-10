import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from sklearn.metrics import f1_score as sk_f1

# Import the efficiency profiler from your utils file
from src.utils import get_model_efficiency

# --- Standard Convolutional Block ---
class StdConv(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, padding):
        super().__init__()
        # In modern NAS, we always use Conv -> BatchNorm -> ReLU
        self.net = nn.Sequential(
            nn.Conv2d(C_in, C_out, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(C_out),
            nn.ReLU()
        )
    def forward(self, x):
        return self.net(x)

# --- The Convolutional DARTS Cell ---
class DartsCell(nn.Module):
    def __init__(self, num_classes=200, init_channels=32):
        super().__init__()
        
        # 1. Stem: Extracts initial features and stabilizes the image data
        self.stem = nn.Sequential(
            nn.Conv2d(3, init_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU()
        )
        
        # 2. The Search Space: A mixed operation layer
        # These are the standard candidate operations used in modern NAS papers
        self.options = nn.ModuleList([
            StdConv(init_channels, init_channels, kernel_size=3, padding=1), # 3x3 Conv
            StdConv(init_channels, init_channels, kernel_size=5, padding=2), # 5x5 Conv
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),                # 3x3 MaxPool
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),                # 3x3 AvgPool
            nn.Identity()                                                    # Skip Connection
        ])
        
        # Alpha parameters (architecture weights)
        self.alphas = nn.Parameter(torch.randn(len(self.options)) * 1e-3)
        
        # 3. Tail: Global Average Pooling converts any spatial resolution to 1x1
        self.global_pooling = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(init_channels, num_classes)

    def forward(self, x):
        x = self.stem(x)
        
        # Apply weighted sum of all candidate operations
        weights = F.softmax(self.alphas, dim=-1)
        mixed = sum(w * op(x) for w, op in zip(weights, self.options))
        
        out = self.global_pooling(mixed)
        out = out.view(out.size(0), -1) # Flatten ONLY at the very end
        return self.classifier(out)

def run_darts_search(train_loader, val_loader, input_dim, output_dim, epochs=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # input_dim is ignored here because Conv2d handles spatial dimensions dynamically
    model = DartsCell(num_classes=output_dim).to(device)
    criterion = nn.CrossEntropyLoss()

    # Bi-level optimization setup
    optimizer_w = torch.optim.Adam(
        [p for n, p in model.named_parameters() if n != 'alphas'], lr=1e-3
    )
    optimizer_a = torch.optim.Adam([model.alphas], lr=3e-3)

    results = []
    val_iter = iter(val_loader)
    search_start_time = time.time()

    for epoch in range(epochs):
        epoch_start = time.time()
        model.train()
        
        # --- Step 1: Update architecture params (alphas) on val batch ---
        try:
            x_val, y_val = next(val_iter)
        except StopIteration:
            val_iter = iter(val_loader)
            x_val, y_val = next(val_iter)

        # No flattening! Keep it as a 4D Image Tensor
        x_val = x_val.to(device)
        y_val = y_val.to(device)
        
        optimizer_w.zero_grad()
        optimizer_a.zero_grad()
        loss_a = criterion(model(x_val), y_val)
        loss_a.backward()
        optimizer_a.step()

        # --- Step 2: Update weights on training batches ---
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer_w.zero_grad()
            loss_w = criterion(model(x), y)
            loss_w.backward()
            optimizer_w.step()

        # --- Evaluate on full validation set ---
        model.eval()
        correct, total = 0, 0
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                preds = model(x).argmax(dim=1)
                
                correct += (preds == y).sum().item()
                total += y.size(0)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        acc = correct / total
        f1 = sk_f1(all_labels, all_preds, average='macro', zero_division=0)
        
        # --- NEW: Extract the Snapshot (Genotype) ---
        # Look at the alphas and pick the index of the highest weight
        best_op_index = model.alphas.argmax().item()
        
        # Map the index back to the human-readable operation name
        op_names = ['3x3 Conv', '5x5 Conv', 'MaxPool', 'AvgPool', 'Skip']
        current_best_op = op_names[best_op_index]
        
        # Optional: Print all current alphas so you can watch them compete in the console
        current_alphas = F.softmax(model.alphas, dim=-1).detach().cpu().numpy()
        alpha_str = f"[3x3: {current_alphas[0]:.2f} | 5x5: {current_alphas[1]:.2f} | Max: {current_alphas[2]:.2f} | Avg: {current_alphas[3]:.2f} | Skip: {current_alphas[4]:.2f}]"
        # --------------------------------------------
        
        # Profile hardware metrics (Params, FLOPs)
        params, flops, latency, memory_mb = get_model_efficiency(model, input_dim)
        
        epoch_time = time.time() - epoch_start
        cumulative_time = time.time() - search_start_time
        
        results.append({
            "epoch": epoch + 1,
            "search_accuracy": acc, 
            "f1_score": f1,
            "params": params, 
            "flops": flops,
            "epoch_time_s": epoch_time,
            "total_time_s": cumulative_time,
            "derived_blueprint": current_best_op 
        })
        
        print(f"DARTS Epoch {epoch+1}/{epochs} | Search Acc: {acc:.4f} | Best Op: {current_best_op} | {alpha_str}")

    return results