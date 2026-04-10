import torch
import torch.nn as nn
import time 

def get_model_efficiency(model, input_dim):
    """
    Profiles the given model and returns:
    total_params, approx_flops, avg_latency_seconds, peak_memory_mb
    """
    device = next(model.parameters()).device
    model.eval()

    # 1. Parameter count
    total_params = sum(p.numel() for p in model.parameters())

    # 2. Reconstruct the 4D Image Shape based on the input_dim
    if input_dim == 12288:
        shape = (1, 3, 64, 64)  # Tiny-ImageNet
    elif input_dim == 3072:
        shape = (1, 3, 32, 32)  # CIFAR-10/100
    elif input_dim == 784:
        shape = (1, 1, 28, 28)  # MNIST
    else:
        shape = (1, input_dim)  # Fallback for flat data
        
    dummy_input = torch.randn(*shape).to(device)

    # 3. Dynamic FLOPs Calculation via Forward Hooks
    flops_count = [0]
    
    def conv_hook(self, input, output):
        # FIX: 'output' is a tensor, so we just call .size() directly
        batch_size, _, output_height, output_width = output.size()
        kernel_ops = self.kernel_size[0] * self.kernel_size[1] * (self.in_channels / self.groups)
        bias_ops = 1 if self.bias is not None else 0
        # Multi-Add operations
        flops = batch_size * self.out_channels * output_height * output_width * (kernel_ops + bias_ops)
        flops_count[0] += flops * 2 
        
    def linear_hook(self, input, output):
        batch_size = output.size(0)
        weight_ops = self.weight.nelement()
        bias_ops = self.bias.nelement() if self.bias is not None else 0
        flops_count[0] += batch_size * (weight_ops + bias_ops) * 2

    # Register hooks
    handles = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
            
    # Trigger a forward pass to engage the hooks and count FLOPs
    with torch.no_grad():
        model(dummy_input)
        
    # Clean up hooks
    for h in handles:
        h.remove()
        
    total_flops = flops_count[0]

    # 4. Latency
    with torch.no_grad():
        for _ in range(10): # Warm-up
            _ = model(dummy_input)
            
    start = time.time()
    with torch.no_grad():
        for _ in range(100):
            _ = model(dummy_input)
    avg_latency = (time.time() - start) / 100

    # 5. Peak memory (MB)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            _ = model(dummy_input)
        peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        peak_memory_mb = (total_params * 4) / (1024 ** 2)

    return total_params, total_flops, avg_latency, peak_memory_mb