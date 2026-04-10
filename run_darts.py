import os
import pandas as pd
import matplotlib.pyplot as plt
from src.dataset_loader import load_dataset
from src.darts_searcher import run_darts_search
from darts_final_eval import run_complete_training_and_eval

def ensure_dir_for_file(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def plot_nas_results(eval_results, dataset_name):
    """Plots Final Stacked Accuracy vs. The Epoch the cell was found."""
    epochs = [r["search_epoch"] for r in eval_results]
    accuracies = [r["final_accuracy"] for r in eval_results]
    blueprints = [r["blueprint"] for r in eval_results]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, accuracies, marker='o', linestyle='-', color='b', label='Stacked Model Accuracy')
    
    # Annotate points with the blueprint name
    for i, txt in enumerate(blueprints):
        plt.annotate(txt, (epochs[i], accuracies[i]), textcoords="offset points", xytext=(0,10), ha='center')

    plt.title(f"NAS Search Trajectory: Final Accuracy on {dataset_name}")
    plt.xlabel("Search Epoch (When Cell was Discovered)")
    plt.ylabel("Final Accuracy (After Stacking & Training)")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    plot_path = os.path.join("results", "darts_trajectory_plot.png")
    plt.savefig(plot_path)
    print(f"📈 Trajectory plot saved to {plot_path}")
    plt.show()

def run_and_log_darts():
    dataset = 'TINY_IMAGENET'
    eval_dataset = 'CIFAR100' 
    search_epochs = 25
    
    # 1. SEARCH PHASE
    train_loader, val_loader, input_dim, output_dim = load_dataset(dataset, subset_fraction=0.1)
    raw_results = run_darts_search(train_loader, val_loader, input_dim, output_dim, epochs=search_epochs)
    
    processed_logs = []
    for res in raw_results:
        processed_logs.append({
            "epoch": res['epoch'],
            "search_accuracy": round(res['search_accuracy'], 4),
            "derived_blueprint": res.get('derived_blueprint', 'Unknown'),
            "total_time_s": round(res['total_time_s'], 2)
        })
    
    # 2. EVALUATION PHASE (Snapshots)
    # Picking 5 points across the search to see the progress
    milestones = [0, 9, 24]
    eval_results = []

    for idx in milestones:
        log_entry = processed_logs[idx]
        blueprint = log_entry['derived_blueprint']
        search_epoch = log_entry['epoch']

        print(f"\n▶️ Evaluating Blueprint found at Epoch {search_epoch}: {blueprint}")
        
        # Train the stacked version from scratch
        final_acc, final_err = run_complete_training_and_eval(
            blueprint=blueprint, 
            target_dataset=eval_dataset, 
            layers=12, 
            epochs=5 # Reduced epochs for faster plotting; increase for final paper
        )
        
        eval_results.append({
            "search_epoch": search_epoch,
            "blueprint": blueprint,
            "final_accuracy": final_acc
        })

    # 3. PLOTTING
    plot_nas_results(eval_results, eval_dataset)

if __name__ == "__main__":
    run_and_log_darts()