
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import numpy as np
import os
from sklearn.manifold import TSNE

def plot_loss_and_acc(history, metrics, save_path, title="Loss & accuracy"):
    loss_keys = [k for k in history[0] if k != "epoch"]
    epochs = [h["epoch"] for h in history]
    has_acc = bool(metrics)
    if has_acc:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                       gridspec_kw={"height_ratios": [3, 2]})
    else:
        fig, ax1 = plt.subplots(figsize=(8, 5))
        ax2 = None
    for k in loss_keys:
        values = [
            v.detach().cpu().item() if torch.is_tensor(v) else v
            for v in [h[k] for h in history]
        ]
        ax1.plot(epochs, values, label=k, linewidth=1.3)
    ax1.set_ylabel("loss"); ax1.set_title(title)
    ax1.legend(framealpha=0.9); ax1.grid(True, alpha=0.3)
    if ax2 is not None:
        me = [m["epoch"] for m in metrics]
        ax2.plot(me, [m["test_acc"] * 100 for m in metrics], "-o", markersize=3,
                 label="test_acc", linewidth=1.5, color="tab:red")
        ax2.set_xlabel("epoch"); ax2.set_ylabel("test accuracy (%)")
        ax2.legend(framealpha=0.9); ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120); plt.close(fig)
    return save_path

def visualize_tsne(model, data, cfg, out_dir="./outputs"):
    model.eval()
    with torch.no_grad():
        res = model.embed(data)

    if hasattr(data, "y") and data.y is not None:
        labels = data.y.cpu().numpy()
    else:
        print("Warning: data.y is None. t-SNE will be drawn without class color.")
        labels = None

    num_nodes = res["H"].shape[0] if "H" in res else res["Z"].shape[0]
    sample_rate = float(cfg.get("tsne_sample_rate", 1.0))
    
    if 0.0 < sample_rate < 1.0:
        num_samples = int(num_nodes * sample_rate)
        np.random.seed(42) 
        sample_indices = np.random.choice(num_nodes, num_samples, replace=False)
        print(f"Sampling enabled: {sample_rate*100:.1f}% nodes retained ({num_samples}/{num_nodes}).")
    else:
        sample_indices = None

    os.makedirs(out_dir, exist_ok=True)

    features_to_plot = ["H", "Z"]
    for feat_type in features_to_plot:
        if feat_type not in res:
            print(f"Warning: Feature '{feat_type}' not found in model embeddings. Skipped.")
            continue
            
        feat = res[feat_type].cpu().numpy()
        
        if sample_indices is not None:
            feat = feat[sample_indices]
            current_labels = labels[sample_indices] if labels is not None else None
        else:
            current_labels = labels
            
        print(f"Running t-SNE for feature '{feat_type}' with shape {feat.shape}...")
        
        tsne = TSNE(n_components=2, perplexity=cfg.get("tsne_perplexity", 30), 
                    learning_rate=cfg.get("tsne_lr", "auto"), max_iter=1000, random_state=42)
        feat_2d = tsne.fit_transform(feat)

        plt.figure(figsize=(10, 8))
        if current_labels is not None:
            scatter = plt.scatter(feat_2d[:, 0], feat_2d[:, 1], c=current_labels, cmap="jet", s=15, alpha=0.7)
            plt.colorbar(scatter)
        else:
            plt.scatter(feat_2d[:, 0], feat_2d[:, 1], s=15, alpha=0.7, color='blue')
            
        plt.title(f"t-SNE Visualization of Latent Space ({feat_type})")
        plt.axis("off")
        
        save_path = os.path.join(out_dir, f"tsne_{feat_type}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"t-SNE plot for '{feat_type}' successfully saved to {save_path}")