import argparse, os, random, time
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Subset
from src.data import get_loaders, get_real_loaders
from src.losses import masked_mse
from src.metrics import results_table
from src.models.cnn1d import CNN1D

def run(path, split_col, epochs, lr, patience, seed, out, n_overfit=None, variant="snv"):
    # fix the random seeds so results can be repeated
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", dev, "| CPU threads:", torch.get_num_threads())

    if path == "real":   # partner's files in data/ (random split from split_ids.csv)
        loaders, sc = get_real_loaders("data", variant)
    else:                # dummy parquet, as before
        loaders, sc = get_loaders(path, split_col)
    for k, l in loaders.items():
        print(f"{k}: {len(l.dataset)} samples, input shape {tuple(l.dataset[0][0].shape)}")

    if n_overfit:  # debug mode: train on only a handful of samples
        sub = Subset(loaders["train"].dataset, range(n_overfit))
        loaders["train"] = DataLoader(sub, batch_size=n_overfit, shuffle=True)

    model = CNN1D().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    os.makedirs(out, exist_ok=True)
    best, bad, log = float("inf"), 0, []

    def epoch_loss(loader, train):
        model.train(train)                      # train mode or eval mode
        total, n = 0.0, 0
        with torch.set_grad_enabled(train):     # no gradients when validating
            for x, y, m in loader:
                x, y, m = x.to(dev), y.to(dev), m.to(dev)
                loss = masked_mse(model(x), y, m)
                if train:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                total += loss.item() * len(x)
                n += len(x)
        return total / n

    for ep in range(epochs):
        t0 = time.time()
        tr = epoch_loss(loaders["train"], True)
        va = epoch_loss(loaders["val"], False)
        sec = time.time() - t0
        log.append(dict(epoch=ep, train=tr, val=va, seconds=sec))
        print(f"epoch {ep:3d}  train {tr:.4f}  val {va:.4f}  ({sec:.1f} s)", flush=True)
        if va < best:                           # new best model: save it
            best, bad = va, 0
            torch.save(model.state_dict(), f"{out}/best.pth")
        else:
            bad += 1
            if bad >= patience:
                print("early stopping")
                break
    pd.DataFrame(log).to_csv(f"{out}/log.csv", index=False)

    # test the best saved model, in original units
    model.load_state_dict(torch.load(f"{out}/best.pth", weights_only=True))
    model.eval()
    P, T = [], []
    with torch.no_grad():
        for x, y, m in loaders["test"]:
            P.append(model(x.to(dev)).cpu().numpy())
            T.append(np.where(m.numpy() > 0, y.numpy(), np.nan))
    P = sc.inverse(np.concatenate(P))
    T = sc.inverse(np.concatenate(T))
    tab = results_table(T, P)
    print(tab.round(3))
    tab.to_csv(f"{out}/results.csv")
    np.save(f"{out}/test_pred.npy", P)          # kept for scatter plots later
    np.save(f"{out}/test_true.npy", T)

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data/dummy.parquet", help='path to dummy parquet, or "real"')
    a.add_argument("--variant", default="snv", choices=["raw", "snv", "sg"], help="X file for --data real")
    a.add_argument("--split", default="split_random")
    a.add_argument("--epochs", type=int, default=100)
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--patience", type=int, default=15)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--out", default="runs/dummy_cnn")
    a.add_argument("--overfit", type=int, default=None)
    a = a.parse_args()
    run(a.data, a.split, a.epochs, a.lr, a.patience, a.seed, a.out, a.overfit, a.variant)
