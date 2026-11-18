import argparse, json, os, random, time
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Subset
from src.data import get_loaders, get_real_loaders
from src.losses import masked_mse
from src.metrics import results_table
from src.models.cnn1d import CNN1D
from src.models.lstm import LSTMNet

def run(path, split_col, epochs, lr, patience, seed, out, n_overfit=None, variant="snv",
        schedule="none", sched_patience=5, model_name="cnn"):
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
        # smaller validation set in debug mode, so the check is quick (also for the slower LSTM)
        val_sub = Subset(loaders["val"].dataset, range(min(256, len(loaders["val"].dataset))))
        loaders["val"] = DataLoader(val_sub, batch_size=64)

    model = (CNN1D() if model_name == "cnn" else LSTMNet()).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_name} ({n_par:,} parameters)", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # learning-rate schedule: halve the learning rate when the validation loss has not
    # improved for `sched_patience` epochs (smaller steps -> calmer, finer convergence)
    sched = None
    if schedule == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=sched_patience, min_lr=1e-5)
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/config.json", "w") as f:   # record the settings of this run
        json.dump(dict(model=model_name, data=path, variant=variant, epochs=epochs, lr=lr, patience=patience, seed=seed,
                       schedule=schedule, sched_patience=sched_patience, overfit=n_overfit), f, indent=2)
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
                    if model_name == "lstm":   # standard safeguard for LSTMs: cap very large updates
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    opt.step()
                total += loss.item() * len(x)
                n += len(x)
        return total / n

    for ep in range(epochs):
        t0 = time.time()
        tr = epoch_loss(loaders["train"], True)
        va = epoch_loss(loaders["val"], False)
        sec = time.time() - t0
        cur_lr = opt.param_groups[0]["lr"]      # learning rate used in this epoch
        if sched is not None:
            sched.step(va)
        log.append(dict(epoch=ep, train=tr, val=va, lr=cur_lr, seconds=sec))
        print(f"epoch {ep:3d}  train {tr:.4f}  val {va:.4f}  lr {cur_lr:.1e}  ({sec:.1f} s)", flush=True)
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
    a.add_argument("--schedule", default="none", choices=["none", "plateau"],
                   help="plateau = halve the learning rate when validation loss stalls")
    a.add_argument("--sched-patience", type=int, default=5)
    a.add_argument("--model", default="cnn", choices=["cnn", "lstm"])
    a = a.parse_args()
    run(a.data, a.split, a.epochs, a.lr, a.patience, a.seed, a.out, a.overfit, a.variant,
        a.schedule, a.sched_patience, a.model)
