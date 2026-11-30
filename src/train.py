import argparse, json, os, random, time
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Subset
from src.data import get_loaders, get_real_loaders
from src.losses import masked_mse
from src.metrics import results_table
from src.models.build import build_model
from src.augment import augment


def run(a):
    # fix the random seeds so results can be repeated
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", dev, "| CPU threads:", torch.get_num_threads())

    if a.data == "real":   # partner's files in data/ (random split from split_ids.csv)
        loaders, sc = get_real_loaders("data", a.variant, factor=a.factor)
    else:                  # dummy parquet, as before
        loaders, sc = get_loaders(a.data, a.split)
    for k, l in loaders.items():
        print(f"{k}: {len(l.dataset)} samples, input shape {tuple(l.dataset[0][0].shape)}")

    if a.overfit:  # debug mode: train on only a handful of samples
        sub = Subset(loaders["train"].dataset, range(a.overfit))
        loaders["train"] = DataLoader(sub, batch_size=a.overfit, shuffle=True)
        # smaller validation set in debug mode, so the check is quick
        val_sub = Subset(loaders["val"].dataset, range(min(256, len(loaders["val"].dataset))))
        loaders["val"] = DataLoader(val_sub, batch_size=64)

    cfg = vars(a).copy()
    model = build_model(cfg).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"Model: {a.model} ({n_par:,} parameters)", flush=True)
    if a.wd > 0:   # weight decay (AdamW): keeps weights small, a regulariser against overfitting
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    else:          # original optimiser (all earlier runs)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    # learning-rate schedule: halve the learning rate when the validation loss has not
    # improved for `sched_patience` epochs (smaller steps -> calmer, finer convergence)
    sched = None
    if a.schedule == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=a.sched_patience, min_lr=1e-5)
    os.makedirs(a.out, exist_ok=True)
    cfg["n_parameters"] = n_par
    with open(f"{a.out}/config.json", "w") as f:   # record the settings of this run
        json.dump(cfg, f, indent=2)
    best, bad, log = float("inf"), 0, []

    def epoch_loss(loader, train):
        model.train(train)                      # train mode or eval mode
        total, n = 0.0, 0
        with torch.set_grad_enabled(train):     # no gradients when validating
            for x, y, m in loader:
                x, y, m = x.to(dev), y.to(dev), m.to(dev)
                if train and a.augment == "basic":   # augmentation: training batches only
                    x = augment(x, a.aug_strength)
                loss = masked_mse(model(x), y, m)
                if train:
                    opt.zero_grad()
                    loss.backward()
                    if a.model == "lstm":   # standard safeguard for LSTMs: cap very large updates
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    opt.step()
                total += loss.item() * len(x)
                n += len(x)
        return total / n

    for ep in range(a.epochs):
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
            torch.save(model.state_dict(), f"{a.out}/best.pth")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping")
                break
    pd.DataFrame(log).to_csv(f"{a.out}/log.csv", index=False)

    # test the best saved model, in original units
    model.load_state_dict(torch.load(f"{a.out}/best.pth", weights_only=True))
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
    tab.to_csv(f"{a.out}/results.csv")
    np.save(f"{a.out}/test_pred.npy", P)          # kept for scatter plots later
    np.save(f"{a.out}/test_true.npy", T)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data/dummy.parquet", help='path to dummy parquet, or "real"')
    a.add_argument("--variant", default="snv", choices=["raw", "snv", "sg"], help="X file for --data real")
    a.add_argument("--factor", type=int, default=20, help="average groups of this many bands (20 -> 210 features)")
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
    a.add_argument("--blocks", type=int, default=3, help="CNN: number of conv blocks")
    a.add_argument("--width", type=int, default=32, help="CNN: channels of the first block (doubles per block)")
    a.add_argument("--hidden", type=int, default=48, help="LSTM: memory size per direction")
    a.add_argument("--chunk", type=int, default=1, help="LSTM: values per step (1 = one value per step)")
    a.add_argument("--frontend", default="none", choices=["none", "conv"], help="LSTM: conv front-end")
    a.add_argument("--augment", default="none", choices=["none", "basic"], help="spectral augmentation (training only)")
    a.add_argument("--aug-strength", type=float, default=1.0)
    a.add_argument("--wd", type=float, default=0.0, help="weight decay (uses AdamW when > 0)")
    run(a.parse_args())
