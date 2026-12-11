"""Лабораторная работа №12. Transfer Learning, PCA и SVD признаков.

Датасет: 5 классов CIFAR-10 (airplane, automobile, bird, cat, dog), по 1000 train и 300 val
на класс, изображения 32x32 масштабируются до 224x224 (вход ResNet18).
Модель: ResNet18, веса ImageNet (torchvision).
Режимы: (1) frozen backbone — обучается только head; (2) fine-tune layer4 + head с меньшим LR;
(3) для сравнения — fine-tune всей сети.

Запуск (из папки CV/CV_LAB):  ../.venv/Scripts/python Lab12_transfer_pca/lab12.py
"""
import copy
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, silhouette_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
DATA = ROOT.parent / 'data'
ALL = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'dog']
N_TRAIN, N_VAL, SEED, BATCH = 1000, 300, 0, 64
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
AMP = False   # fp16 на GTX 16xx даёт NaN в свёртках — считаем в fp32
torch.manual_seed(SEED); np.random.seed(SEED)

# =============================================================== математика
def cosine(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def pca_svd(X, k=2):
    """PCA через SVD центрированной матрицы: Xc = U S V^T, компоненты = строки V^T,
    дисперсии = S^2/N (собственные значения ковариации C = Xc^T Xc / N)."""
    mu = X.mean(0)
    Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    eig = S ** 2 / len(X)
    proj = Xc @ Vt[:k].T
    return proj, Vt[:k], eig, S


def cosine_stats(E, y):
    E = E.astype(np.float64)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    S = E @ E.T
    same = y[:, None] == y[None, :]
    off = ~np.eye(len(y), dtype=bool)
    return float(S[same & off].mean()), float(S[~same].mean())


def energy_k(S, frac):
    e = np.cumsum(S ** 2) / np.sum(S ** 2)
    return int(np.searchsorted(e, frac) + 1)


# =============================================================== данные
def make_loaders():
    norm = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    t_train = transforms.Compose([transforms.Resize(224), transforms.RandomHorizontalFlip(),
                                  transforms.ToTensor(), norm])
    t_eval = transforms.Compose([transforms.Resize(224), transforms.ToTensor(), norm])
    tr_full = datasets.CIFAR10(DATA, train=True, download=False, transform=t_train)
    ev_full = datasets.CIFAR10(DATA, train=True, download=False, transform=t_eval)
    targets = np.array(tr_full.targets)
    rng = np.random.default_rng(SEED)
    tr_idx, va_idx = [], []
    for c in CLASSES:
        idx = rng.permutation(np.nonzero(targets == ALL.index(c))[0])
        tr_idx += idx[:N_TRAIN].tolist(); va_idx += idx[N_TRAIN:N_TRAIN + N_VAL].tolist()
    remap = {ALL.index(c): i for i, c in enumerate(CLASSES)}
    tr_full.target_transform = ev_full.target_transform = lambda t: remap[t]
    kw = dict(batch_size=BATCH, num_workers=0, pin_memory=True)
    return (DataLoader(Subset(tr_full, tr_idx), shuffle=True, **kw),
            DataLoader(Subset(ev_full, va_idx), shuffle=False, **kw), va_idx)


# =============================================================== модель
def build(mode):
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(512, len(CLASSES))         # новый classifier
    for p in m.parameters():
        p.requires_grad = False
    train_modules = {'frozen': ['fc'], 'finetune_layer4': ['layer4', 'fc'], 'finetune_all': [None]}[mode]
    for name, p in m.named_parameters():
        if None in train_modules or name.split('.')[0] in train_modules:
            p.requires_grad = True
    return m.to(DEV)


def set_train_mode(m, mode):
    """Замороженные части держим в eval(): BatchNorm не обновляет running statistics."""
    m.train()
    if mode == 'frozen':
        for name, mod in m.named_children():
            if name != 'fc':
                mod.eval()
    elif mode == 'finetune_layer4':
        for name, mod in m.named_children():
            if name not in ('layer4', 'fc'):
                mod.eval()


@torch.no_grad()
def evaluate(m, loader):
    """Возвращает logits, labels и embeddings — выход avgpool (512-d) ДО classifier fc."""
    m.eval()
    feats = []
    hook = m.avgpool.register_forward_hook(lambda mod, i, o: feats.append(torch.flatten(o, 1).cpu()))
    logits, labels = [], []
    for x, y in loader:
        with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
            logits.append(m(x.to(DEV)).float().cpu())
        labels.append(y)
    hook.remove()
    return torch.cat(logits).numpy(), torch.cat(labels).numpy(), torch.cat(feats).float().numpy()


def train(mode, epochs, lr_head, lr_backbone, tr_dl, va_dl):
    m = build(mode)
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    head = [p for n, p in m.named_parameters() if p.requires_grad and n.startswith('fc')]
    body = [p for n, p in m.named_parameters() if p.requires_grad and not n.startswith('fc')]
    groups = [{'params': head, 'lr': lr_head}] + ([{'params': body, 'lr': lr_backbone}] if body else [])
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler(enabled=AMP)
    hist, best, best_state = [], -1, None
    for ep in range(1, epochs + 1):
        set_train_mode(m, mode)
        tot, n = 0.0, 0
        for x, y in tr_dl:
            x, y = x.to(DEV), y.to(DEV)
            with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
                loss = F.cross_entropy(m(x), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        logits, labels, _ = evaluate(m, va_dl)
        acc = float((logits.argmax(1) == labels).mean())
        hist.append({'epoch': ep, 'train_loss': tot / n, 'val_acc': acc})
        print(f'  [{mode}] epoch {ep}: train loss {tot / n:.4f}, val acc {acc:.4f}')
        if acc > best:
            best, best_state = acc, copy.deepcopy(m.state_dict())
    m.load_state_dict(best_state)
    return m, n_train, hist


def analyse(m, va_dl):
    logits, labels, E = evaluate(m, va_dl)
    pred = logits.argmax(1)
    same, diff = cosine_stats(E, labels)
    proj, comps, eig, S = pca_svd(E, 2)
    sk = PCA(n_components=10).fit(E)
    Ec = E - E.mean(0)
    return {
        'acc': float((pred == labels).mean()),
        'macro_f1': float(f1_score(labels, pred, average='macro')),
        'cos_same': same, 'cos_diff': diff, 'cos_gap': same - diff,
        'pca2_explained': (eig[:2] / eig.sum()).tolist(),
        'sklearn_pca2_explained': sk.explained_variance_ratio_[:2].tolist(),
        'k90_energy': energy_k(S, 0.90), 'k99_energy': energy_k(S, 0.99),
        'silhouette_512d_cos': float(silhouette_score(E, labels, metric='cosine')),
        'silhouette_pca2': float(silhouette_score(proj, labels)),
        'sv_top10': (S[:10] ** 2 / np.sum(S ** 2)).tolist(),
    }, proj, labels, S, pred, E


def main():
    res = {}
    # ---------- вопросы 1, 2
    res['q1_cos'] = cosine([1, 2, 2], [2, 1, 2])
    P = np.array([[1, 1], [2, 2], [3, 3]], float)
    Pc = P - P.mean(0)
    C = Pc.T @ Pc / len(P)
    w, V = np.linalg.eigh(C)
    s = np.array([10, 3, 1], float)
    res['q2'] = {'mean': P.mean(0).tolist(), 'cov': C.tolist(), 'eig': w[::-1].tolist(),
                 'pc1': V[:, -1].tolist(), 'rank1_energy': float(s[0] ** 2 / (s ** 2).sum()),
                 'rank2_energy': float((s[:2] ** 2).sum() / (s ** 2).sum())}
    print('Вопрос 1: cos =', round(res['q1_cos'], 4))
    print('Вопрос 2:', res['q2'])

    tr_dl, va_dl, va_idx = make_loaders()
    configs = [('frozen', 6, 1e-3, 0.0), ('finetune_layer4', 6, 1e-3, 1e-4), ('finetune_all', 6, 1e-3, 1e-4)]
    titles = {'frozen': 'Frozen backbone (только head)', 'finetune_layer4': 'Fine-tune layer4 + head',
              'finetune_all': 'Fine-tune всей сети'}
    projs, spectra = {}, {}
    res['modes'] = {}
    for mode, ep, lr_h, lr_b in configs:
        print(f'\n=== {titles[mode]}')
        m, n_train, hist = train(mode, ep, lr_h, lr_b, tr_dl, va_dl)
        an, proj, labels, S, pred, E = analyse(m, va_dl)
        an.update({'trainable_params': n_train, 'history': hist, 'epochs': ep, 'lr_head': lr_h, 'lr_backbone': lr_b})
        res['modes'][mode] = an
        projs[mode], spectra[mode] = (proj, labels), S
        np.save(OUT / f'embeddings_{mode}.npy', E.astype(np.float32))
        print(f"  trainable={n_train}, acc={an['acc']:.4f}, macroF1={an['macro_f1']:.4f}, "
              f"cos same/diff={an['cos_same']:.3f}/{an['cos_diff']:.3f}, k90={an['k90_energy']}, "
              f"silhouette(cos)={an['silhouette_512d_cos']:.3f}")
        del m; torch.cuda.empty_cache()
    np.save(OUT / 'val_labels.npy', labels)
    json.dump(res, open(OUT / 'results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    # ---------- рисунки
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.3))
    for ax, (mode, (proj, labels)) in zip(axs, projs.items()):
        for c, name in enumerate(CLASSES):
            mk = labels == c
            ax.scatter(proj[mk, 0], proj[mk, 1], s=6, alpha=.6, label=name)
        an = res['modes'][mode]
        ax.set_title(f"{titles[mode]}\nacc={an['acc']:.3f}, PC1+PC2={sum(an['pca2_explained']) * 100:.1f}% дисперсии",
                     fontsize=10)
        ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.grid(alpha=.3)
    axs[0].legend(markerscale=3, fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / 'pca2d.png', dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode, S in spectra.items():
        ax.plot(np.arange(1, 51), np.cumsum(S ** 2)[:50] / np.sum(S ** 2), label=titles[mode])
    ax.axhline(0.9, c='gray', ls='--', lw=1)
    ax.set_xlabel('k (число сингулярных компонент)'); ax.set_ylabel('explained energy_k')
    ax.set_title('Накопленная энергия SVD центрированных embeddings'); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / 'svd_energy.png', dpi=120); plt.close(fig)
    print('\nГотово:', OUT)


if __name__ == '__main__':
    main()
