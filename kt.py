"""Knowledge Tracing no ASSISTments 2009 (versao 'updated' do repositorio DKVMN).

Compara Deep Knowledge Tracing (LSTM, GRU, RNN) com tres baselines:
  - media movel de acerto por habilidade (ultimas 5 respostas do aluno)
  - regressao logistica estilo PFA (habilidade, acertos e erros anteriores)
  - BKT classico (4 parametros por habilidade, ajustados por busca em grade)

Roda em CPU. Uso: .venv/Scripts/python.exe kt.py
Saidas em results/: metrics.json, history.json, curvas.png, comparacao.png, aluno.png
"""
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from scipy import sparse

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

SEED = 42
SEEDS = [42, 7, 123]  # DKT treinado com 3 sementes; baselines sao deterministicos
N_SKILLS = 110
WINDOW = 100
EPOCHS = 25
PATIENCE = 4
BATCH = 64
LR = 1e-3
EMB = 64
HIDDEN = 128
DROPOUT = 0.2

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(max(1, torch.get_num_threads()))


# ---------------------------------------------------------------- dados
def load(name):
    lines = (DATA / name).read_text().strip().splitlines()
    seqs = []
    for i in range(0, len(lines), 3):
        q = [int(x) for x in lines[i + 1].strip().strip(",").split(",") if x]
        a = [int(x) for x in lines[i + 2].strip().strip(",").split(",") if x]
        assert len(q) == len(a)
        if len(q) >= 2:
            seqs.append((np.array(q) - 1, np.array(a)))  # habilidades 0..109
    return seqs


train = load("assist2009_train1.csv")
valid = load("assist2009_valid1.csv")
test = load("assist2009_test.csv")


def describe(seqs):
    n = sum(len(q) for q, _ in seqs)
    c = sum(a.sum() for _, a in seqs)
    return {"sequencias": len(seqs), "interacoes": int(n), "taxa_acerto": round(float(c / n), 4)}


stats = {"treino": describe(train), "validacao": describe(valid), "teste": describe(test)}
all_q = np.concatenate([q for q, _ in train + valid + test])
stats["habilidades_usadas"] = int(len(np.unique(all_q)))
print("dados:", stats)


def windows(seqs):
    """Corta cada sequencia em janelas de WINDOW passos (BPTT truncado)."""
    out = []
    for q, a in seqs:
        for s in range(0, len(q), WINDOW):
            qq, aa = q[s:s + WINDOW], a[s:s + WINDOW]
            if len(qq) >= 2:
                out.append((qq, aa))
    return out


def target_mask(seqs):
    """Alvo de avaliacao comum a todos os modelos: toda interacao menos a primeira de cada sequencia."""
    ys = np.concatenate([a[1:] for _, a in seqs])
    return ys


# ---------------------------------------------------------------- DKT
class DKT(nn.Module):
    def __init__(self, cell="lstm"):
        super().__init__()
        self.emb = nn.Embedding(2 * N_SKILLS + 1, EMB, padding_idx=2 * N_SKILLS)
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[cell]
        self.rnn = rnn(EMB, HIDDEN, batch_first=True)
        self.drop = nn.Dropout(DROPOUT)
        self.out = nn.Linear(HIDDEN, N_SKILLS)
        for n, p in self.rnn.named_parameters():
            if "weight_hh" in n:
                nn.init.orthogonal_(p)
            elif "weight_ih" in n:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)
                if cell == "lstm":  # vies do portao de esquecimento em 1
                    p.data[HIDDEN:2 * HIDDEN] = 1.0
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, tok):
        h, _ = self.rnn(self.emb(tok))
        return self.out(self.drop(h))  # logits (B, T, N_SKILLS)


def batchify(ws, shuffle):
    idx = list(range(len(ws)))
    if shuffle:
        random.shuffle(idx)
    for s in range(0, len(idx), BATCH):
        part = [ws[i] for i in idx[s:s + BATCH]]
        T = max(len(q) for q, _ in part) - 1
        tok = torch.full((len(part), T), 2 * N_SKILLS, dtype=torch.long)
        nq = torch.zeros((len(part), T), dtype=torch.long)
        y = torch.zeros((len(part), T))
        m = torch.zeros((len(part), T))
        for b, (q, a) in enumerate(part):
            L = len(q) - 1
            tok[b, :L] = torch.from_numpy(q[:-1] + N_SKILLS * a[:-1])  # token (habilidade, acerto)
            nq[b, :L] = torch.from_numpy(q[1:])
            y[b, :L] = torch.from_numpy(a[1:]).float()
            m[b, :L] = 1
        yield tok, nq, y, m


def run_dkt(model, ws, opt=None):
    train_mode = opt is not None
    model.train(train_mode)
    lossf = nn.BCEWithLogitsLoss(reduction="sum")
    tot, n, ps, ys = 0.0, 0, [], []
    with torch.set_grad_enabled(train_mode):
        for tok, nq, y, m in batchify(ws, shuffle=train_mode):
            logit = model(tok).gather(2, nq.unsqueeze(-1)).squeeze(-1)
            sel = m.bool()
            loss = lossf(logit[sel], y[sel])
            if train_mode:
                opt.zero_grad()
                (loss / sel.sum()).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            tot += loss.item()
            n += int(sel.sum())
            ps.append(torch.sigmoid(logit[sel]).detach().numpy())
            ys.append(y[sel].numpy())
    p, yy = np.concatenate(ps), np.concatenate(ys)
    return tot / n, roc_auc_score(yy, p), p, yy


def predict_full(model, seqs):
    """Predicao sobre a sequencia inteira (sem cortar) para o teste: contexto completo, alvo = a[1:]."""
    model.eval()
    ps = []
    with torch.no_grad():
        for q, a in seqs:
            tok = torch.from_numpy(q[:-1] + N_SKILLS * a[:-1]).unsqueeze(0)
            logit = model(tok)[0].gather(1, torch.from_numpy(q[1:]).unsqueeze(-1)).squeeze(-1)
            ps.append(torch.sigmoid(logit).numpy())
    return np.concatenate(ps)


def train_dkt(cell, seed=SEED):
    torch.manual_seed(seed)
    random.seed(seed)
    model = DKT(cell)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    tw, vw = windows(train), windows(valid)
    hist, best, best_state, wait = [], -1, None, 0
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        tl, tauc, _, _ = run_dkt(model, tw, opt)
        vl, vauc, _, _ = run_dkt(model, vw)
        hist.append({"epoca": ep, "loss_treino": tl, "auc_treino": tauc, "loss_val": vl, "auc_val": vauc})
        print(f"  {cell} ep{ep:02d} loss {tl:.4f}/{vl:.4f} auc {tauc:.4f}/{vauc:.4f}")
        if vauc > best:
            best, wait = vauc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    secs = time.time() - t0
    torch.save(best_state, OUT / f"dkt_{cell}_s{seed}.pt")
    return model, hist, n_params, secs


# ---------------------------------------------------------------- baselines
def moving_avg(seqs, k=5, prior=None):
    ps = []
    for q, a in seqs:
        hist = {}
        out = []
        for t in range(len(q)):
            h = hist.get(q[t], [])
            if t > 0:
                out.append(np.mean(h[-k:]) if h else prior[q[t]])
            hist.setdefault(q[t], []).append(a[t])
        ps.extend(out)
    return np.array(ps)


def pfa_features(seqs):
    rows, cols, vals, ys = [], [], [], []
    r = 0
    for q, a in seqs:
        succ = np.zeros(N_SKILLS)
        fail = np.zeros(N_SKILLS)
        for t in range(len(q)):
            s = q[t]
            if t > 0:
                rows += [r, r, r]
                cols += [s, N_SKILLS + s, 2 * N_SKILLS + s]
                vals += [1.0, math.log1p(succ[s]), math.log1p(fail[s])]
                ys.append(a[t])
                r += 1
            if a[t]:
                succ[s] += 1
            else:
                fail[s] += 1
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(r, 3 * N_SKILLS))
    return X, np.array(ys)


def bkt_fit(seqs):
    """Busca em grade dos 4 parametros por habilidade, maximizando a verossimilhanca no treino."""
    grid = np.array([(l0, tr, g, s)
                     for l0 in np.linspace(0.05, 0.95, 10)
                     for tr in [0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.45]
                     for g in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
                     for s in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]])
    by_skill = {}
    for q, a in seqs:
        for s in np.unique(q):
            by_skill.setdefault(s, []).append(a[q == s])
    params = {}
    for s, lst in by_skill.items():
        T = max(len(x) for x in lst)
        A = np.full((len(lst), T), -1)
        for i, x in enumerate(lst):
            A[i, :len(x)] = x
        L = np.repeat(grid[:, 0:1], len(lst), axis=1)  # (G, N)
        tr, g, sl = grid[:, 1:2], grid[:, 2:3], grid[:, 3:4]
        ll = np.zeros(len(grid))
        for t in range(T):
            obs = A[:, t]
            valid_ = obs >= 0
            if not valid_.any():
                break
            p = L * (1 - sl) + (1 - L) * g
            p = np.clip(p, 1e-6, 1 - 1e-6)
            o = obs[None, :]
            ll += np.where(valid_[None, :], np.where(o == 1, np.log(p), np.log(1 - p)), 0).sum(1)
            post = np.where(o == 1, L * (1 - sl) / p, L * sl / (1 - p))
            post = np.where(valid_[None, :], post, L)
            L = post + (1 - post) * tr
        params[s] = grid[np.argmax(ll)]
    return params


def bkt_predict(seqs, params, default):
    ps = []
    for q, a in seqs:
        L = {}
        for t in range(len(q)):
            s = q[t]
            l0, tr, g, sl = params.get(s, default)
            cur = L.get(s, l0)
            p = cur * (1 - sl) + (1 - cur) * g
            if t > 0:
                ps.append(p)
            post = cur * (1 - sl) / p if a[t] else cur * sl / (1 - p)
            L[s] = post + (1 - post) * tr
    return np.array(ps)


def scores(y, p):
    return {"auc": round(float(roc_auc_score(y, p)), 4), "acuracia": round(float(accuracy_score(y, p >= 0.5)), 4),
            "brier": round(float(np.mean((p - y) ** 2)), 4)}


# ---------------------------------------------------------------- execucao
y_test = target_mask(test)
results, timings = {}, {}

t0 = time.time()
skill_rate = np.full(N_SKILLS, np.mean(np.concatenate([a for _, a in train])))
for s in range(N_SKILLS):
    v = np.concatenate([a[q == s] for q, a in train])
    if len(v):
        skill_rate[s] = v.mean()
results["Media movel (ultimas 5)"] = scores(y_test, moving_avg(test, 5, skill_rate))
timings["Media movel (ultimas 5)"] = time.time() - t0
print("media movel", results["Media movel (ultimas 5)"])

t0 = time.time()
Xtr, ytr = pfa_features(train + valid)
Xte, yte = pfa_features(test)
assert np.array_equal(yte, y_test)
lr = LogisticRegression(max_iter=2000, C=1.0)
lr.fit(Xtr, ytr)
results["Regressao logistica (PFA)"] = scores(y_test, lr.predict_proba(Xte)[:, 1])
timings["Regressao logistica (PFA)"] = time.time() - t0
print("pfa", results["Regressao logistica (PFA)"])

t0 = time.time()
bkt_params = bkt_fit(train + valid)
default = np.median(np.array(list(bkt_params.values())), axis=0)
results["BKT"] = scores(y_test, bkt_predict(test, bkt_params, default))
timings["BKT"] = time.time() - t0
print("bkt", results["BKT"])

histories, params_count, models, per_seed, desvio = {}, {}, {}, {}, {}
for cell in ["lstm", "gru", "rnn"]:
    name = f"DKT {cell.upper()}"
    runs, secs_all = [], []
    for seed in SEEDS:
        model, hist, npar, secs = train_dkt(cell, seed)
        sc = scores(y_test, predict_full(model, test))
        sc["epocas"] = len(hist)
        runs.append(sc)
        secs_all.append(secs)
        print(name, "semente", seed, sc, f"{secs:.0f}s")
        if seed == SEED:
            histories[name] = hist
            models[cell] = model
    per_seed[name] = {str(sd): r for sd, r in zip(SEEDS, runs)}
    results[name] = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in ["auc", "acuracia", "brier"]}
    desvio[name] = {k: round(float(np.std([r[k] for r in runs], ddof=1)), 4) for k in ["auc", "acuracia", "brier"]}
    params_count[name] = npar
    timings[name] = float(np.mean(secs_all))
    print(name, "media", results[name], "desvio", desvio[name], npar)

(OUT / "metrics.json").write_text(json.dumps({
    "dados": stats, "resultados_teste": results, "parametros": params_count,
    "segundos": {k: round(v, 1) for k, v in timings.items()},
    "config": {"janela": WINDOW, "epocas_max": EPOCHS, "paciencia": PATIENCE, "batch": BATCH, "lr": LR,
               "embedding": EMB, "oculto": HIDDEN, "dropout": DROPOUT, "semente": SEED,
               "torch": torch.__version__},
    "n_alvos_teste": int(len(y_test)),
    "sementes": SEEDS, "dkt_por_semente": per_seed, "dkt_desvio": desvio,
}, indent=2, ensure_ascii=False), encoding="utf-8")
(OUT / "history.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")

# ---------------------------------------------------------------- graficos
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#1d2733", "#6b7480", "#e3e6ea"
COLORS = {"DKT LSTM": "#c2410c", "DKT GRU": "#2f6f8f", "DKT RNN": "#8a8f98"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def virgula(ax, eixos="xy"):
    """Eixos com virgula decimal (apresentacao em portugues)."""
    from matplotlib.ticker import FuncFormatter
    for axis in [getattr(ax, e + "axis") for e in eixos]:
        def fmt(x, _, axis=axis):  # casas decimais conforme os ticks na hora de desenhar
            nd = max((len(f"{t:.6f}".rstrip("0").split(".")[1]) for t in axis.get_majorticklocs()), default=0)
            return f"{x:.{nd}f}".replace(".", ",")
        axis.set_major_formatter(FuncFormatter(fmt))

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for name, h in histories.items():
    e = [r["epoca"] for r in h]
    axs[0].plot(e, [r["loss_treino"] for r in h], color=COLORS[name], lw=2, label=f"{name} treino")
    axs[0].plot(e, [r["loss_val"] for r in h], color=COLORS[name], lw=2, ls="--", label=f"{name} validação")
    axs[1].plot(e, [r["auc_val"] for r in h], color=COLORS[name], lw=2, label=name)
axs[0].set_title("Loss (BCE) por época", color=INK, loc="left")
axs[1].set_title("AUC de validação por época", color=INK, loc="left")
axs[1].axhline(results["BKT"]["auc"], color=MUTED, ls=":", lw=1.5)
axs[1].text(1, results["BKT"]["auc"] + 0.002, "BKT (teste)", color=MUTED, fontsize=9)
for ax in axs:
    ax.set_xlabel("época")
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(color=GRID, lw=0.8)
axs[0].legend(fontsize=8, frameon=False)
axs[1].legend(fontsize=9, frameon=False)
for ax in axs:
    virgula(ax)
fig.tight_layout()
fig.savefig(OUT / "curvas.png", dpi=180)

order = sorted(results, key=lambda k: results[k]["auc"])
fig, ax = plt.subplots(figsize=(8, 4))
vals = [results[k]["auc"] for k in order]
cols = [COLORS.get(k, "#b8bdc4") for k in order]
ROTULO = {"Media movel (ultimas 5)": "Média móvel (últimas 5)", "Regressao logistica (PFA)": "Regressão logística (PFA)"}
ax.barh([ROTULO.get(k, k) for k in order], vals, color=cols)
for i, v in enumerate(vals):
    ax.text(v + 0.003, i, f"{v:.3f}".replace(".", ","), va="center", color=INK, fontsize=10)
ax.set_xlim(0.6, max(vals) + 0.04)
ax.set_xlabel("AUC no teste")
ax.grid(axis="x", color=GRID, lw=0.8)
virgula(ax, "x")
fig.tight_layout()
fig.savefig(OUT / "comparacao.png", dpi=180)

# trajetoria de dominio de um aluno do teste (exemplo do produto)
lstm = models["lstm"]
lstm.eval()
cand = sorted([s for s in test if 40 <= len(s[0]) <= 80 and len(np.unique(s[0])) >= 3],
              key=lambda s: -len(np.unique(s[0])))
q, a = cand[0]
with torch.no_grad():
    tok = torch.from_numpy(q + N_SKILLS * a).unsqueeze(0)
    prob = torch.sigmoid(lstm(tok))[0].numpy()  # (T, N_SKILLS): dominio previsto apos cada resposta
top = [s for s, _ in sorted(((s, (q == s).sum()) for s in np.unique(q)), key=lambda x: -x[1])[:3]]
fig, ax = plt.subplots(figsize=(10, 3.6))
pal = ["#c2410c", "#2f6f8f", "#5b7f3a"]
for c, s in zip(pal, top):
    ax.plot(range(1, len(q) + 1), prob[:, s], color=c, lw=2, label=f"habilidade {s + 1}")
    idx = np.where(q == s)[0]
    ax.scatter(idx + 1, np.where(a[idx] == 1, 1.04, -0.04), color=c, marker="|", s=80)
ax.set_ylim(-0.08, 1.08)
ax.set_xlabel("resposta do aluno (traço em cima = acerto, embaixo = erro)")
ax.set_ylabel("P(acertar a próxima)")
ax.grid(color=GRID, lw=0.8)
ax.legend(frameon=False, fontsize=9, loc="lower right")
virgula(ax)
fig.tight_layout()
fig.savefig(OUT / "aluno.png", dpi=180)
json.dump({"habilidades": [int(s + 1) for s in top], "tamanho": int(len(q))},
          open(OUT / "aluno.json", "w"))
print("ok")
