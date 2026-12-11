"""Analise sem retreino: quanto do ganho do DKT vem da repeticao de questoes com mais de uma habilidade.

No ASSISTments 2009 (versao DKVMN) uma questao com k habilidades aparece k vezes em passos seguidos,
com a mesma resposta. O DKT recebe a resposta do passo anterior de qualquer habilidade; os baselines
do kt.py so olham a mesma habilidade. Este script:
  - reproduz os alvos de teste e as AUC dos 9 DKT salvos em results/ (so inferencia, CPU);
  - separa os alvos em "mesma habilidade do passo anterior" e "habilidade diferente";
  - mede o baseline "repete a resposta anterior" e um PFA reforçado (resposta anterior + contagens globais);
  - grava results/analise-multiskill/resultado.json.

Nao importa o kt.py (ele treina ao ser importado): as funcoes necessarias foram copiadas sem mudanca.
Uso: .venv/Scripts/python.exe analise_multiskill.py
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).parent
DATA = ROOT / "data"
RES = ROOT / "results"
OUT = RES / "analise-multiskill"
OUT.mkdir(exist_ok=True)

N_SKILLS = 110
EMB = 64
HIDDEN = 128
DROPOUT = 0.2
SEEDS = [42, 7, 123]
CELLS = ["lstm", "gru", "rnn"]


# ------------------------------------------------ copiado do kt.py (sem alteracao de logica)
def load(name):
    lines = (DATA / name).read_text().strip().splitlines()
    seqs = []
    for i in range(0, len(lines), 3):
        q = [int(x) for x in lines[i + 1].strip().strip(",").split(",") if x]
        a = [int(x) for x in lines[i + 2].strip().strip(",").split(",") if x]
        assert len(q) == len(a)
        if len(q) >= 2:
            seqs.append((np.array(q) - 1, np.array(a)))
    return seqs


class DKT(nn.Module):
    def __init__(self, cell="lstm"):
        super().__init__()
        self.emb = nn.Embedding(2 * N_SKILLS + 1, EMB, padding_idx=2 * N_SKILLS)
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[cell]
        self.rnn = rnn(EMB, HIDDEN, batch_first=True)
        self.drop = nn.Dropout(DROPOUT)
        self.out = nn.Linear(HIDDEN, N_SKILLS)

    def forward(self, tok):
        h, _ = self.rnn(self.emb(tok))
        return self.out(self.drop(h))


def predict_full(model, seqs):
    model.eval()
    ps = []
    with torch.no_grad():
        for q, a in seqs:
            tok = torch.from_numpy(q[:-1] + N_SKILLS * a[:-1]).unsqueeze(0)
            logit = model(tok)[0].gather(1, torch.from_numpy(q[1:]).unsqueeze(-1)).squeeze(-1)
            ps.append(torch.sigmoid(logit).numpy())
    return np.concatenate(ps)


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


def bkt_fit(seqs):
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
        L = np.repeat(grid[:, 0:1], len(lst), axis=1)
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


# ------------------------------------------------ PFA original e reforcado
def pfa_features(seqs, reforcado=False):
    """Mesmas colunas do PFA do kt.py; com reforcado=True acrescenta 3 colunas:
    resposta do passo anterior (qualquer habilidade), log1p(acertos totais), log1p(erros totais)."""
    rows, cols, vals, ys = [], [], [], []
    ncol = 3 * N_SKILLS + (3 if reforcado else 0)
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
                if reforcado:
                    rows += [r, r, r]
                    cols += [3 * N_SKILLS, 3 * N_SKILLS + 1, 3 * N_SKILLS + 2]
                    vals += [float(a[t - 1]), math.log1p(succ.sum()), math.log1p(fail.sum())]
                ys.append(a[t])
                r += 1
            if a[t]:
                succ[s] += 1
            else:
                fail[s] += 1
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(r, ncol))
    return X, np.array(ys)


# ------------------------------------------------ metricas
def scores(y, p):
    return {"auc": float(roc_auc_score(y, p)), "acuracia": float(accuracy_score(y, p >= 0.5)),
            "brier": float(np.mean((p - y) ** 2))}


def by_subset(y, p, masks):
    return {nome: scores(y[m], p[m]) for nome, m in masks.items()}


def r4(x):
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, float):
        return round(x, 4)
    return x


def main():
    train = load("assist2009_train1.csv")
    valid = load("assist2009_valid1.csv")
    test = load("assist2009_test.csv")
    metrics = json.loads((RES / "metrics.json").read_text(encoding="utf-8"))

    # alvos: toda interacao menos a primeira de cada sequencia (igual ao kt.py)
    y = np.concatenate([a[1:] for _, a in test])
    same = np.concatenate([q[1:] == q[:-1] for q, _ in test])
    prev_a = np.concatenate([a[:-1] for _, a in test]).astype(float)
    n = int(len(y))
    assert n == metrics["n_alvos_teste"] == 100189, n
    masks = {"total": np.ones(n, bool), "mesma_habilidade": same, "habilidade_diferente": ~same}

    sub = {}
    for nome, m in masks.items():
        sub[nome] = {"n": int(m.sum()), "pct_dos_alvos": float(m.mean()),
                     "pct_mesma_resposta_do_anterior": float((y[m] == prev_a[m]).mean()),
                     "taxa_acerto": float(y[m].mean())}
    print("subconjuntos", r4(sub))

    out = {"n_alvos_teste": n, "subconjuntos": sub, "modelos": {}}

    # baseline: repete a resposta anterior
    out["modelos"]["Repete a resposta anterior"] = by_subset(y, prev_a, masks)

    # baselines originais
    skill_rate = np.full(N_SKILLS, np.mean(np.concatenate([a for _, a in train])))
    for s in range(N_SKILLS):
        v = np.concatenate([a[q == s] for q, a in train])
        if len(v):
            skill_rate[s] = v.mean()
    p_mm = moving_avg(test, 5, skill_rate)
    out["modelos"]["Media movel (ultimas 5)"] = by_subset(y, p_mm, masks)

    Xtr, ytr = pfa_features(train + valid)
    Xte, yte = pfa_features(test)
    assert np.array_equal(yte, y)
    lr = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, ytr)
    p_pfa = lr.predict_proba(Xte)[:, 1]
    out["modelos"]["Regressao logistica (PFA)"] = by_subset(y, p_pfa, masks)

    Xtr2, ytr2 = pfa_features(train + valid, reforcado=True)
    Xte2, yte2 = pfa_features(test, reforcado=True)
    assert np.array_equal(yte2, y)
    lr2 = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr2, ytr2)
    p_pfa2 = lr2.predict_proba(Xte2)[:, 1]
    out["modelos"]["PFA reforcado"] = by_subset(y, p_pfa2, masks)
    out["pfa_reforcado_coef_extras"] = {
        "resposta_anterior": float(lr2.coef_[0, -3]), "log1p_acertos_totais": float(lr2.coef_[0, -2]),
        "log1p_erros_totais": float(lr2.coef_[0, -1])}
    print("pfa reforcado", r4(out["modelos"]["PFA reforcado"]))

    print("ajustando BKT (alguns minutos)...")
    bkt_params = bkt_fit(train + valid)
    default = np.median(np.array(list(bkt_params.values())), axis=0)
    p_bkt = bkt_predict(test, bkt_params, default)
    out["modelos"]["BKT"] = by_subset(y, p_bkt, masks)

    # conferencia dos baselines originais contra o metrics.json
    confer = {}
    for k in ["Media movel (ultimas 5)", "Regressao logistica (PFA)", "BKT"]:
        got, exp = out["modelos"][k]["total"]["auc"], metrics["resultados_teste"][k]["auc"]
        confer[k] = {"auc_reproduzida": got, "auc_metrics_json": exp, "dif": abs(got - exp)}
    # DKT: 9 modelos salvos, so inferencia
    dkt_seed = {}
    for cell in CELLS:
        name = f"DKT {cell.upper()}"
        runs = {}
        for seed in SEEDS:
            model = DKT(cell)
            model.load_state_dict(torch.load(RES / f"dkt_{cell}_s{seed}.pt", map_location="cpu"))
            p = predict_full(model, test)
            assert len(p) == n
            runs[str(seed)] = by_subset(y, p, masks)
            got, exp = runs[str(seed)]["total"]["auc"], metrics["dkt_por_semente"][name][str(seed)]["auc"]
            confer[f"{name} s{seed}"] = {"auc_reproduzida": got, "auc_metrics_json": exp, "dif": abs(got - exp)}
            print(name, seed, r4(runs[str(seed)]))
        dkt_seed[name] = runs
        agg = {}
        for sname in masks:
            for met in ["auc", "acuracia", "brier"]:
                v = [runs[s][sname][met] for s in runs]
                agg.setdefault(sname, {})[met] = float(np.mean(v))
                agg[sname][met + "_desvio"] = float(np.std(v, ddof=1))
        out["modelos"][name] = agg
    out["dkt_por_semente"] = dkt_seed
    out["conferencia_metrics_json"] = confer
    ok = all(c["dif"] < 0.001 for c in confer.values())
    out["conferencia_ok"] = ok
    if not ok:
        (OUT / "resultado.json").write_text(json.dumps(r4(out), indent=2, ensure_ascii=False), encoding="utf-8")
        raise SystemExit(f"AUC nao reproduz o metrics.json: {confer}")

    # margens em pontos de AUC (x100), por subconjunto
    dkts = [f"DKT {c.upper()}" for c in CELLS]
    orig = ["Media movel (ultimas 5)", "Regressao logistica (PFA)", "BKT"]
    best_dkt = max(dkts, key=lambda k: out["modelos"][k]["total"]["auc"])
    best_base = max(orig, key=lambda k: out["modelos"][k]["total"]["auc"])
    marg = {"melhor_dkt": best_dkt, "melhor_baseline_original": best_base}
    for sname in masks:
        d = out["modelos"][best_dkt][sname]["auc"]
        marg[sname] = {
            "auc_melhor_dkt": d,
            "auc_melhor_baseline_original": out["modelos"][best_base][sname]["auc"],
            "auc_pfa_reforcado": out["modelos"]["PFA reforcado"][sname]["auc"],
            "margem_atual_pts": 100 * (d - out["modelos"][best_base][sname]["auc"]),
            "margem_justa_pts": 100 * (d - out["modelos"]["PFA reforcado"][sname]["auc"]),
        }
    out["margens"] = marg
    print("margens", r4(marg))

    (OUT / "resultado.json").write_text(json.dumps(r4(out), indent=2, ensure_ascii=False), encoding="utf-8")
    print("gravado", OUT / "resultado.json")


if __name__ == "__main__":
    main()
