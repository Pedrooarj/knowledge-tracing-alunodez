"""Extrai a curva de dominio do aluno de exemplo (mesmo aluno do aluno.png) a partir do
modelo ja treinado dkt_lstm_s42.pt, sem treinar de novo. Grava results/aluno_curva.json
para os slides desenharem um grafico simples. Uso: .venv/Scripts/python.exe extrair_aluno.py
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).parent
DATA, OUT = ROOT / "data", ROOT / "results"
N_SKILLS, EMB, HIDDEN = 110, 64, 128


class DKT(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(2 * N_SKILLS + 1, EMB, padding_idx=2 * N_SKILLS)
        self.rnn = nn.LSTM(EMB, HIDDEN, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(HIDDEN, N_SKILLS)

    def forward(self, tok):
        h, _ = self.rnn(self.emb(tok))
        return self.out(self.drop(h))


def load(name):
    lines = (DATA / name).read_text().strip().splitlines()
    seqs = []
    for i in range(0, len(lines), 3):
        q = [int(x) for x in lines[i + 1].strip().strip(",").split(",") if x]
        a = [int(x) for x in lines[i + 2].strip().strip(",").split(",") if x]
        if len(q) >= 2:
            seqs.append((np.array(q) - 1, np.array(a)))
    return seqs


test = load("assist2009_test.csv")
m = DKT()
m.load_state_dict(torch.load(OUT / "dkt_lstm_s42.pt", map_location="cpu"))
m.eval()
cand = sorted([s for s in test if 40 <= len(s[0]) <= 80 and len(np.unique(s[0])) >= 3],
              key=lambda s: -len(np.unique(s[0])))
q, a = cand[0]
with torch.no_grad():
    prob = torch.sigmoid(m(torch.from_numpy(q + N_SKILLS * a).unsqueeze(0)))[0].numpy()
top = [s for s, _ in sorted(((s, (q == s).sum()) for s in np.unique(q)), key=lambda x: -x[1])[:3]]
res = {"tamanho": int(len(q)), "habilidades": {}}
for s in top:
    res["habilidades"][str(int(s + 1))] = {
        "prob": [round(float(x), 3) for x in prob[:, s]],
        "respostas": [{"passo": int(i + 1), "acerto": int(a[i])} for i in np.where(q == s)[0]],
    }
(OUT / "aluno_curva.json").write_text(json.dumps(res), encoding="utf-8")
print("habilidades", list(res["habilidades"]), "tamanho", res["tamanho"])
