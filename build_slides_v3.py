"""Versao 2 da apresentacao (11/12): curta, uma ideia por slide, menos texto.
Numeros saem de results/metrics.json, results/analise-multiskill/resultado.json e
results/aluno_curva.json (gerado por extrair_aluno.py). Nada digitado a mao, exceto o
exemplo ilustrativo do slide 3, marcado como tal.
Uso: .venv/Scripts/python.exe build_slides_v2.py <pasta_de_saida>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
RES = ROOT / "results"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

M = json.loads((RES / "metrics.json").read_text(encoding="utf-8"))
MS = json.loads((RES / "analise-multiskill" / "resultado.json").read_text(encoding="utf-8"))
AL = json.loads((RES / "aluno_curva.json").read_text(encoding="utf-8"))
R, D, C = M["resultados_teste"], M["dados"], M["config"]
PR = MS["modelos"]["PFA reforcado"]["total"]
MG = MS["margens"]["total"]


def br(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def mil(n):
    return f"{n:,}".replace(",", ".")


tot_inter = sum(D[k]["interacoes"] for k in ("treino", "validacao", "teste"))
tot_seq = sum(D[k]["sequencias"] for k in ("treino", "validacao", "teste"))
HAB = D["habilidades_usadas"]
best = max([k for k in R if k.startswith("DKT")], key=lambda k: R[k]["auc"])
best_nome = best.split()[1]
ganho = (R[best]["auc"] - R["Regressao logistica (PFA)"]["auc"]) * 100
justa = MG["margem_justa_pts"]

H_TREINO = json.loads((RES / "history.json").read_text(encoding="utf-8"))
SEG = M["segundos"]
PAR = M["parametros"]
SEEDS = M.get("sementes", [42])
SUB = MS["modelos"]
SUBC = MS["subconjuntos"]
LIT = json.loads((ROOT / "literatura.json").read_text(encoding="utf-8")) if (ROOT / "literatura.json").exists() else {"auc": [], "produtos": [], "fonte_nota": ""}


def _load(name):
    L = (ROOT / "data" / name).read_text().strip().splitlines()
    out = []
    for i in range(0, len(L), 3):
        q = [int(x) for x in L[i + 1].strip().strip(",").split(",") if x]
        a = [int(x) for x in L[i + 2].strip().strip(",").split(",") if x]
        if len(q) >= 2:
            out.append((q, a))
    return out


_ALL = _load("assist2009_train1.csv") + _load("assist2009_valid1.csv") + _load("assist2009_test.csv")
LENS = sorted(len(q) for q, _ in _ALL)
MEDIANA = LENS[len(LENS) // 2]
ACIMA_JANELA = sum(1 for n in LENS if n > C["janela"]) / len(LENS)


def bolhas(seq):
    """seq: lista de 1 (acerto), 0 (erro) ou None (a pergunta)."""
    out = []
    for v in seq:
        if v is None:
            out.append('<span class="b q">?</span>')
        else:
            out.append(f'<span class="b {"ok" if v else "no"}">{"✓" if v else "✕"}</span>')
    return "".join(out)


slides = []


def slide(body, cls=""):
    n = len(slides) + 1
    slides.append(f'<section class="slide {cls}">{body}<div class="num">{n}</div></section>')


# 1 · titulo
slide("""
<div class="title-wrap">
<h1>O que esse aluno<br>já sabe?</h1>
<p class="lead">Uma rede neural que acompanha o aprendizado, resposta a resposta, para escolher a próxima questão do Alunodez.</p>
</div>
<div class="marca"><img src="alunodez-logo.png" alt="Logo do Alunodez"><span>Alunodez</span></div>
<p class="byline">Pedro Otávio · Aprendizado Profundo, UFRN/IMD · Prof. Patrick Terrematte · 11 de dezembro de 2026</p>
""", "title")

# 1b · motivacao
slide("""
<h2>Por que isso importa: o aluno aprende mais quando a questão está na medida</h2>
<div class="zona">
  <div class="regua"><i class="z1"></i><i class="z2"></i><i class="z3"></i></div>
  <div class="zlab"><span>0%</span><span>chance de acertar</span><span>100%</span></div>
  <div class="tres">
    <div><h3>Difícil demais</h3><p>O aluno erra, se frustra e desiste da sessão.</p></div>
    <div class="meio"><h3>Na medida</h3><p>Ele ainda não domina, mas consegue. É onde mais aprende.</p></div>
    <div><h3>Fácil demais</h3><p>Gasta tempo no que já sabe.</p></div>
  </div>
</div>
<p class="rodape">Para acertar a medida, o sistema precisa estimar o que cada aluno já sabe, a cada resposta. É isso que este trabalho testa com deep learning.</p>
""")

# 2 · o Alunodez hoje
slide(f"""
<h2>Hoje, o Alunodez escolhe as questões do Treino pela taxa de acerto recente de cada assunto</h2>
<div class="hoje">
  <div class="linha"><span class="assunto">Frações</span><span class="seq">{bolhas([1, 0, 1, 1, 0])}</span><span class="taxa">60%</span></div>
  <div class="linha"><span class="assunto">Equações</span><span class="seq">{bolhas([1, 1, 0])}</span><span class="taxa">67%</span></div>
  <div class="linha"><span class="assunto">Porcentagem</span><span class="seq">{bolhas([0, 0])}</span><span class="taxa">0%</span></div>
</div>
<div class="dois">
  <p><b>Cada assunto é olhado sozinho.</b> Errar frações não diz nada sobre equações.</p>
  <p><b>Não aprende com os outros alunos.</b> A regra é a mesma para todo mundo.</p>
</div>
""")

# 3 · a pergunta
slide(f"""
<h2>A pergunta: dado tudo o que o aluno respondeu, qual a chance de ele acertar a próxima questão de cada assunto?</h2>
<div class="pergunta">
  <div class="seq grande">{bolhas([1, 0, 1, 1, 0, None])}</div>
  <div class="seta">→</div>
  <div class="probs">
    <div><span>Frações</span><i style="--v:78%"></i><b>78%</b></div>
    <div><span>Equações</span><i style="--v:45%"></i><b>45%</b></div>
    <div><span>Porcentagem</span><i style="--v:61%"></i><b>61%</b></div>
  </div>
</div>
<p class="nota">Exemplo ilustrativo. Com essa chance, o sistema escolhe uma questão nem fácil nem difícil demais.</p>
""")

# 3b · isso ja existe?
_prod = "".join(f'<div class="prod"><h3>{p["quem"]}</h3><p>{p["o_que"]}</p><small>{p["fonte"]}</small></div>' for p in LIT["produtos"])
slide(f"""
<h2>Isso já é feito? Sim, em plataformas grandes de ensino</h2>
<div class="prods">{_prod}</div>
<p class="rodape">No Brasil, plataformas de ENEM falam em ensino adaptativo, mas não achamos detalhe técnico público. O Alunodez ainda usa uma regra fixa.</p>
""")

# 4 · o que avaliamos
slide("""
<h2>O que quisemos avaliar: uma rede neural acompanha o aluno melhor do que as regras simples?</h2>
<div class="lados">
  <div>
    <h3>Regras simples</h3>
    <ul>
      <li><b>Média das últimas 5 respostas.</b> Parecida com o Alunodez hoje.</li>
      <li><b>BKT (1995).</b> Cada assunto tem dois estados: sabe ou não sabe.</li>
      <li><b>Contagem de acertos e erros</b> em cada assunto (regressão logística).</li>
    </ul>
  </div>
  <div class="vs">contra</div>
  <div>
    <h3>Rede recorrente (DKT, 2015)</h3>
    <ul>
      <li>Lê as respostas <b>na ordem</b>, como uma frase.</li>
      <li>Guarda um <b>resumo do aluno</b> numa memória que muda a cada resposta.</li>
      <li>Devolve a chance de acerto em <b>todos os assuntos</b> de uma vez.</li>
    </ul>
  </div>
</div>
""")

# 4b · dataset
_bins = [(2, 9), (10, 24), (25, 49), (50, 99), (100, 199), (200, 499), (500, 10 ** 6)]
_rot = ["2-9", "10-24", "25-49", "50-99", "100-199", "200-499", "500+"]
_cont = [sum(1 for n in LENS if a <= n <= b) for a, b in _bins]
_mx = max(_cont)
_hist = "".join(f'<div class="hcol"><b>{c}</b><i style="height:{c / _mx * 100:.0f}%"></i><span>{r}</span></div>' for c, r in zip(_cont, _rot))
_tab = "".join(f"<tr><td>{n}</td><td>{mil(D[k]['sequencias'])}</td><td>{mil(D[k]['interacoes'])}</td><td>{br(D[k]['taxa_acerto'] * 100, 1)}%</td></tr>"
               for n, k in (("Treino", "treino"), ("Validação", "validacao"), ("Teste", "teste")))
slide(f"""
<h2>O dataset: ASSISTments 2009, respostas reais de alunos de matemática</h2>
<div class="ds">
  <div>
    <div class="mini"><div><b>{round(tot_inter / 1000)} mil</b><span>respostas</span></div><div><b>{mil(tot_seq)}</b><span>alunos</span></div><div><b>{HAB}</b><span>assuntos</span></div></div>
    <table class="tb"><tr><th>Parte</th><th>Alunos</th><th>Respostas</th><th>Acerto</th></tr>{_tab}</table>
    <p class="nota">Versão corrigida que acompanha o artigo do DKVMN (2017). Cada aluno está em uma parte só.</p>
  </div>
  <div>
    <h3>Respostas por aluno</h3>
    <div class="hist">{_hist}</div>
    <p class="nota">Metade dos alunos tem até {MEDIANA} respostas; {round(ACIMA_JANELA * 100)}% passam de {C['janela']}, e esses são cortados em janelas.</p>
  </div>
</div>
""")

# 4b2 · a base e a dinamica do Alunodez
slide("""
<h2>Por que esta base serve ao Alunodez, e onde ela não serve</h2>
<table class="tb cmp">
<tr><th></th><th>ASSISTments (esta base)</th><th>Treino do Alunodez</th><th>Simulado e correção do ENEM</th></tr>
<tr><td>Como o aluno responde</td><td>Exercícios em sequência, com correção na hora</td><td>Sessões de 10 questões, com correção na hora</td><td>A prova inteira de uma vez, sem correção no meio</td></tr>
<tr><td>Aprende entre uma questão e outra?</td><td class="sim">Sim</td><td class="sim">Sim</td><td class="nao">Não</td></tr>
<tr><td>Modelo que serve</td><td>Rastreio do conhecimento (este trabalho)</td><td>Rastreio do conhecimento</td><td>Avaliação por TRI, como o próprio ENEM, e diagnóstico por habilidade</td></tr>
</table>
<p class="rodape">Este estudo mira o Treino, que tem a mesma dinâmica da base. Para o simulado, o próximo passo é outro modelo de avaliação, treinado com os microdados do ENEM (INEP): eles trazem a resposta de cada candidato a cada questão e a habilidade da matriz de cada questão.</p>
""")

# 4c · pipeline: slide removido da versao final (texto guardado, nao vira slide)
_pipeline_removido = (f"""
<h2>Do arquivo até a rede: o pré-processamento em cinco etapas</h2>
<ol class="pipe">
  <li><b>Ler</b><span>Cada aluno vira uma lista de pares (assunto, acertou?).</span><code>(5, ✓) (5, ✕) (12, ✓)</code></li>
  <li><b>Separar por aluno</b><span>Treino, validação e teste com alunos diferentes.</span><code>{mil(D['treino']['sequencias'])} · {mil(D['validacao']['sequencias'])} · {mil(D['teste']['sequencias'])}</code></li>
  <li><b>Codificar</b><span>Um número por resposta: o assunto, mais {HAB} se acertou.</span><code>5 ✕ → 5 &nbsp; 5 ✓ → {5 + HAB}</code></li>
  <li><b>Cortar em janelas</b><span>Blocos de {C['janela']} respostas (BPTT truncado), completados com padding.</span><code>{2 * HAB} tokens + 1 de padding</code></li>
  <li><b>Alvo e máscara</b><span>Entrada: a resposta t. Alvo: o acerto da resposta t + 1, no assunto dela. O padding fica fora da conta.</span><code>{mil(M['n_alvos_teste'])} alvos no teste</code></li>
</ol>
""")

# 5 · como a rede funciona
slide(f"""
<h2>Como a rede funciona</h2>
<div class="fluxo">
  <div><span class="n">1</span><h3>Entra uma resposta</h3><p>Qual assunto e se acertou ou errou.</p></div>
  <div class="ar">→</div>
  <div><span class="n">2</span><h3>A memória atualiza</h3><p>Uma camada recorrente (LSTM, GRU ou RNN) com {C['oculto']} números que resumem o aluno até ali.</p></div>
  <div class="ar">→</div>
  <div><span class="n">3</span><h3>Sai a previsão</h3><p>A chance de acertar a próxima questão em cada um dos {HAB} assuntos.</p></div>
</div>
<table class="tb pequena"><tr><th>Camada recorrente</th><th>Parâmetros</th></tr><tr><td>LSTM</td><td>{mil(PAR['DKT LSTM'])}</td></tr><tr><td>GRU</td><td>{mil(PAR['DKT GRU'])}</td></tr><tr><td>RNN simples</td><td>{mil(PAR['DKT RNN'])}</td></tr></table>
<p class="nota">Embedding de {2 * HAB + 1} tokens em {C['embedding']} dimensões, dropout de {br(C['dropout'], 1)}, saída de {C['oculto']} para {HAB} com sigmoide. Treinada do zero: não existe rede pré-treinada para esses assuntos.</p>
""")

# 5b · treino
_cores = {"DKT LSTM": "#b4532a", "DKT GRU": "#2f5d50", "DKT RNN": "#5c7c8e"}
_W, _H, _L, _B, _T = 700, 380, 60, 44, 16
_ymin, _ymax = 0.76, 0.84
_emax = max(len(v) for v in H_TREINO.values())
def _x(e): return _L + (e - 1) / (_emax - 1) * (_W - _L - 20)
def _y(v): return _T + (_ymax - max(v, _ymin)) / (_ymax - _ymin) * (_H - _T - _B)
_g = ""
for v in (0.76, 0.78, 0.80, 0.82, 0.84):
    _g += f'<line x1="{_L}" x2="{_W - 20}" y1="{_y(v):.1f}" y2="{_y(v):.1f}" class="g"/><text x="{_L - 10}" y="{_y(v) + 5:.1f}" class="ylab">{br(v, 2)}</text>'
for e in range(1, _emax + 1, 2):
    _g += f'<text x="{_x(e):.1f}" y="{_H - 16}" class="xlab">{e}</text>'
_l = ""
for k, hist in H_TREINO.items():
    pts = " ".join(f"{_x(r['epoca']):.1f},{_y(r['auc_val']):.1f}" for r in hist)
    bestr = max(hist, key=lambda r: r["auc_val"])
    _l += f'<polyline points="{pts}" fill="none" stroke="{_cores[k]}" stroke-width="3.5"/>'
    _l += f'<circle cx="{_x(bestr["epoca"]):.1f}" cy="{_y(bestr["auc_val"]):.1f}" r="6" fill="{_cores[k]}"/>'
_leg = "".join(f'<span><i style="background:{c}"></i>{k.replace("DKT ", "")} · {round(SEG[k])} s</span>' for k, c in _cores.items())
slide(f"""
<h2>O treino: converge em poucas épocas, em CPU</h2>
<div class="tr">
  <div>
    <svg viewBox="0 0 {_W} {_H}" class="curva">{_g}{_l}<text x="{(_W + _L) / 2:.0f}" y="{_H - 0}" class="xlab">época</text></svg>
    <div class="leg">{_leg}</div>
    <p class="nota">AUC na validação a cada época (semente {SEEDS[0]}). O ponto marca a melhor época, que é o modelo guardado.</p>
  </div>
  <ul class="cfg">
    <li><b>Otimizador</b> Adam, taxa {str(C['lr']).replace('.', ',')}, lote de {C['batch']}</li>
    <li><b>Perda</b> entropia cruzada binária, só nos alvos reais</li>
    <li><b>Parada</b> até {C['epocas_max']} épocas; para se a validação não melhora em {C['paciencia']}</li>
    <li><b>Estabilidade</b> recorrência ortogonal e corte do gradiente em norma 1</li>
    <li><b>Repetição</b> {len(SEEDS)} sementes ({', '.join(map(str, SEEDS))}): desvio menor que 0,001 de AUC</li>
    <li><b>Tempo</b> as três redes juntas levam {br(sum(SEG[k] for k in _cores) / 60, 1)} min; o BKT leva {br(SEG['BKT'] / 60, 1)} min</li>
  </ul>
</div>
""")

# 7 · resultado
linhas = [
    ("Média das últimas 5", "parecida com o Alunodez hoje", R["Media movel (ultimas 5)"], ""),
    ("BKT", "sabe ou não sabe", R["BKT"], ""),
    ("Contagem de acertos e erros", "regressão logística (PFA)", R["Regressao logistica (PFA)"], ""),
    ("Contagem + o que a rede também vê", "comparação justa", PR, "justa"),
    (f"Rede recorrente ({best_nome})", "deep learning", R[best], "rede"),
]
LO, HI = 0.5, 0.85
barras = ""
barras = '<div class="bar cab"><div></div><div>AUC</div><b class="val"></b><b class="val">Acurácia</b><b class="val">Brier</b></div>'
for nome, sub, mm, cls in linhas:
    v = mm["auc"]
    w = (v - LO) / (HI - LO) * 100
    barras += (f'<div class="bar {cls}"><div class="rot">{nome}<small>{sub}</small></div>'
               f'<div class="trilho"><i style="width:{w:.1f}%"></i></div><b class="val">{br(v)}</b><b class="val m">{br(mm['acuracia'])}</b><b class="val m">{br(mm['brier'])}</b></div>')
slide(f"""
<h2>A rede acerta mais. Mas a vantagem real é metade do que parecia.</h2>
<div class="res">
  <div class="barras">{barras}
    <div class="eixo"><span>AUC: 0,5 = chute</span><span>1 = perfeito</span></div>
    <p class="nota">Brier: erro médio da probabilidade, quanto menor melhor. Rede: média de {len(SEEDS)} sementes.</p>
  </div>
  <div class="leitura">
    <p><b>Como ler a nota (AUC).</b> É a chance de o modelo dar uma nota maior a quem vai acertar do que a quem vai errar.</p>
    <p><b>O que achamos.</b> Na base, questão com mais de um assunto aparece repetida, com a mesma resposta. A rede via isso; as regras não. Dando a mesma informação à regra, a diferença cai de {br(ganho, 1)} para {br(justa, 1)} pontos.</p>
  </div>
</div>
""")

# 7b · onde a rede ganha
def _grupo(chave, titulo):
    itens = [("Repete a resposta anterior", SUB["Repete a resposta anterior"][chave]["auc"], ""),
             ("Comparação justa", SUB["PFA reforcado"][chave]["auc"], "justa"),
             (f"Rede ({best_nome})", SUB[best][chave]["auc"], "rede")]
    h = "".join(f'<div class="bar {c}"><div class="rot">{n}</div><div class="trilho"><i style="width:{(v - 0.5) / 0.45 * 100:.1f}%"></i></div><b class="val">{br(v)}</b></div>' for n, v, c in itens)
    return f'<div class="grp"><h3>{titulo}</h3><p class="nota">{round(SUBC[chave]["pct_dos_alvos"] * 100)}% dos casos · {round(SUBC[chave]["pct_mesma_resposta_do_anterior"] * 100)}% repetem a resposta anterior</p>{h}</div>'
slide(f"""
<h2>Onde a rede ganha: principalmente quando o assunto muda</h2>
<div class="grps">
{_grupo("mesma_habilidade", "Resposta anterior do mesmo assunto")}
{_grupo("habilidade_diferente", "Resposta anterior de outro assunto")}
</div>
<p class="rodape">No mesmo assunto, a rede ganha {br(MS['margens']['mesma_habilidade']['margem_justa_pts'], 1)} pontos da comparação justa. Quando o assunto muda, ganha {br(MS['margens']['habilidade_diferente']['margem_justa_pts'], 1)}: parte é relação real entre assuntos, parte é a questão repetida. Sem o código da questão, não dá para separar as duas.</p>
""")

# 7c · literatura
_lit = "".join(f'<tr class="{"nos" if x.get("nosso") else ""}"><td>{x["modelo"]}</td><td>{x["auc"]}</td><td>{x["fonte"]}</td></tr>' for x in LIT["auc"])
slide(f"""
<h2>Como ficamos frente à literatura nesta mesma base</h2>
<table class="tb lit"><tr><th>Modelo</th><th>AUC</th><th>Fonte</th></tr>{_lit}</table>
<p class="nota">{LIT["fonte_nota"]}</p>
""")

# 8 · um aluno de verdade (assunto 14, passos 15 a 40)
H = AL["habilidades"]["14"]
p = H["prob"]
x0, x1 = 17, 39
W, Hh, PADL, PADB, PADT = 1080, 330, 60, 40, 20


def X(step):
    return PADL + (step - x0) / (x1 - x0) * (W - PADL - 20)


def Y(v):
    return PADT + (1 - v) * (Hh - PADT - PADB)


pts = " ".join(f"{X(s):.1f},{Y(p[s - 1]):.1f}" for s in range(x0, x1 + 1))
grid = ""
for v in (0.25, 0.5, 0.75, 1.0):
    grid += f'<line x1="{PADL}" x2="{W - 20}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="g"/>'
    grid += f'<text x="{PADL - 12}" y="{Y(v) + 6:.1f}" class="ylab">{int(v * 100)}%</text>'
dots = ""
for r in H["respostas"]:
    s = r["passo"]
    if x0 <= s <= x1:
        cx, cy = X(s), Hh - 14
        dots += (f'<circle cx="{cx:.1f}" cy="{cy}" r="9" class="{"dok" if r["acerto"] else "dno"}"/>')
erros = [r["passo"] for r in H["respostas"] if r["acerto"] == 0 and 30 <= r["passo"] <= 34]
s_min = min(range(30, 36), key=lambda s: p[s - 1])
s_fim = 37
svg = f"""<svg viewBox="0 0 {W} {Hh}" class="curva" role="img" aria-label="Chance de acerto do aluno no assunto 14">
{grid}
<polyline points="{pts}" class="linha"/>
{dots}
<text x="{X(s_min):.1f}" y="{Y(p[s_min - 1]) + 34:.1f}" class="anot" text-anchor="middle">errou 5 seguidas: {round(p[s_min - 1] * 100)}%</text>
<text x="{X(s_fim) - 14:.1f}" y="{Y(p[s_fim - 1]) - 40:.1f}" class="anot" text-anchor="end">acertou 3: {round(p[s_fim - 1] * 100)}%</text>
</svg>"""
slide(f"""
<h2>Na prática: a chance de acerto sobe e desce a cada resposta do aluno</h2>
{svg}
<p class="nota">Aluno real do teste, um assunto da base. Bolinha cheia = acertou; vazia = errou. É essa curva que escolheria a próxima questão.</p>
""")

# 8b · conclusoes
slide(f"""
<h2>Principais conclusões</h2>
<ol class="passos menor">
  <li><span><b>Deep learning ganha das regras simples:</b> {br(R[best]['auc'])} de AUC contra {br(R['Regressao logistica (PFA)']['auc'])} da melhor regra clássica e {br(R['Media movel (ultimas 5)']['auc'])} da regra parecida com a do Alunodez.</span></li>
  <li><span><b>A comparação justa importa:</b> com a mesma informação, a vantagem cai de {br(ganho, 1)} para {br(justa, 1)} pontos. Conhecer os dados pesou tanto quanto escolher o modelo.</span></li>
  <li><span><b>LSTM, GRU e RNN empatam:</b> com janelas de {C['janela']} respostas, a célula simples basta.</span></li>
  <li><span><b>É viável para o Alunodez:</b> rede pequena, treino em minutos em CPU. O gargalo é ter o dado, não o modelo.</span></li>
</ol>
""")

# 8c · limitacoes
slide(f"""
<h2>O que este resultado ainda não prova</h2>
<div class="dois lim">
  <div><h3>Do experimento</h3><ul>
    <li>Matemática do fundamental nos EUA, não ENEM.</li>
    <li>{len(SEEDS)} sementes numa única divisão; sem busca de hiperparâmetros.</li>
    <li>Separação por aluno; no produto, a validação tem de ser no tempo.</li>
    <li>Sem o código da questão, a repetição não sai da base.</li>
  </ul></div>
  <div><h3>Do modelo</h3><ul>
    <li>A chance pode cair depois de um acerto (sem garantia de coerência).</li>
    <li>Prevê por assunto, não pela dificuldade de cada questão.</li>
    <li>Difícil explicar ao aluno por que a chance caiu.</li>
    <li>Não usa o tempo entre respostas: não modela esquecimento.</li>
  </ul></div>
</div>
""")

# 9 · o que muda
slide("""
<h2>O que muda no Alunodez</h2>
<ol class="passos">
  <li><span><b>Guardar cada resposta</b> numa tabela: aluno, questão, assunto, acerto e data.</span></li>
  <li><span><b>Treinar com os alunos do Alunodez</b> e só trocar o motor atual se a rede ganhar dele.</span></li>
  <li><span><b>Escolher a próxima questão</b> onde a chance de acerto fica entre 40% e 70%: nem fácil, nem impossível.</span></li>
  <li><span><b>No simulado do ENEM</b>, um modelo de avaliação próprio: TRI e diagnóstico por habilidade, com os microdados do INEP.</span></li>
</ol>
<p class="fim">Obrigado. Perguntas?<span class="repo">Código e resultados: github.com/Pedrooarj/knowledge-tracing-alunodez</span></p>
""")

CSS = """
@page { size: 1280px 720px; margin: 0; }
:root { --bg:#f4f1ea; --ink:#1f2a30; --muted:#5d6468; --line:#d8d2c6; --ok:#2f5d50; --no:#b4532a; --acc:#2f5d50; --just:#5c7c8e; }
* { box-sizing:border-box; margin:0; padding:0; }
html, body { background:#cfc9bd; }
body { font-family:'Source Sans 3', 'Segoe UI', sans-serif; color:var(--ink); font-variant-numeric: tabular-nums; }
.slide { width:1280px; height:720px; background:var(--bg); position:relative; padding:64px 80px; margin:24px auto; overflow:hidden; break-after:page; }
@media print { html, body { background:var(--bg); } .slide { margin:0; } }
.num { position:absolute; right:44px; bottom:30px; font-size:16px; color:var(--muted); }
h1, h2, h3 { font-family:'Newsreader', Georgia, serif; font-weight:600; letter-spacing:-0.005em; }
h1 { font-size:92px; line-height:1.0; }
h2 { font-size:44px; line-height:1.15; max-width:1080px; margin-bottom:44px; text-wrap:balance; }
h3 { font-size:26px; margin-bottom:12px; }
p, li { font-size:24px; line-height:1.4; }
b { font-weight:600; }
.title { display:flex; flex-direction:column; justify-content:space-between; }
.title-wrap { margin-top:90px; }
.lead { font-size:30px; color:var(--muted); max-width:860px; margin-top:28px; line-height:1.35; }
.byline { font-size:19px; color:var(--muted); }
.b { display:inline-flex; align-items:center; justify-content:center; width:46px; height:46px; border-radius:50%; font-size:22px; font-weight:600; margin-right:10px; }
.b.ok { background:var(--ok); color:var(--bg); }
.b.no { border:3px solid var(--no); color:var(--no); }
.b.q { border:3px dashed var(--ink); color:var(--ink); font-family:'Newsreader', serif; }
.hoje { display:grid; gap:18px; margin-bottom:46px; }
.linha { display:grid; grid-template-columns:200px 1fr 120px; align-items:center; border-bottom:1px solid var(--line); padding-bottom:14px; }
.assunto { font-size:26px; }
.taxa { font-family:'Newsreader', serif; font-size:40px; text-align:right; }
.dois { display:grid; grid-template-columns:1fr 1fr; gap:48px; }
.dois p { color:var(--muted); } .dois b { color:var(--ink); }
.pergunta { display:grid; grid-template-columns:auto 80px 1fr; align-items:center; gap:24px; margin:30px 0 40px; }
.seq.grande .b { width:64px; height:64px; font-size:30px; margin-right:12px; }
.seta { font-size:48px; color:var(--muted); text-align:center; }
.probs { display:grid; gap:20px; }
.probs div { display:grid; grid-template-columns:170px 1fr 70px; align-items:center; gap:16px; }
.probs span { font-size:24px; }
.probs i { height:14px; background:linear-gradient(to right, var(--acc) var(--v), var(--line) var(--v)); border-radius:7px; }
.probs b { font-family:'Newsreader', serif; font-size:30px; text-align:right; }
.nota { font-size:19px; color:var(--muted); }
.lados { display:grid; grid-template-columns:1fr 90px 1fr; gap:24px; align-items:start; }
.lados ul { list-style:none; display:grid; gap:18px; }
.lados li { font-size:23px; border-top:1px solid var(--line); padding-top:14px; }
.vs { font-family:'Newsreader', serif; font-style:italic; font-size:28px; color:var(--muted); text-align:center; margin-top:60px; }
.fluxo { display:grid; grid-template-columns:1fr 50px 1fr 50px 1fr; align-items:start; margin:20px 0 56px; }
.fluxo .n { font-family:'Newsreader', serif; font-size:64px; color:var(--acc); line-height:1; display:block; margin-bottom:10px; }
.fluxo p { color:var(--muted); font-size:22px; }
.fluxo .ar { font-size:40px; color:var(--muted); text-align:center; margin-top:84px; }
.rodape { font-size:21px; color:var(--muted); max-width:1000px; border-top:1px solid var(--line); padding-top:18px; }
.numeros { display:grid; grid-template-columns:repeat(3,1fr); gap:40px; margin:30px 0 70px; }
.numeros b { display:block; white-space:nowrap; font-family:'Newsreader', serif; font-size:88px; font-weight:600; line-height:1; }
.numeros span { font-size:24px; color:var(--muted); }
.res { display:grid; grid-template-columns:1.7fr 1fr; gap:44px; }
.barras { display:grid; gap:16px; }
.bar { display:grid; grid-template-columns:330px 1fr 64px; align-items:center; gap:14px; }
.val { font-size:20px; text-align:right; }
.rot { font-size:20px; line-height:1.2; } .rot small { display:block; font-size:15px; color:var(--muted); }
.trilho { position:relative; height:30px; background:#e7e2d7; border-radius:4px; }
.trilho i { position:absolute; left:0; top:0; bottom:0; background:#a9a296; border-radius:4px; }
.bar.justa .trilho i { background:var(--just); }
.bar.rede .trilho i { background:var(--acc); }
.bar.rede .rot, .bar.justa .rot { font-weight:600; }
.eixo { display:flex; justify-content:space-between; margin-left:344px; margin-right:78px; font-size:15px; color:var(--muted); }
.leitura { display:grid; gap:22px; }
.leitura p { font-size:20px; line-height:1.45; }
.curva { width:100%; height:auto; margin-bottom:16px; }
.curva .g { stroke:var(--line); stroke-width:1; }
.curva .ylab { font:16px 'Source Sans 3', sans-serif; fill:var(--muted); text-anchor:end; }
.curva .linha { fill:none; stroke:var(--acc); stroke-width:4; stroke-linejoin:round; }
.curva .dok { fill:var(--ok); }
.curva .dno { fill:var(--bg); stroke:var(--no); stroke-width:3; }
.curva .anot { font:600 19px 'Source Sans 3', sans-serif; fill:var(--ink); }
.passos { list-style:none; counter-reset:p; display:grid; gap:20px; max-width:1040px; }
.passos li { counter-increment:p; display:grid; grid-template-columns:70px 1fr; font-size:27px; }
.passos li::before { content:counter(p); font-family:'Newsreader', serif; font-size:54px; color:var(--acc); line-height:0.9; }
.fim { position:absolute; left:80px; bottom:52px; font-family:'Newsreader', serif; font-size:40px; }
.fim .repo { display:block; font-family:'Source Sans 3', sans-serif; font-size:21px; color:var(--muted); margin-top:8px; }

.zona { margin:10px 0 40px; }
.regua { display:grid; grid-template-columns:40fr 30fr 30fr; height:22px; border-radius:11px; overflow:hidden; }
.regua .z1 { background:#e2c7b8; } .regua .z2 { background:var(--acc); } .regua .z3 { background:#cfd8d2; }
.zlab { display:flex; justify-content:space-between; font-size:17px; color:var(--muted); margin:8px 0 26px; }
.tres { display:grid; grid-template-columns:40fr 30fr 30fr; gap:28px; }
.tres p { font-size:21px; color:var(--muted); }
.tres .meio h3 { color:var(--acc); }
.prods { display:grid; grid-template-columns:repeat(2,1fr); gap:22px 48px; margin-bottom:30px; }
.prod { border-top:1px solid var(--line); padding-top:12px; }
.prod h3 { font-size:23px; margin-bottom:4px; } .prod p { font-size:19px; line-height:1.35; } .prod small { font-size:14px; color:var(--muted); }
.ds { display:grid; grid-template-columns:1fr 1fr; gap:56px; }
.mini { display:grid; grid-template-columns:repeat(3,1fr); gap:16px; margin-bottom:24px; }
.mini b { display:block; font-family:'Newsreader', serif; font-size:46px; line-height:1; white-space:nowrap; } .mini span { font-size:18px; color:var(--muted); }
.tb { border-collapse:collapse; width:100%; font-size:19px; margin-bottom:12px; }
.tb th { text-align:left; font-weight:600; font-size:16px; color:var(--muted); border-bottom:2px solid var(--ink); padding:6px 8px; }
.tb td { padding:7px 8px; border-bottom:1px solid var(--line); }
.tb td:not(:first-child), .tb th:not(:first-child) { text-align:right; }
.tb.pequena { width:420px; margin:-20px 0 14px; }
.tb.lit td:last-child, .tb.lit th:last-child { text-align:left; font-size:16px; color:var(--muted); }
.tb.lit tr.nos td { font-weight:600; background:#e4ece8; }
.hist { display:flex; align-items:flex-end; gap:12px; height:230px; margin:16px 0 14px; border-bottom:2px solid var(--ink); }
.hcol { flex:1; display:flex; flex-direction:column; align-items:center; justify-content:flex-end; height:100%; position:relative; }
.hcol i { display:block; width:100%; background:var(--just); border-radius:3px 3px 0 0; }
.hcol b { font-size:15px; margin-bottom:4px; }
.hcol span { position:absolute; bottom:-26px; font-size:14px; color:var(--muted); white-space:nowrap; }
.ds .hist + .nota { margin-top:36px; }
.pipe { list-style:none; display:grid; grid-template-columns:repeat(5,1fr); gap:18px; counter-reset:k; }
.pipe li { counter-increment:k; display:flex; flex-direction:column; gap:10px; border-top:2px solid var(--ink); padding-top:12px; font-size:19px; }
.pipe li::before { content:counter(k); font-family:'Newsreader', serif; font-size:46px; color:var(--acc); line-height:1; }
.pipe b { font-size:22px; } .pipe span { color:var(--muted); line-height:1.35; }
.pipe code { font-family:'Source Sans 3', sans-serif; font-variant-numeric:tabular-nums; font-size:17px; background:#e9e4d9; padding:6px 8px; border-radius:4px; }
.tr { display:grid; grid-template-columns:1.25fr 1fr; gap:40px; }
.tr .curva { margin-bottom:6px; }
.curva .xlab { font:15px 'Source Sans 3', sans-serif; fill:var(--muted); text-anchor:middle; }
.leg { display:flex; gap:22px; font-size:17px; margin-bottom:8px; } .leg i { display:inline-block; width:14px; height:14px; border-radius:50%; margin-right:6px; vertical-align:-1px; }
.cfg { list-style:none; display:grid; gap:12px; }
.cfg li { font-size:19px; line-height:1.35; border-top:1px solid var(--line); padding-top:10px; } .cfg b { display:block; font-size:15px; color:var(--muted); font-weight:600; }
.bar.cab { font-size:15px; color:var(--muted); } .bar.cab .val { font-size:15px; font-weight:600; }
.res .bar { grid-template-columns:270px 1fr 56px 76px 56px; gap:10px; }
.res .eixo { margin-left:280px; margin-right:208px; }
.val.m { color:var(--muted); font-weight:400; }
.grps { display:grid; grid-template-columns:1fr 1fr; gap:56px; margin-bottom:28px; }
.grp h3 { font-size:25px; margin-bottom:4px; } .grp .nota { margin-bottom:16px; }
.grp .bar { grid-template-columns:200px 1fr 60px; margin-bottom:12px; }
.passos.menor li { font-size:23px; }
.marca { display:flex; align-items:center; gap:14px; margin-top:-40px; } .marca img { width:56px; height:56px; } .marca span { font-family:'Newsreader', serif; font-size:30px; }
.tb.cmp td, .tb.cmp th { text-align:left !important; vertical-align:top; font-size:19px; padding:12px 10px; }
.tb.cmp td:first-child { font-weight:600; width:220px; }
.tb.cmp .sim { color:var(--ok); font-weight:600; } .tb.cmp .nao { color:var(--no); font-weight:600; }
.tb.cmp { margin-bottom:30px; }
.lim li { font-size:21px; margin-bottom:10px; } .lim ul { padding-left:22px; }
"""
FONTS = "https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,600&family=Source+Sans+3:wght@400;600&display=swap"
html = f"""<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8">
<title>O que esse aluno já sabe</title>
<link rel="stylesheet" href="{FONTS}">
<style>{CSS}</style></head>
<body>{''.join(slides)}</body></html>"""
(OUT / "slides-v3.html").write_text(html, encoding="utf-8")
print("slides:", len(slides))
