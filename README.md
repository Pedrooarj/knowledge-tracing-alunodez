# Knowledge Tracing para o Alunodez

Trabalho da U3 de Aprendizado Profundo (UFRN/IMD, prof. Patrick Terrematte), dezembro de 2026. Autor: Pedro Otávio.

**Pergunta:** dado o histórico de respostas de um aluno, qual a chance de ele acertar a próxima questão de cada assunto? A aplicação é a escolha da próxima questão no Treino do Alunodez, uma plataforma de estudo para ENEM e concursos.

## O que foi feito

- **Dados:** ASSISTments 2009-2010 skill builder, na versão corrigida ("updated") distribuída com o DKVMN (Zhang et al., 2017). São 325.515 respostas de 4.029 sequências de alunos em 110 habilidades. Os arquivos estão em `data/` e a separação treino, validação e teste é por aluno.
- **Modelos:** DKT (Piech et al., 2015) com LSTM, GRU e RNN simples (embedding 64, camada recorrente de 128, dropout 0,2, saída sigmoide por habilidade), comparado a três baselines: média móvel das últimas 5 respostas, BKT e regressão logística no estilo PFA.
- **Treino:** Adam (taxa 0,001), lote 64, janelas de 100 passos (BPTT truncado), early stopping com paciência 4 e 3 sementes (42, 7 e 123), em CPU.
- **Análise extra (`analise_multiskill.py`):** nesta versão da base, a questão com várias habilidades aparece repetida em passos seguidos. Um PFA "reforçado", que recebe a mesma informação que o DKT vê, mede a margem justa.

## Resultados no teste (100.189 alvos)

| Modelo | AUC | Acurácia | Brier |
|---|---|---|---|
| Média móvel (últimas 5) | 0,684 | 0,689 | 0,232 |
| BKT | 0,710 | 0,715 | 0,193 |
| Regressão logística (PFA) | 0,716 | 0,713 | 0,192 |
| PFA reforçado (comparação justa) | 0,765 | 0,739 | 0,177 |
| DKT RNN | 0,817 ± 0,001 | 0,770 | 0,156 |
| DKT LSTM | 0,816 ± 0,001 | 0,770 | 0,156 |
| DKT GRU | 0,822 ± 0,001 | 0,773 | 0,154 |

O DKT ganha 10,6 pontos de AUC do PFA clássico, mas só 5,6 da comparação justa. Detalhes em `results/analise-multiskill/LEIA.md`.

## Como rodar

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # no Linux: .venv/bin/pip
.venv/Scripts/python kt.py                  # treina tudo e grava results/ (alguns minutos em CPU)
.venv/Scripts/python analise_multiskill.py  # análise da margem justa, sem retreinar
.venv/Scripts/python extrair_aluno.py       # curva de um aluno do teste, do modelo salvo
.venv/Scripts/python build_slides_v3.py apresentacao   # regera os slides a partir dos resultados
```

## Arquivos

| Caminho | O que é |
|---|---|
| `kt.py` | Carga dos dados, baselines, DKT, treino, avaliação e gráficos |
| `analise_multiskill.py` | Análise da repetição de questões com várias habilidades e o PFA reforçado |
| `extrair_aluno.py` | Curva de domínio de um aluno real do teste, a partir de `dkt_lstm_s42.pt` |
| `regen_graficos.py` | Regera os gráficos a partir do `metrics.json`, sem treinar |
| `build_slides_v3.py`, `literatura.json` | Gera a apresentação; todo número sai dos arquivos em `results/` |
| `results/` | Métricas, histórico de treino, gráficos e os 9 modelos treinados (3 células x 3 sementes) |
| `apresentacao/` | Slides em PDF e HTML |

## Referências

- Piech et al. Deep Knowledge Tracing. NeurIPS, 2015.
- Zhang et al. Dynamic Key-Value Memory Networks for Knowledge Tracing. WWW, 2017.
- Corbett e Anderson. Knowledge tracing: Modeling the acquisition of procedural knowledge. 1995.
- Pavlik, Cen e Koedinger. Performance Factors Analysis. 2009.
- Xiong et al. Going Deeper with Deep Knowledge Tracing. EDM, 2016.
- Liu et al. pyKT: A Python Library to Benchmark Deep Learning based Knowledge Tracing Models. NeurIPS, 2022.
