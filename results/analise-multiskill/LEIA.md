# Análise multi-habilidade (sem retreino), 2026-12-10

Rodar (cerca de 5 min em CPU, o BKT é o mais lento): `.venv\Scripts\python.exe analise_multiskill.py` na raiz do projeto. Grava `resultado.json` nesta pasta.

[fato] 100.189 alvos de teste; as AUC dos 9 DKT e dos 3 baselines batem com o `metrics.json` (diferença máxima 0,0000).
[fato] Subconjuntos: mesma habilidade do passo anterior = 54.614 alvos (54,5%), 66,5% com a mesma resposta do anterior; habilidade diferente = 45.575 (45,5%), 78,1% com a mesma resposta do anterior. É nesse segundo grupo que caem as questões multi-habilidade intercaladas ("4,5,4,5").

AUC no teste (DKT: média de 3 sementes, desvio entre parênteses):

| Modelo | Total | Mesma habilidade | Habilidade diferente |
|---|---|---|---|
| Repete a resposta anterior | 0,686 | 0,639 | 0,743 |
| Média móvel (últimas 5) | 0,684 | 0,692 | 0,680 |
| BKT | 0,710 | 0,712 | 0,708 |
| PFA (kt.py) | 0,716 | 0,719 | 0,712 |
| PFA reforçado | 0,766 | 0,725 | 0,815 |
| DKT LSTM | 0,816 (0,0007) | 0,737 (0,0008) | 0,892 (0,0014) |
| DKT GRU | 0,822 (0,0006) | 0,745 (0,0003) | 0,895 (0,0010) |
| DKT RNN | 0,817 (0,0007) | 0,743 (0,0003) | 0,888 (0,0012) |

[fato] Repete a anterior: acurácia 0,718 no total (0,665 e 0,781 por subconjunto), acima da acurácia do PFA (0,713). PFA reforçado: acurácia 0,739, Brier 0,177 (kt.py: 0,713 e 0,192).
[fato] Margem nos slides hoje (DKT GRU menos PFA): 10,6 pontos de AUC. Margem justa (DKT GRU menos PFA reforçado): 5,6 pontos.
[fato] Por subconjunto, DKT GRU menos PFA reforçado: 2,0 pontos na mesma habilidade e 8,0 na habilidade diferente.

Leitura honesta:
1. [fato] Dar ao PFA só três números que o DKT já via (resposta anterior de qualquer habilidade e acertos e erros totais do aluno) tira quase metade da margem (de 10,6 para 5,6 pontos); [suposição] boa parte dessa metade é a repetição da mesma questão por habilidade, não modelagem de conhecimento.
2. [fato] Onde o passo anterior é da mesma habilidade, o DKT ganha só 2 a 2,6 pontos de qualquer baseline; [suposição] o ganho grande no outro subconjunto mistura vazamento da questão duplicada com relação real entre habilidades, e estes números não separam as duas coisas (não temos o id da questão nesta versão dos dados).
3. [fato] A vantagem de 5,6 pontos sobre um baseline justo continua real e estável entre sementes (desvio menor que 0,001); [suposição] ela ainda pode cair com um baseline mais forte ou com a versão dos dados sem duplicação, o que não foi testado.

Ressalvas prontas para a fala:
- "Nesta versão do ASSISTments 2009, questão com várias habilidades aparece repetida em passos seguidos com a mesma resposta, e o DKT enxerga isso enquanto os baselines clássicos não; quando damos essa informação ao PFA, a margem cai de cerca de 10 para cerca de 5,6 pontos de AUC."
- "Por isso a comparação justa é a de 5,6 pontos, e o resultado vale para esta versão dos dados; com o identificador da questão daria para remover a duplicação e medir de novo."
