# retinanet / centralizado / sementes

Baseline centralizado do RetinaNet repetido com as mesmas 5 sementes de
treino (42–46) dos experimentos federados, no mesmo split (semente 42).

- Sem busca do Optuna: os hiperparâmetros são os vencedores de
  `../optunaFocalF1` (trial 9), fixados no `main.py` via `RETINA_PARAMS_JSON`.
- 30 épocas por semente. O FedNova com 5 sementes levou ~2 h no total depois da
  correção das threads; o centralizado ainda não foi medido. Para dividir, defina
  `RETINA_SEEDS` (ex.: `42,43,44` e `45,46`).
- Cada semente grava em `/output/seed_<s>/` (`optuna/test_metrics.json`,
  `results.csv`, `tracker/`, `output.txt`). Sementes já concluídas são puladas
  se o job for reenviado.
- O código é o de `../optunaFocalF1/upload` (`main.py` vira `centralizado.py`);
  para atualizar, edite lá e rode `../sincronizar.sh`.

Submeter: enviar `upload/` e não definir nenhuma variável. Ao terminar, salvar
o log em `logs/` e extrair o `.tar` em `outputs/`.
