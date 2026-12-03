# retinanet-optunaFocalF1-flautim2

Port do experimento `retinanet-experimentos/retinanet-optunaFocalF1` (Flautim 1)
para a Flautim 2.0, no padrão do modelo do Pedro (`Pedro/`). Algoritmo,
espaço de busca, objetivo e métricas iguais ao original; ver `hiperparametros.md`.

## Upload

Selecionar a pasta `upload/` inteira na plataforma. Ela precisa conter:

```
upload/
  main.py               ponto de entrada (autodetectado; antes run.py)
  requirements.txt      autodetectado
  fl_common.py          OUTPUT_DIR, log, ParametersMixin, append_csv (padrão do Pedro)
  RetinaDataset.py      dataset (sem a classe base da flautim)
  RetinaModel.py        nn.Module + ParametersMixin (antes flautim Model)
  RetinaExperiment.py   treino/validação/teste + run() local (antes flautim Experiment)
  Dataset/              copiar aqui: Annotation.csv + images/  (não versionado)
```

## O que mudou em relação à Flautim 1

| Flautim 1                                   | Flautim 2.0                                     |
|---------------------------------------------|-------------------------------------------------|
| `run.py`                                    | `main.py`                                       |
| `fl.init()` / `context`                     | removido                                        |
| `fl.log(...)`                               | `print` no stdout (vira o `output.txt`)          |
| `context.filesystem.output_path`            | `OUTPUT_DIR` = `../output` ao lado de `upload/`  |
| `flautim.pytorch.Dataset/Model/Experiment`  | classes comuns; `Experiment.run()` reescrito     |
| dataset em `/home/flautim_workplace/...`    | `upload/Dataset/` (ou `RETINA_DATASET_PATH`)     |

## Saídas (`OUTPUT_DIR`)

- `results.csv`: uma linha por época do retreino final (perdas e métricas de validação)
- `optuna/trials.csv`, `optuna/best_params.json`, `optuna/test_metrics.json`
- `retinanet_bacilos.pt` (melhor checkpoint), `model_final.pt` (pesos ao fim do treino)
