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
  Dataset/              (não versionado)
    Annotation.csv      filename,xmin,ymin,xmax,ymax,label
    images/             as lâminas .jpg
    view.py             visualização local; o treino não usa
```

O `main.py` lê sempre de `upload/Dataset/` e, logo no início, confere se
`Annotation.csv` e `images/` estão lá. Se faltar algo, o job para na hora com
`ERRO FATAL: faltando no upload: [...]` no log.

`S4F18.jpg` fica de fora por padrão (`RETINA_EXCLUDE_IMAGES`, padrão
`S4F18.jpg`). Na Flautim 1 essa imagem chegou com 0 bytes no servidor e foi
ignorada em todos os runs; excluí-la aqui reproduz exatamente os splits de lá
(139/20/40, as mesmas imagens de validação e teste). Com
`RETINA_EXCLUDE_IMAGES=""` entram as 200, mas 10 das 40 imagens de teste mudam.

## O que mudou em relação à Flautim 1

| Flautim 1                                   | Flautim 2.0                                     |
|---------------------------------------------|-------------------------------------------------|
| `run.py`                                    | `main.py`                                       |
| `fl.init()` / `context`                     | removido                                        |
| `fl.log(...)`                               | `print` no stdout (vira o `output.txt`)          |
| `context.filesystem.output_path`            | `OUTPUT_DIR` = `../output` ao lado de `upload/`  |
| `flautim.pytorch.Dataset/Model/Experiment`  | classes comuns; `Experiment.run()` reescrito     |
| dataset em `/home/flautim_workplace/...`    | `upload/Dataset/`                                |

## Saídas (`OUTPUT_DIR`)

- `results.csv`: uma linha por época do retreino final (perdas e métricas de validação)
- `optuna/trials.csv`, `optuna/best_params.json`, `optuna/test_metrics.json`
- `retinanet_bacilos.pt` (melhor checkpoint), `model_final.pt` (pesos ao fim do treino)
