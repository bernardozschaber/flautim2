# retinanet / centralizado / optunaFocalF1

```
upload/    o que sobe na plataforma (codigo + Dataset/, que nao vai para o git)
logs/      log do job da plataforma (tbdataset3-final.md e o run valido)
outputs/   saidas do job tbdataset3 (output.txt, results.csv, optuna/, .pt)
           e o .tar original baixado da plataforma
logs/testes, outputs/testes   runs de teste: CPU (driver CUDA 12.8 x torch
           cu132) e 2 epocas na GPU MIG, antes do run completo
```

## Resultado (job tbdataset3, 05-06/12/2026, H200, `RETINA_OPTUNA_TIMEOUT_HOURS=24`)

Busca de 20,3 h (20 trials: 7 completos, 13 podados) + retreino de 30 epocas
em 3,1 h. Vencedor: trial 9 (lr 1,94e-3, momentum 0,948, wd 3,46e-4,
grad_clip 5, lote 4, alpha 0,6, gamma 1,5, fg_iou 0,4, nms 0,3, merge_nms 0,25).

| Teste, limiar 0,5 | P | R | F1 | AP_TESE | AP_VOC |
|---|---|---|---|---|---|
| Flautim 2.0 | 0,8546 | 0,8713 | 0,8629 | 0,8427 | 0,9369 |
| Flautim 1   | 0,8281 | 0,9104 | 0,8673 | 0,8593 | 0,9297 |

O Optuna propos as mesmas configuracoes na mesma ordem da Flautim 1; o
vencedor mudou (la foi o trial 1) porque a poda divergiu com a GPU diferente.
Port considerado validado.

## Mudanças depois do run validado (08/12/2026)

O algoritmo, o espaço de busca e os hiperparâmetros continuam iguais. Mudou
só o uso de CPU e a medição:

- **CPU:** threads do torch e workers do DataLoader de treino calculados pela
  cota de CPU do pod (`fl_common.ajustar_cpu`). No run validado, o torch abriu
  112 threads para uma cota de 6 CPUs e o carregamento rodava todo no processo
  principal. `RETINA_NUM_WORKERS` (padrão `auto` = CPUs − 2, no máximo 8;
  `0` volta ao comportamento antigo) e `RETINA_TORCH_THREADS` sobrescrevem.
  Com workers, cada um tem o seu sorteio de recortes (`semear_worker`).
- **Tracker de custo** no retreino final. Grava `tracker/epocas.csv` (tempo,
  VRAM, RAM e energia da GPU por época) e `tracker/resumo.json` (totais,
  métricas de teste, duração da busca, CodeCarbon), lidos pelo
  `ferramentas/pareto.py`.

Como os recortes sorteados mudam com os workers, um run novo não repete
exatamente o tbdataset3.

## Origem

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
