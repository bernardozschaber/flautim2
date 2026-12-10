# retinanet / federado

Quatro estratégias de agregação para o RetinaNet R50-FPN v2, partindo do
experimento centralizado validado (`../centralizado/optunaFocalF1`, job
tbdataset3, F1 de teste 0,8629).

```
fedavg/     fedprox/     fednova/     fedbn/       sem DP
fedavg_dp/  fedprox_dp/  fednova_dp/  fedbn_dp/    com DP (Opacus)
  upload/    o que sobe na plataforma (código + Dataset/, fora do git)
  logs/      log do job (copiar da plataforma)
  outputs/   saídas do job (baixar da plataforma)
sincronizar.sh   copia o código comum de fedavg/upload para as outras pastas
```

O código é **idêntico em todas as pastas**, exceto o `main.py`, que só fixa a
estratégia (e, nas pastas `*_dp`, liga a DP). O `requirements.txt` das pastas
`*_dp` leva também o `opacus`. Para mudar algo: editar em `fedavg/upload/` e rodar
`./sincronizar.sh`.

## O que é igual ao centralizado

Dataset, splits treino/validação/teste (139/20/40, semente 42, sem
`S4F18.jpg`), modelo, perda focal, avaliação (protocolo da tese, IoU 0,1,
limiar 0,5), escolha do checkpoint (melhor AP_VOC na validação) e os
hiperparâmetros do vencedor da busca (trial 9: lr 1,94e-3, momentum 0,948,
wd 3,46e-4, grad_clip 5, lote 4, alpha 0,6, gamma 1,5, fg_iou 0,4, nms 0,3,
merge_nms 0,25). O teste usa as **mesmas 40 imagens**, então dá para comparar
direto.

## O que é federado

- **Clientes:** 5 por padrão, divididos **por lâmina** (S1–S8). Cada
  laboratório tem as suas lâminas, então os dados são não-IID. As 8 lâminas
  são distribuídas equilibrando as imagens de treino (3 clientes com 2
  lâminas, 2 com 1).
- **Orçamento:** 30 rodadas × 1 época local. São as mesmas 30 passagens pelos
  dados do retreino centralizado.
- **Taxa de aprendizado:** o mesmo aquecimento + cosseno do centralizado,
  estendido sobre o treino inteiro. O otimizador (e o momentum) recomeça a
  cada rodada, como num cliente real.
- **Simulação:** os clientes treinam em sequência, no mesmo processo e na
  mesma GPU. O "envio" é uma cópia do `state_dict`, contada em bytes (fp32,
  sem compressão) como se fosse pela rede. Não usa Flower: assim o tempo,
  a memória e a energia de cada cliente são medidos isoladamente.

| Estratégia | O que muda | Comunicação por envio |
|---|---|---|
| FedAvg | média dos pesos ponderada pelo nº de imagens de treino | 145,6 MB |
| FedProx | FedAvg + (μ/2)‖w − w_global‖² na perda local, μ = 0,01 | 145,6 MB |
| FedNova | média das atualizações normalizadas pelos passos locais (com a correção do momentum) | 145,6 MB + 16 B |
| FedBN | FedAvg sem as 53 camadas BatchNorm do backbone, que ficam locais; validação e teste de cada lâmina usam o BN do cliente dono | 145,2 MB |

## Pastas *_dp: as quatro estratégias com privacidade diferencial (Opacus)

Cada cliente treina com DP-SGD (`dp.py`). O gradiente de cada amostra é
cortado na norma C e o lote recebe ruído gaussiano. O servidor só vê modelos
já privatizados, então a garantia não depende de confiar nele.

- **Unidade de privacidade: a imagem.** São usados 1 recorte por imagem por
  época e 8 épocas locais, o mesmo número de passos dos outros experimentos.
  Com 8 recortes por época, a garantia valeria por recorte e seria cerca de
  8× pior para a imagem.
- **Orçamento:** ε = 8 por cliente ao fim das 30 rodadas, com δ = 10⁻³.
  O ruído σ de cada cliente é calculado no início, pela contabilidade RDP do
  Opacus. Os lotes são montados por embaralhamento e o ε segue a análise com
  amostragem de Poisson, que é a aproximação usual.
- **Modelo:**
  - O BatchNorm vira FrozenBatchNorm2d, com as estatísticas do COCO fixas.
    O BN mistura amostras do lote e vazaria dados.
  - Por padrão só as duas cabeças treinam (4,8 M parâmetros). O backbone e o
    FPN ficam congelados e, por isso, não trafegam: o envio cai de 145,6 MB
    para 19,4 MB.
  - Sem AMP.
- **Por estratégia:**

  | Estratégia | Com DP |
  |---|---|
  | FedAvg | igual; o servidor só faz a média de modelos já privatizados |
  | FedNova | igual; a normalização pelos passos locais acontece no servidor |
  | FedProx | o termo proximal μ(w − w_global) depende só dos pesos, então é somado ao gradiente depois do corte e do ruído, sem gastar privacidade |
  | FedBN | com DP o BatchNorm fica congelado e não há nada dele para manter local; o que fica em cada cliente são as camadas de normalização treináveis, as GroupNorm das cabeças (16 tensores), seguindo a mesma ideia do FedBN |

- **Ganchos no tracker:** `dp_sigma` e `dp_epsilon` em `clientes.csv`, por
  rodada. O ε final de cada cliente vai para `resumo.json`.
- **Atenção:** com lotes de 4 imagens e ~20–35 imagens por cliente, o ruído
  necessário é alto (σ ≈ 3–4). Espere uma queda forte de desempenho. Este
  primeiro run serve para calibrar.

| Variável | Padrão | Para quê |
|---|---|---|
| `RETINA_DP` | 1 nas pastas `*_dp`, 0 nas outras | liga a DP |
| `RETINA_DP_EPSILON` | 8 | ε alvo por cliente, no treino todo |
| `RETINA_DP_DELTA` | 1e-3 | δ |
| `RETINA_DP_CLIP` | 1.0 | norma máxima do gradiente de cada amostra (C) |
| `RETINA_DP_RUIDO` | — | fixa σ em vez de calculá-lo pelo ε (`0` = sem ruído, para isolar o efeito do corte e do congelamento) |
| `RETINA_DP_TREINAVEL` | `cabecas` | `fpn_cabecas` ou `tudo` treinam mais camadas (mais ruído no total) |

## Tracker de custo (todos os experimentos)

`tracker.py` grava em `/output/tracker/`:

| Arquivo | Conteúdo |
|---|---|
| `clientes.csv` | por cliente e rodada: tempo de treino (total e por época), pico de VRAM e RAM, energia da GPU, bytes de download e upload |
| `clientes_epocas.csv` | tempo e perda de cada época local |
| `servidor.csv` | por rodada: tempo de agregação, pico de RAM, memória dos modelos recebidos, comunicação acumulada |
| `escalabilidade.csv` | tempo de agregação com N = 5 e N = 10 clientes, usando os estados reais da última rodada |
| `resumo.json` | totais, métricas de teste e (se disponível) a energia total do CodeCarbon |
| `emissions.csv` | saída do CodeCarbon |

A energia por cliente vem do contador da NVML (o mesmo do nvidia-smi). Numa
fatia MIG a NVML não informa energia e o valor fica NaN; nesse caso só o
CodeCarbon (estimado) cobre o run.

Tabela e gráfico de Pareto (métrica × comunicação total), depois de baixar
os outputs:

```
python retinanet/ferramentas/pareto.py retinanet/federado/*/outputs \
    retinanet/centralizado/optunaFocalF1/outputs --saida retinanet/ferramentas/pareto
```

## Submeter

1. Na plataforma, enviar a pasta `upload/` da estratégia. O `main.py` e o
   `requirements.txt` são detectados sozinhos.
2. Não precisa de nenhuma variável de ambiente; os padrões já são os do
   experimento. Estimativa: **~4–5 h por estratégia** numa H200 (cada época
   levou ~8 min no centralizado). Comunicação por experimento:
   5 clientes × 30 rodadas × 2 × 145,6 MB ≈ **43,7 GB**.
3. Ao terminar, salvar o log em `logs/` e extrair o `.tar` em `outputs/`.

Variáveis opcionais:

| Variável | Padrão | Para quê |
|---|---|---|
| `RETINA_FL_CLIENTES` | 5 | número de clientes (por lâmina: até 8) |
| `RETINA_FL_PARTICAO` | `lamina` | `iid` sorteia as imagens entre os clientes |
| `RETINA_FL_RODADAS` | 30 | rodadas |
| `RETINA_FL_EPOCAS_LOCAIS` | 1 | épocas locais por rodada |
| `RETINA_FL_MU` | 0.01 | μ do FedProx |
| `RETINA_FL_VAL_EVERY` | 1 | validar a cada N rodadas |
| `RETINA_FL_ESCALABILIDADE` | `5,10` | valores de N medidos na agregação |
| `RETINA_NUM_WORKERS` | `auto` | processos que preparam os recortes de treino; `auto` = CPUs da cota − 2, no máximo 8 (`0` = tudo no processo principal, como nos primeiros jobs) |
| `RETINA_TIMEOUT_WORKER` | 600 | segundos que um worker pode levar para entregar um lote antes de o job dar erro (em vez de ficar parado) |
| `RETINA_TORCH_THREADS` | cota de CPU do pod | threads do torch (o padrão lê o `cpu.max` do cgroup) |
| `RETINA_CODECARBON` | 1 | 0 desliga o CodeCarbon |
| `RETINA_PARAMS_JSON` | — | sobrescreve hiperparâmetros, ex.: `{"batch_size": 8}` |
| `RETINA_MAX_IMAGES`, `RETINA_CROPS_PER_IMAGE` | — | teste rápido com poucos dados |

### Incidente de 09/12/2026: jobs parados no primeiro lote

Os jobs com DP (e os outros submetidos com o mesmo código) ficaram horas
parados em `inicio da epoca 1/240; lotes=6`, sem erro. A linha
`primeiro lote` nunca apareceu, então o travamento foi no DataLoader, antes
do modelo. A causa foi o OpenCV: no Linux ele usa um pool de threads
próprio, o processo principal usa esse pool ao carregar as imagens, e os
workers do DataLoader (criados por fork) herdam um pool sem threads. O
`cv2.setNumThreads(1)` de cada worker (ou a primeira operação paralela do
OpenCV nele) fica esperando por threads que não existem.
No Mac o OpenCV usa outro mecanismo (GCD) e os workers nascem por spawn,
por isso o teste local não pegou.

Correção (`RetinaDataset.py`):

- `cv2.setNumThreads(0)` no import, então o pool nunca é criado, e nada de
  `setNumThreads` dentro dos workers;
- antes do treino, `testar_workers` busca um lote com os workers (limite de
  120 s). Se falhar, o log mostra um AVISO e o job segue com
  `num_workers=0`;
- `timeout` no DataLoader (`RETINA_TIMEOUT_WORKER`, 600 s): um worker
  travado vira erro no log, não um job parado.

Os logs e outputs desses runs estão em `*_dp/logs/travado-2026-12-09/` e
`*_dp/outputs/travado-2026-12-09/`.

Teste local (CPU, ~1 min por estratégia), feito antes de subir:
`RETINA_MAX_IMAGES=30 RETINA_CROPS_PER_IMAGE=1 RETINA_FL_RODADAS=2`.
