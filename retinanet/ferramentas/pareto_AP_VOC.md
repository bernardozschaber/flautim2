| Experimento | Modelo | Estrategia | Param. (M) | MB/envio | Comunic. (GB) | Treino (h) | Epoca local (s) | VRAM pico (MiB) | Energia GPU (Wh) | Agreg. N=5 (s) | Agreg. N=10 (s) | F1 | AP_TESE | AP_VOC | AP50 | Pareto |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| optunaFocalF1 | RetinaNet R50-FPN v2 | centralizado | - | - | 0.00 | - | - | - | - | - | - | 0.8629 | 0.8427 | 0.9369 | 0.7439 |  |
| retinanet-federado-fedbn | RetinaNet R50-FPN v2 | fedbn | 36.4 | 145.2 | 43.56 | 2.80 | 67 | 2648 | 425.9 | 9.399 | 18.849 | 0.8618 | 0.8624 | 0.9242 | 0.7040 | sim |
| retinanet-federado-fedavg | RetinaNet R50-FPN v2 | fedavg | 36.4 | 145.6 | 43.69 | 2.75 | 66 | 2648 | 419.3 | 14.312 | 31.686 | 0.8739 | 0.8757 | 0.9277 | 0.7020 | sim |
| retinanet-federado-fedprox | RetinaNet R50-FPN v2 | fedprox | 36.4 | 145.6 | 43.69 | 2.89 | 69 | 2828 | 441.8 | 25.828 | 49.734 | 0.8681 | 0.8617 | 0.9242 | 0.6851 |  |
| retinanet-federado-fednova | RetinaNet R50-FPN v2 | fednova | 36.4 | 145.6 | 43.69 | 2.81 | 67 | 2648 | 428.6 | 109.492 | 208.198 | 0.8652 | 0.8552 | 0.9258 | 0.6788 |  |

Fronteira de Pareto: AP_VOC no teste x comunicacao total (download + upload, fp32).
