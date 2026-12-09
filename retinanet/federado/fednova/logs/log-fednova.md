━━━ Pod: kvol-tb-retinanet-fednova-main-0 ━━━
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 22: PRECISION=0.7520, RECALL=0.9020, F1=0.8202, AP_TESE=0.8286, AP_VOC=0.8891, AP50=0.6272, F1_IOU50=0.6805, THRESHOLD=0.5000, PREDICTIONS=367.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8362
[RTN] fl/ckpt > sem melhora: AP atual=0.8891, melhor=0.8978 (rodada 18)
[RTN] fl/srv > rodada 22/30 concluida em 462s; loss_treino=0.7786, F1_val=0.8202, AP_VOC_val=0.8891
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.5979 (classification=0.2638, bbox_regression=0.3340), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6962, LOSS_CLASSIFICATION=0.3323, LOSS_BBOX_REGRESSION=0.3639, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 23 cliente 0: treino=47.9s (47.9s/epoca), VRAM pico=2546 MiB, RAM pico=4750 MiB, energia GPU=7327 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.8898 (classification=0.4948, bbox_regression=0.3950), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8225, LOSS_CLASSIFICATION=0.4566, LOSS_BBOX_REGRESSION=0.3659, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2585 MiB
[RTN] tracker > rodada 23 cliente 1: treino=42.3s (42.3s/epoca), VRAM pico=2585 MiB, RAM pico=4750 MiB, energia GPU=6469 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.7612 (classification=0.4028, bbox_regression=0.3583), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.7851 (classification=0.4019, bbox_regression=0.3832), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8470, LOSS_CLASSIFICATION=0.4634, LOSS_BBOX_REGRESSION=0.3836, BOXES=5755.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2631 MiB
[RTN] tracker > rodada 23 cliente 2: treino=83.9s (83.9s/epoca), VRAM pico=2631 MiB, RAM pico=4750 MiB, energia GPU=12803 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.7360 (classification=0.3889, bbox_regression=0.3471), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.4981 (classification=0.2559, bbox_regression=0.2421), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7049, LOSS_CLASSIFICATION=0.3799, LOSS_BBOX_REGRESSION=0.3249, BOXES=829.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2527 MiB
[RTN] tracker > rodada 23 cliente 3: treino=77.7s (77.7s/epoca), VRAM pico=2527 MiB, RAM pico=4750 MiB, energia GPU=11855 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.7012 (classification=0.3456, bbox_regression=0.3556), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.5994 (classification=0.2689, bbox_regression=0.3305), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6869, LOSS_CLASSIFICATION=0.3393, LOSS_BBOX_REGRESSION=0.3475, BOXES=3188.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2641 MiB
[RTN] tracker > rodada 23 cliente 4: treino=69.6s (69.6s/epoca), VRAM pico=2641 MiB, RAM pico=4750 MiB, energia GPU=10659 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 23 servidor: agregacao=106.50s, RAM pico=4750 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=33.49 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 23: PRECISION=0.7709, RECALL=0.9020, F1=0.8313, AP_TESE=0.8363, AP_VOC=0.8956, AP50=0.6209, F1_IOU50=0.6837, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8365
[RTN] fl/ckpt > sem melhora: AP atual=0.8956, melhor=0.8978 (rodada 18)
[RTN] fl/srv > rodada 23/30 concluida em 449s; loss_treino=0.7514, F1_val=0.8313, AP_VOC_val=0.8956
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.6443 (classification=0.2984, bbox_regression=0.3459), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7023, LOSS_CLASSIFICATION=0.3405, LOSS_BBOX_REGRESSION=0.3618, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 24 cliente 0: treino=45.5s (45.5s/epoca), VRAM pico=2546 MiB, RAM pico=4750 MiB, energia GPU=6969 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.7564 (classification=0.3954, bbox_regression=0.3610), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8139, LOSS_CLASSIFICATION=0.4494, LOSS_BBOX_REGRESSION=0.3645, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 24 cliente 1: treino=40.1s (40.1s/epoca), VRAM pico=2590 MiB, RAM pico=4750 MiB, energia GPU=6126 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.8757 (classification=0.4738, bbox_regression=0.4020), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.8639 (classification=0.4746, bbox_regression=0.3893), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.9364, LOSS_CLASSIFICATION=0.5581, LOSS_BBOX_REGRESSION=0.3783, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 24 cliente 2: treino=74.3s (74.3s/epoca), VRAM pico=2635 MiB, RAM pico=4750 MiB, energia GPU=11386 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=0.6413 (classification=0.3329, bbox_regression=0.3084), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.4999 (classification=0.2028, bbox_regression=0.2970), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6392, LOSS_CLASSIFICATION=0.3205, LOSS_BBOX_REGRESSION=0.3187, BOXES=814.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2518 MiB
[RTN] tracker > rodada 24 cliente 3: treino=69.8s (69.8s/epoca), VRAM pico=2518 MiB, RAM pico=4750 MiB, energia GPU=10684 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.7337 (classification=0.3682, bbox_regression=0.3655), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.6632 (classification=0.3229, bbox_regression=0.3403), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7361, LOSS_CLASSIFICATION=0.3965, LOSS_BBOX_REGRESSION=0.3396, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2644 MiB
[RTN] tracker > rodada 24 cliente 4: treino=68.1s (68.1s/epoca), VRAM pico=2644 MiB, RAM pico=4750 MiB, energia GPU=10403 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 24 servidor: agregacao=110.75s, RAM pico=4750 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=34.95 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 24: PRECISION=0.7688, RECALL=0.9020, F1=0.8301, AP_TESE=0.8351, AP_VOC=0.8963, AP50=0.6285, F1_IOU50=0.6857, THRESHOLD=0.5000, PREDICTIONS=359.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8301
[RTN] fl/ckpt > sem melhora: AP atual=0.8963, melhor=0.8978 (rodada 18)
[RTN] fl/srv > rodada 24/30 concluida em 431s; loss_treino=0.7691, F1_val=0.8301, AP_VOC_val=0.8963
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.7406 (classification=0.3746, bbox_regression=0.3661), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7029, LOSS_CLASSIFICATION=0.3404, LOSS_BBOX_REGRESSION=0.3625, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2545 MiB
[RTN] tracker > rodada 25 cliente 0: treino=45.8s (45.8s/epoca), VRAM pico=2545 MiB, RAM pico=4750 MiB, energia GPU=7002 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7520 (classification=0.4059, bbox_regression=0.3461), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8233, LOSS_CLASSIFICATION=0.4572, LOSS_BBOX_REGRESSION=0.3661, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 25 cliente 1: treino=39.2s (39.2s/epoca), VRAM pico=2586 MiB, RAM pico=4750 MiB, energia GPU=6014 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.9721 (classification=0.5906, bbox_regression=0.3815), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8047 (classification=0.4289, bbox_regression=0.3758), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8415, LOSS_CLASSIFICATION=0.4621, LOSS_BBOX_REGRESSION=0.3794, BOXES=5813.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 25 cliente 2: treino=74.8s (74.8s/epoca), VRAM pico=2636 MiB, RAM pico=4750 MiB, energia GPU=11474 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.6222 (classification=0.2842, bbox_regression=0.3380), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.7707 (classification=0.4926, bbox_regression=0.2781), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7597, LOSS_CLASSIFICATION=0.4321, LOSS_BBOX_REGRESSION=0.3276, BOXES=855.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2517 MiB
[RTN] tracker > rodada 25 cliente 3: treino=72.9s (72.9s/epoca), VRAM pico=2517 MiB, RAM pico=4750 MiB, energia GPU=11150 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.6782 (classification=0.3272, bbox_regression=0.3510), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.6767 (classification=0.3174, bbox_regression=0.3593), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7030, LOSS_CLASSIFICATION=0.3568, LOSS_BBOX_REGRESSION=0.3461, BOXES=3182.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 25 cliente 4: treino=65.5s (65.5s/epoca), VRAM pico=2639 MiB, RAM pico=4750 MiB, energia GPU=10038 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 25 servidor: agregacao=108.74s, RAM pico=4750 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=36.41 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 25: PRECISION=0.8065, RECALL=0.8856, F1=0.8442, AP_TESE=0.8248, AP_VOC=0.8964, AP50=0.6114, F1_IOU50=0.6822, THRESHOLD=0.5000, PREDICTIONS=336.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8442
[RTN] fl/ckpt > sem melhora: AP atual=0.8964, melhor=0.8978 (rodada 18)
[RTN] fl/srv > rodada 25/30 concluida em 429s; loss_treino=0.7678, F1_val=0.8442, AP_VOC_val=0.8964
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.7101 (classification=0.3656, bbox_regression=0.3446), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6988, LOSS_CLASSIFICATION=0.3377, LOSS_BBOX_REGRESSION=0.3610, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2547 MiB
[RTN] tracker > rodada 26 cliente 0: treino=45.6s (45.6s/epoca), VRAM pico=2547 MiB, RAM pico=4750 MiB, energia GPU=6979 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.8164 (classification=0.4596, bbox_regression=0.3568), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8130, LOSS_CLASSIFICATION=0.4471, LOSS_BBOX_REGRESSION=0.3659, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 26 cliente 1: treino=41.0s (41.0s/epoca), VRAM pico=2590 MiB, RAM pico=4750 MiB, energia GPU=6281 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.8705 (classification=0.4807, bbox_regression=0.3898), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.6993 (classification=0.3535, bbox_regression=0.3458), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8337, LOSS_CLASSIFICATION=0.4533, LOSS_BBOX_REGRESSION=0.3803, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 26 cliente 2: treino=75.7s (75.7s/epoca), VRAM pico=2635 MiB, RAM pico=4750 MiB, energia GPU=11606 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.6248 (classification=0.2572, bbox_regression=0.3677), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.5556 (classification=0.2498, bbox_regression=0.3057), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7510, LOSS_CLASSIFICATION=0.4345, LOSS_BBOX_REGRESSION=0.3165, BOXES=849.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2516 MiB
[RTN] tracker > rodada 26 cliente 3: treino=72.5s (72.5s/epoca), VRAM pico=2516 MiB, RAM pico=4750 MiB, energia GPU=11088 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.5952 (classification=0.2547, bbox_regression=0.3406), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.5883 (classification=0.2681, bbox_regression=0.3202), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6910, LOSS_CLASSIFICATION=0.3422, LOSS_BBOX_REGRESSION=0.3488, BOXES=3177.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 26 cliente 4: treino=67.1s (67.1s/epoca), VRAM pico=2643 MiB, RAM pico=4750 MiB, energia GPU=10261 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 26 servidor: agregacao=112.55s, RAM pico=4750 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=37.86 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 26: PRECISION=0.7616, RECALL=0.9085, F1=0.8286, AP_TESE=0.8402, AP_VOC=0.8973, AP50=0.6384, F1_IOU50=0.6855, THRESHOLD=0.5000, PREDICTIONS=365.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8354
[RTN] fl/ckpt > sem melhora: AP atual=0.8973, melhor=0.8978 (rodada 18)
[RTN] fl/srv > rodada 26/30 concluida em 435s; loss_treino=0.7590, F1_val=0.8286, AP_VOC_val=0.8973
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6615 (classification=0.3123, bbox_regression=0.3493), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6966, LOSS_CLASSIFICATION=0.3347, LOSS_BBOX_REGRESSION=0.3619, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 27 cliente 0: treino=41.7s (41.7s/epoca), VRAM pico=2546 MiB, RAM pico=4750 MiB, energia GPU=6414 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8271 (classification=0.4860, bbox_regression=0.3411), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8303, LOSS_CLASSIFICATION=0.4641, LOSS_BBOX_REGRESSION=0.3662, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 27 cliente 1: treino=39.4s (39.4s/epoca), VRAM pico=2586 MiB, RAM pico=4750 MiB, energia GPU=6052 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.8355 (classification=0.4655, bbox_regression=0.3701), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=0.7822 (classification=0.4211, bbox_regression=0.3611), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8314, LOSS_CLASSIFICATION=0.4543, LOSS_BBOX_REGRESSION=0.3771, BOXES=5783.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2631 MiB
[RTN] tracker > rodada 27 cliente 2: treino=73.2s (73.2s/epoca), VRAM pico=2631 MiB, RAM pico=4750 MiB, energia GPU=11241 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.5946 (classification=0.2801, bbox_regression=0.3145), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.8530 (classification=0.5286, bbox_regression=0.3244), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6608, LOSS_CLASSIFICATION=0.3269, LOSS_BBOX_REGRESSION=0.3339, BOXES=851.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2518 MiB
[RTN] tracker > rodada 27 cliente 3: treino=72.8s (72.8s/epoca), VRAM pico=2518 MiB, RAM pico=4750 MiB, energia GPU=11135 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.7217 (classification=0.3373, bbox_regression=0.3844), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.5817 (classification=0.2660, bbox_regression=0.3157), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7372, LOSS_CLASSIFICATION=0.3924, LOSS_BBOX_REGRESSION=0.3447, BOXES=3239.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 27 cliente 4: treino=65.6s (65.6s/epoca), VRAM pico=2638 MiB, RAM pico=4750 MiB, energia GPU=10046 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 27 servidor: agregacao=112.10s, RAM pico=4750 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=39.32 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 27: PRECISION=0.7768, RECALL=0.8987, F1=0.8333, AP_TESE=0.8308, AP_VOC=0.8967, AP50=0.6172, F1_IOU50=0.6848, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8346
[RTN] fl/ckpt > sem melhora: AP atual=0.8967, melhor=0.8978 (rodada 18)
[RTN] fl/srv > rodada 27/30 concluida em 427s; loss_treino=0.7494, F1_val=0.8333, AP_VOC_val=0.8967
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7291 (classification=0.3657, bbox_regression=0.3634), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7032, LOSS_CLASSIFICATION=0.3417, LOSS_BBOX_REGRESSION=0.3615, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2547 MiB
[RTN] tracker > rodada 28 cliente 0: treino=44.0s (44.0s/epoca), VRAM pico=2547 MiB, RAM pico=4694 MiB, energia GPU=6752 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.8620 (classification=0.5074, bbox_regression=0.3546), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8255, LOSS_CLASSIFICATION=0.4589, LOSS_BBOX_REGRESSION=0.3666, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 28 cliente 1: treino=38.0s (38.0s/epoca), VRAM pico=2586 MiB, RAM pico=4694 MiB, energia GPU=5831 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.8878 (classification=0.4938, bbox_regression=0.3940), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.7939 (classification=0.4214, bbox_regression=0.3725), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8505, LOSS_CLASSIFICATION=0.4687, LOSS_BBOX_REGRESSION=0.3818, BOXES=5754.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2633 MiB
[RTN] tracker > rodada 28 cliente 2: treino=75.6s (75.6s/epoca), VRAM pico=2633 MiB, RAM pico=4694 MiB, energia GPU=11579 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.8156 (classification=0.4459, bbox_regression=0.3697), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.6600 (classification=0.2811, bbox_regression=0.3789), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6709, LOSS_CLASSIFICATION=0.3521, LOSS_BBOX_REGRESSION=0.3188, BOXES=840.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 28 cliente 3: treino=73.3s (73.3s/epoca), VRAM pico=2520 MiB, RAM pico=4694 MiB, energia GPU=11200 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=0.7732 (classification=0.4000, bbox_regression=0.3733), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.6812 (classification=0.3273, bbox_regression=0.3539), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6809, LOSS_CLASSIFICATION=0.3281, LOSS_BBOX_REGRESSION=0.3528, BOXES=3225.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 28 cliente 4: treino=66.6s (66.6s/epoca), VRAM pico=2648 MiB, RAM pico=4694 MiB, energia GPU=10204 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 28 servidor: agregacao=114.38s, RAM pico=4731 MiB (+35; modelos em memoria=972 MiB), comunicacao acumulada=40.77 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 28: PRECISION=0.7794, RECALL=0.8889, F1=0.8305, AP_TESE=0.8244, AP_VOC=0.8944, AP50=0.6305, F1_IOU50=0.6870, THRESHOLD=0.5000, PREDICTIONS=349.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8310
[RTN] fl/ckpt > sem melhora: AP atual=0.8944, melhor=0.8978 (rodada 18)
[RTN] fl/srv > rodada 28/30 concluida em 434s; loss_treino=0.7444, F1_val=0.8305, AP_VOC_val=0.8944
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.6934 (classification=0.3402, bbox_regression=0.3532), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7019, LOSS_CLASSIFICATION=0.3395, LOSS_BBOX_REGRESSION=0.3623, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 29 cliente 0: treino=42.9s (42.9s/epoca), VRAM pico=2546 MiB, RAM pico=4731 MiB, energia GPU=6590 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=0.6918 (classification=0.3409, bbox_regression=0.3509), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8440, LOSS_CLASSIFICATION=0.4747, LOSS_BBOX_REGRESSION=0.3693, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2585 MiB
[RTN] tracker > rodada 29 cliente 1: treino=40.6s (40.6s/epoca), VRAM pico=2585 MiB, RAM pico=4731 MiB, energia GPU=6217 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.9090 (classification=0.5212, bbox_regression=0.3878), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.7053 (classification=0.3475, bbox_regression=0.3578), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8405, LOSS_CLASSIFICATION=0.4570, LOSS_BBOX_REGRESSION=0.3835, BOXES=5782.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 29 cliente 2: treino=78.7s (78.7s/epoca), VRAM pico=2637 MiB, RAM pico=4731 MiB, energia GPU=12029 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=1.2737 (classification=1.0714, bbox_regression=0.2023), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.5101 (classification=0.1839, bbox_regression=0.3262), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6363, LOSS_CLASSIFICATION=0.3135, LOSS_BBOX_REGRESSION=0.3228, BOXES=799.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 29 cliente 3: treino=74.5s (74.5s/epoca), VRAM pico=2521 MiB, RAM pico=4731 MiB, energia GPU=11386 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.6120 (classification=0.2771, bbox_regression=0.3349), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.7116 (classification=0.3528, bbox_regression=0.3588), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7358, LOSS_CLASSIFICATION=0.3869, LOSS_BBOX_REGRESSION=0.3489, BOXES=3218.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 29 cliente 4: treino=66.1s (66.1s/epoca), VRAM pico=2648 MiB, RAM pico=4733 MiB, energia GPU=10125 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 29 servidor: agregacao=108.90s, RAM pico=4759 MiB (+26; modelos em memoria=972 MiB), comunicacao acumulada=42.23 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 29: PRECISION=0.7731, RECALL=0.9020, F1=0.8326, AP_TESE=0.8344, AP_VOC=0.8968, AP50=0.6382, F1_IOU50=0.6908, THRESHOLD=0.5000, PREDICTIONS=357.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8326
[RTN] fl/ckpt > sem melhora: AP atual=0.8968, melhor=0.8978 (rodada 18)
[RTN] fl/srv > rodada 29/30 concluida em 432s; loss_treino=0.7482, F1_val=0.8326, AP_VOC_val=0.8968
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.6672 (classification=0.3091, bbox_regression=0.3581), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7097, LOSS_CLASSIFICATION=0.3483, LOSS_BBOX_REGRESSION=0.3614, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 30 cliente 0: treino=45.6s (45.6s/epoca), VRAM pico=2546 MiB, RAM pico=4759 MiB, energia GPU=6969 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.8495 (classification=0.4795, bbox_regression=0.3699), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8316, LOSS_CLASSIFICATION=0.4620, LOSS_BBOX_REGRESSION=0.3696, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 30 cliente 1: treino=41.5s (41.5s/epoca), VRAM pico=2586 MiB, RAM pico=4759 MiB, energia GPU=6343 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.9518 (classification=0.5500, bbox_regression=0.4018), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.8324 (classification=0.4360, bbox_regression=0.3964), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8308, LOSS_CLASSIFICATION=0.4488, LOSS_BBOX_REGRESSION=0.3820, BOXES=5816.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 30 cliente 2: treino=76.4s (76.4s/epoca), VRAM pico=2637 MiB, RAM pico=4759 MiB, energia GPU=11693 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.7200 (classification=0.4108, bbox_regression=0.3092), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.6474 (classification=0.3529, bbox_regression=0.2945), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6380, LOSS_CLASSIFICATION=0.3134, LOSS_BBOX_REGRESSION=0.3246, BOXES=870.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 30 cliente 3: treino=75.8s (75.8s/epoca), VRAM pico=2523 MiB, RAM pico=4759 MiB, energia GPU=11582 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.6091 (classification=0.2599, bbox_regression=0.3492), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.8204 (classification=0.4216, bbox_regression=0.3988), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7583, LOSS_CLASSIFICATION=0.4162, LOSS_BBOX_REGRESSION=0.3421, BOXES=3232.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 30 cliente 4: treino=64.2s (64.2s/epoca), VRAM pico=2648 MiB, RAM pico=4759 MiB, energia GPU=9854 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 30 servidor: agregacao=108.81s, RAM pico=4759 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=43.69 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 30: PRECISION=0.7611, RECALL=0.8954, F1=0.8228, AP_TESE=0.8271, AP_VOC=0.8989, AP50=0.6358, F1_IOU50=0.6817, THRESHOLD=0.5000, PREDICTIONS=360.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8341
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8978 -> 0.8989 na rodada 30; limiar escolhido=0.55
[RTN] fl/srv > rodada 30/30 concluida em 434s; loss_treino=0.7506, F1_val=0.8228, AP_VOC_val=0.8989
[RTN] OK: treino federado (fednova) | 13701.1s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 30 com limiar 0.55
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=41, acertos(IoU 0.1)=30
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=23, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=42, acertos(IoU 0.1)=34
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=18
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=28
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=16, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=25, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=57, acertos(IoU 0.1)=40
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 18/40: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=19, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste 19/40: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 20/40: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 21/40: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste 22/40: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 23/40: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste 24/40: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 25/40: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 26/40: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > teste 27/40: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=14, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=29, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=26, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=24, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8382, RECALL=0.8941, F1=0.8652, AP_TESE=0.8552, AP_VOC=0.9258, AP50=0.6788, F1_IOU50=0.7266, THRESHOLD=0.5000, PREDICTIONS=655.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.55 (escolhido na validacao): PRECISION=0.8530, RECALL=0.8599, F1=0.8564, AP_TESE=0.8266, AP_VOC=0.9258, AP50=0.6788, F1_IOU50=0.7315, THRESHOLD=0.5500, PREDICTIONS=619.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=109.492s +- 1.360s, RAM +74 MiB (modelos em memoria=972 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=208.198s +- 4.080s, RAM +192 MiB (modelos em memoria=1667 MiB)
[RTN] OK: escalabilidade da agregacao | 1048.4s
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.69 GB (download 21.84 + upload 21.84) |
[RTN] tracker > | treino local medio por cliente/rodada | 67.5 s |
[RTN] tracker > | tempo medio por epoca local | 67.4 s |
[RTN] tracker > | pico de VRAM num cliente | 2648 MiB |
[RTN] tracker > | pico de RAM (processo) | 4760 MiB |
[RTN] tracker > | energia da GPU nos clientes | 428.6 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 98.12 s |
[RTN] tracker > | pico de RAM na agregacao | +177 MiB medidos; 972 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 109.492, 10: 208.198 |
[RTN] tracker > | CodeCarbon (run inteiro) | 1.660 kWh, 0.183 kgCO2eq |
[RTN] rtn/run > execucao finalizada
    [volcanopy] Job finished.
