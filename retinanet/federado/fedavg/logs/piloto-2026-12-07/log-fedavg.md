━━━ Pod: kvol-tb-fedavg-main-0 ━━━
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 22: PRECISION=0.7534, RECALL=0.8987, F1=0.8197, AP_TESE=0.8212, AP_VOC=0.8881, AP50=0.6177, F1_IOU50=0.6766, THRESHOLD=0.5000, PREDICTIONS=365.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8312
[RTN] fl/ckpt > sem melhora: AP atual=0.8881, melhor=0.8889 (rodada 21)
[RTN] fl/srv > rodada 22/30 concluida em 353s; loss_treino=0.7810, F1_val=0.8197, AP_VOC_val=0.8881
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.6080 (classification=0.2712, bbox_regression=0.3368), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7143, LOSS_CLASSIFICATION=0.3470, LOSS_BBOX_REGRESSION=0.3673, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 23 cliente 0: treino=47.5s (47.5s/epoca), VRAM pico=2546 MiB, RAM pico=4575 MiB, energia GPU=7268 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.9179 (classification=0.5139, bbox_regression=0.4039), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8655, LOSS_CLASSIFICATION=0.4922, LOSS_BBOX_REGRESSION=0.3734, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2585 MiB
[RTN] tracker > rodada 23 cliente 1: treino=42.9s (42.9s/epoca), VRAM pico=2585 MiB, RAM pico=4575 MiB, energia GPU=6551 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.7589 (classification=0.4021, bbox_regression=0.3568), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.7695 (classification=0.3932, bbox_regression=0.3764), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8355, LOSS_CLASSIFICATION=0.4541, LOSS_BBOX_REGRESSION=0.3814, BOXES=5755.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2631 MiB
[RTN] tracker > rodada 23 cliente 2: treino=80.0s (80.0s/epoca), VRAM pico=2631 MiB, RAM pico=4575 MiB, energia GPU=12213 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.7332 (classification=0.3880, bbox_regression=0.3452), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.4540 (classification=0.2171, bbox_regression=0.2369), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6782, LOSS_CLASSIFICATION=0.3557, LOSS_BBOX_REGRESSION=0.3225, BOXES=829.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2527 MiB
[RTN] tracker > rodada 23 cliente 3: treino=77.2s (77.2s/epoca), VRAM pico=2527 MiB, RAM pico=4575 MiB, energia GPU=11749 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.6970 (classification=0.3394, bbox_regression=0.3575), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.6077 (classification=0.2753, bbox_regression=0.3324), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6901, LOSS_CLASSIFICATION=0.3427, LOSS_BBOX_REGRESSION=0.3474, BOXES=3188.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2641 MiB
[RTN] tracker > rodada 23 cliente 4: treino=72.5s (72.5s/epoca), VRAM pico=2641 MiB, RAM pico=4575 MiB, energia GPU=11079 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 23 servidor: agregacao=15.29s, RAM pico=4583 MiB (+9; modelos em memoria=972 MiB), comunicacao acumulada=33.49 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 23: PRECISION=0.7655, RECALL=0.8856, F1=0.8212, AP_TESE=0.8146, AP_VOC=0.8901, AP50=0.6277, F1_IOU50=0.6818, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8285
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8889 -> 0.8901 na rodada 23; limiar escolhido=0.60
[RTN] fl/srv > rodada 23/30 concluida em 351s; loss_treino=0.7515, F1_val=0.8212, AP_VOC_val=0.8901
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.6867 (classification=0.3337, bbox_regression=0.3530), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7226, LOSS_CLASSIFICATION=0.3569, LOSS_BBOX_REGRESSION=0.3657, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 24 cliente 0: treino=48.7s (48.7s/epoca), VRAM pico=2546 MiB, RAM pico=4585 MiB, energia GPU=7443 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.7919 (classification=0.4260, bbox_regression=0.3659), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8557, LOSS_CLASSIFICATION=0.4849, LOSS_BBOX_REGRESSION=0.3708, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 24 cliente 1: treino=46.5s (46.5s/epoca), VRAM pico=2590 MiB, RAM pico=4585 MiB, energia GPU=7078 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.8695 (classification=0.4686, bbox_regression=0.4009), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.8603 (classification=0.4691, bbox_regression=0.3912), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.9179, LOSS_CLASSIFICATION=0.5414, LOSS_BBOX_REGRESSION=0.3765, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 24 cliente 2: treino=83.4s (83.4s/epoca), VRAM pico=2635 MiB, RAM pico=4585 MiB, energia GPU=12717 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=0.6504 (classification=0.3454, bbox_regression=0.3051), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.4752 (classification=0.1838, bbox_regression=0.2914), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6267, LOSS_CLASSIFICATION=0.3096, LOSS_BBOX_REGRESSION=0.3171, BOXES=814.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2518 MiB
[RTN] tracker > rodada 24 cliente 3: treino=77.9s (77.9s/epoca), VRAM pico=2518 MiB, RAM pico=4585 MiB, energia GPU=11881 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.7271 (classification=0.3660, bbox_regression=0.3611), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.6557 (classification=0.3160, bbox_regression=0.3397), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7291, LOSS_CLASSIFICATION=0.3896, LOSS_BBOX_REGRESSION=0.3394, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2644 MiB
[RTN] tracker > rodada 24 cliente 4: treino=73.6s (73.6s/epoca), VRAM pico=2644 MiB, RAM pico=4585 MiB, energia GPU=11252 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 24 servidor: agregacao=15.42s, RAM pico=4585 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=34.95 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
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
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 24: PRECISION=0.7647, RECALL=0.8922, F1=0.8235, AP_TESE=0.8185, AP_VOC=0.8924, AP50=0.6435, F1_IOU50=0.6938, THRESHOLD=0.5000, PREDICTIONS=357.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8264
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8901 -> 0.8924 na rodada 24; limiar escolhido=0.60
[RTN] fl/srv > rodada 24/30 concluida em 362s; loss_treino=0.7686, F1_val=0.8235, AP_VOC_val=0.8924
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.7557 (classification=0.3896, bbox_regression=0.3661), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7228, LOSS_CLASSIFICATION=0.3573, LOSS_BBOX_REGRESSION=0.3655, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2545 MiB
[RTN] tracker > rodada 25 cliente 0: treino=48.4s (48.4s/epoca), VRAM pico=2545 MiB, RAM pico=4585 MiB, energia GPU=7405 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7739 (classification=0.4218, bbox_regression=0.3521), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8685, LOSS_CLASSIFICATION=0.4955, LOSS_BBOX_REGRESSION=0.3730, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 25 cliente 1: treino=42.6s (42.6s/epoca), VRAM pico=2586 MiB, RAM pico=4585 MiB, energia GPU=6486 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.9286 (classification=0.5478, bbox_regression=0.3808), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8154 (classification=0.4388, bbox_regression=0.3766), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8290, LOSS_CLASSIFICATION=0.4518, LOSS_BBOX_REGRESSION=0.3772, BOXES=5813.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 25 cliente 2: treino=81.9s (81.9s/epoca), VRAM pico=2636 MiB, RAM pico=4585 MiB, energia GPU=12487 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.5891 (classification=0.2562, bbox_regression=0.3330), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.6153 (classification=0.3425, bbox_regression=0.2728), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7341, LOSS_CLASSIFICATION=0.4091, LOSS_BBOX_REGRESSION=0.3250, BOXES=855.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2517 MiB
[RTN] tracker > rodada 25 cliente 3: treino=75.1s (75.1s/epoca), VRAM pico=2517 MiB, RAM pico=4585 MiB, energia GPU=11461 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.6634 (classification=0.3128, bbox_regression=0.3506), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.6786 (classification=0.3206, bbox_regression=0.3581), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7038, LOSS_CLASSIFICATION=0.3589, LOSS_BBOX_REGRESSION=0.3449, BOXES=3182.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 25 cliente 4: treino=74.4s (74.3s/epoca), VRAM pico=2639 MiB, RAM pico=4585 MiB, energia GPU=11341 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 25 servidor: agregacao=15.51s, RAM pico=4592 MiB (+7; modelos em memoria=972 MiB), comunicacao acumulada=36.41 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 25: PRECISION=0.8000, RECALL=0.8758, F1=0.8362, AP_TESE=0.8114, AP_VOC=0.8920, AP50=0.6342, F1_IOU50=0.6927, THRESHOLD=0.5000, PREDICTIONS=335.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8362
[RTN] fl/ckpt > sem melhora: AP atual=0.8920, melhor=0.8924 (rodada 24)
[RTN] fl/srv > rodada 25/30 concluida em 353s; loss_treino=0.7679, F1_val=0.8362, AP_VOC_val=0.8920
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.7405 (classification=0.3893, bbox_regression=0.3513), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7202, LOSS_CLASSIFICATION=0.3553, LOSS_BBOX_REGRESSION=0.3649, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2547 MiB
[RTN] tracker > rodada 26 cliente 0: treino=48.0s (48.0s/epoca), VRAM pico=2547 MiB, RAM pico=4592 MiB, energia GPU=7322 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.8456 (classification=0.4839, bbox_regression=0.3617), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8567, LOSS_CLASSIFICATION=0.4832, LOSS_BBOX_REGRESSION=0.3734, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 26 cliente 1: treino=43.7s (43.7s/epoca), VRAM pico=2590 MiB, RAM pico=4592 MiB, energia GPU=6674 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.8591 (classification=0.4701, bbox_regression=0.3890), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.6919 (classification=0.3456, bbox_regression=0.3463), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8278, LOSS_CLASSIFICATION=0.4496, LOSS_BBOX_REGRESSION=0.3783, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 26 cliente 2: treino=80.5s (80.5s/epoca), VRAM pico=2635 MiB, RAM pico=4592 MiB, energia GPU=12303 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.6319 (classification=0.2691, bbox_regression=0.3628), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.5452 (classification=0.2419, bbox_regression=0.3033), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7249, LOSS_CLASSIFICATION=0.4110, LOSS_BBOX_REGRESSION=0.3138, BOXES=849.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2516 MiB
[RTN] tracker > rodada 26 cliente 3: treino=77.1s (77.0s/epoca), VRAM pico=2516 MiB, RAM pico=4592 MiB, energia GPU=11768 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.5737 (classification=0.2399, bbox_regression=0.3338), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.5778 (classification=0.2563, bbox_regression=0.3215), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6832, LOSS_CLASSIFICATION=0.3352, LOSS_BBOX_REGRESSION=0.3481, BOXES=3177.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 26 cliente 4: treino=73.7s (73.7s/epoca), VRAM pico=2643 MiB, RAM pico=4592 MiB, energia GPU=11242 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 26 servidor: agregacao=16.29s, RAM pico=4592 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=37.86 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 26: PRECISION=0.7583, RECALL=0.8922, F1=0.8198, AP_TESE=0.8217, AP_VOC=0.8929, AP50=0.6503, F1_IOU50=0.6937, THRESHOLD=0.5000, PREDICTIONS=360.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8288
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8924 -> 0.8929 na rodada 26; limiar escolhido=0.60
[RTN] fl/srv > rodada 26/30 concluida em 356s; loss_treino=0.7588, F1_val=0.8198, AP_VOC_val=0.8929
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6871 (classification=0.3326, bbox_regression=0.3544), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7202, LOSS_CLASSIFICATION=0.3545, LOSS_BBOX_REGRESSION=0.3657, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 27 cliente 0: treino=49.8s (49.8s/epoca), VRAM pico=2546 MiB, RAM pico=4592 MiB, energia GPU=7591 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8470 (classification=0.4980, bbox_regression=0.3489), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8760, LOSS_CLASSIFICATION=0.5028, LOSS_BBOX_REGRESSION=0.3732, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 27 cliente 1: treino=44.4s (44.4s/epoca), VRAM pico=2586 MiB, RAM pico=4592 MiB, energia GPU=6784 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.8395 (classification=0.4671, bbox_regression=0.3725), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=0.7645 (classification=0.4035, bbox_regression=0.3609), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8192, LOSS_CLASSIFICATION=0.4437, LOSS_BBOX_REGRESSION=0.3754, BOXES=5783.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2631 MiB
[RTN] tracker > rodada 27 cliente 2: treino=81.0s (81.0s/epoca), VRAM pico=2631 MiB, RAM pico=4592 MiB, energia GPU=12357 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.5924 (classification=0.2764, bbox_regression=0.3160), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.8346 (classification=0.5166, bbox_regression=0.3181), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6473, LOSS_CLASSIFICATION=0.3159, LOSS_BBOX_REGRESSION=0.3314, BOXES=851.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2518 MiB
[RTN] tracker > rodada 27 cliente 3: treino=75.2s (75.2s/epoca), VRAM pico=2518 MiB, RAM pico=4592 MiB, energia GPU=11469 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.7264 (classification=0.3405, bbox_regression=0.3858), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.5767 (classification=0.2617, bbox_regression=0.3150), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7258, LOSS_CLASSIFICATION=0.3810, LOSS_BBOX_REGRESSION=0.3448, BOXES=3239.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 27 cliente 4: treino=71.5s (71.5s/epoca), VRAM pico=2638 MiB, RAM pico=4592 MiB, energia GPU=10920 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 27 servidor: agregacao=17.53s, RAM pico=4592 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=39.32 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 27: PRECISION=0.7699, RECALL=0.8856, F1=0.8237, AP_TESE=0.8147, AP_VOC=0.8871, AP50=0.6370, F1_IOU50=0.6900, THRESHOLD=0.5000, PREDICTIONS=352.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8289
[RTN] fl/ckpt > sem melhora: AP atual=0.8871, melhor=0.8929 (rodada 26)
[RTN] fl/srv > rodada 27/30 concluida em 355s; loss_treino=0.7503, F1_val=0.8237, AP_VOC_val=0.8871
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7468 (classification=0.3796, bbox_regression=0.3672), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7279, LOSS_CLASSIFICATION=0.3622, LOSS_BBOX_REGRESSION=0.3657, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2547 MiB
[RTN] tracker > rodada 28 cliente 0: treino=49.0s (49.0s/epoca), VRAM pico=2547 MiB, RAM pico=4592 MiB, energia GPU=7474 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.9625 (classification=0.5970, bbox_regression=0.3655), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8735, LOSS_CLASSIFICATION=0.4997, LOSS_BBOX_REGRESSION=0.3739, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 28 cliente 1: treino=43.6s (43.6s/epoca), VRAM pico=2586 MiB, RAM pico=4592 MiB, energia GPU=6666 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.8719 (classification=0.4822, bbox_regression=0.3897), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.7853 (classification=0.4137, bbox_regression=0.3716), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8397, LOSS_CLASSIFICATION=0.4604, LOSS_BBOX_REGRESSION=0.3792, BOXES=5754.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2633 MiB
[RTN] tracker > rodada 28 cliente 2: treino=83.6s (83.6s/epoca), VRAM pico=2633 MiB, RAM pico=4592 MiB, energia GPU=12757 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.7954 (classification=0.4311, bbox_regression=0.3643), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.6556 (classification=0.2820, bbox_regression=0.3736), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6581, LOSS_CLASSIFICATION=0.3416, LOSS_BBOX_REGRESSION=0.3165, BOXES=840.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 28 cliente 3: treino=78.3s (78.3s/epoca), VRAM pico=2520 MiB, RAM pico=4592 MiB, energia GPU=11932 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=0.7681 (classification=0.3943, bbox_regression=0.3738), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.6710 (classification=0.3178, bbox_regression=0.3532), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6801, LOSS_CLASSIFICATION=0.3277, LOSS_BBOX_REGRESSION=0.3524, BOXES=3225.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 28 cliente 4: treino=73.7s (73.7s/epoca), VRAM pico=2648 MiB, RAM pico=4592 MiB, energia GPU=11242 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 28 servidor: agregacao=17.78s, RAM pico=4592 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=40.77 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 28: PRECISION=0.7672, RECALL=0.8725, F1=0.8165, AP_TESE=0.8036, AP_VOC=0.8893, AP50=0.6315, F1_IOU50=0.6850, THRESHOLD=0.5000, PREDICTIONS=348.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8252
[RTN] fl/ckpt > sem melhora: AP atual=0.8893, melhor=0.8929 (rodada 26)
[RTN] fl/srv > rodada 28/30 concluida em 362s; loss_treino=0.7487, F1_val=0.8165, AP_VOC_val=0.8893
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.7120 (classification=0.3506, bbox_regression=0.3614), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7257, LOSS_CLASSIFICATION=0.3588, LOSS_BBOX_REGRESSION=0.3668, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 29 cliente 0: treino=49.6s (49.6s/epoca), VRAM pico=2546 MiB, RAM pico=4592 MiB, energia GPU=7555 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=0.7107 (classification=0.3532, bbox_regression=0.3574), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8971, LOSS_CLASSIFICATION=0.5197, LOSS_BBOX_REGRESSION=0.3773, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2585 MiB
[RTN] tracker > rodada 29 cliente 1: treino=43.2s (43.2s/epoca), VRAM pico=2585 MiB, RAM pico=4592 MiB, energia GPU=6587 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.8838 (classification=0.4972, bbox_regression=0.3866), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.6847 (classification=0.3311, bbox_regression=0.3536), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8288, LOSS_CLASSIFICATION=0.4476, LOSS_BBOX_REGRESSION=0.3812, BOXES=5782.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 29 cliente 2: treino=80.4s (80.4s/epoca), VRAM pico=2637 MiB, RAM pico=4592 MiB, energia GPU=12269 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=1.3615 (classification=1.1646, bbox_regression=0.1969), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.4939 (classification=0.1741, bbox_regression=0.3199), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6269, LOSS_CLASSIFICATION=0.3060, LOSS_BBOX_REGRESSION=0.3209, BOXES=799.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 29 cliente 3: treino=76.1s (76.1s/epoca), VRAM pico=2521 MiB, RAM pico=4592 MiB, energia GPU=11594 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.6103 (classification=0.2769, bbox_regression=0.3334), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.7005 (classification=0.3483, bbox_regression=0.3522), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7276, LOSS_CLASSIFICATION=0.3793, LOSS_BBOX_REGRESSION=0.3484, BOXES=3218.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 29 cliente 4: treino=70.9s (70.9s/epoca), VRAM pico=2648 MiB, RAM pico=4592 MiB, energia GPU=10832 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 29 servidor: agregacao=16.63s, RAM pico=4592 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=42.23 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 29: PRECISION=0.7614, RECALL=0.8758, F1=0.8146, AP_TESE=0.8017, AP_VOC=0.8893, AP50=0.6302, F1_IOU50=0.6809, THRESHOLD=0.5000, PREDICTIONS=352.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8245
[RTN] fl/ckpt > sem melhora: AP atual=0.8893, melhor=0.8929 (rodada 26)
[RTN] fl/srv > rodada 29/30 concluida em 353s; loss_treino=0.7520, F1_val=0.8146, AP_VOC_val=0.8893
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.6811 (classification=0.3172, bbox_regression=0.3639), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7322, LOSS_CLASSIFICATION=0.3666, LOSS_BBOX_REGRESSION=0.3656, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 30 cliente 0: treino=47.4s (47.4s/epoca), VRAM pico=2546 MiB, RAM pico=4592 MiB, energia GPU=7227 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9058 (classification=0.5277, bbox_regression=0.3781), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8793, LOSS_CLASSIFICATION=0.5030, LOSS_BBOX_REGRESSION=0.3763, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 30 cliente 1: treino=42.4s (42.4s/epoca), VRAM pico=2586 MiB, RAM pico=4592 MiB, energia GPU=6480 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.9299 (classification=0.5319, bbox_regression=0.3979), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.8416 (classification=0.4466, bbox_regression=0.3950), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8183, LOSS_CLASSIFICATION=0.4390, LOSS_BBOX_REGRESSION=0.3793, BOXES=5816.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 30 cliente 2: treino=80.6s (80.4s/epoca), VRAM pico=2637 MiB, RAM pico=4592 MiB, energia GPU=12302 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.6981 (classification=0.3965, bbox_regression=0.3016), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.6060 (classification=0.3212, bbox_regression=0.2848), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6157, LOSS_CLASSIFICATION=0.2933, LOSS_BBOX_REGRESSION=0.3224, BOXES=870.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 30 cliente 3: treino=76.0s (76.0s/epoca), VRAM pico=2523 MiB, RAM pico=4592 MiB, energia GPU=11589 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.5933 (classification=0.2468, bbox_regression=0.3465), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.8165 (classification=0.4183, bbox_regression=0.3983), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7590, LOSS_CLASSIFICATION=0.4174, LOSS_BBOX_REGRESSION=0.3416, BOXES=3232.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 30 cliente 4: treino=74.5s (74.5s/epoca), VRAM pico=2648 MiB, RAM pico=4592 MiB, energia GPU=11359 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 30 servidor: agregacao=15.99s, RAM pico=4592 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=43.69 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 30: PRECISION=0.7657, RECALL=0.8758, F1=0.8171, AP_TESE=0.8054, AP_VOC=0.8888, AP50=0.6386, F1_IOU50=0.6860, THRESHOLD=0.5000, PREDICTIONS=350.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8224
[RTN] fl/ckpt > sem melhora: AP atual=0.8888, melhor=0.8929 (rodada 26)
[RTN] fl/srv > rodada 30/30 concluida em 353s; loss_treino=0.7523, F1_val=0.8171, AP_VOC_val=0.8888
[RTN] OK: treino federado (fedavg) | 10949.8s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 26 com limiar 0.60
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=48, acertos(IoU 0.1)=34
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=22, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=52, acertos(IoU 0.1)=40
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=28
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=17, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=26, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=58, acertos(IoU 0.1)=40
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 18/40: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=18, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste 19/40: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 20/40: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 21/40: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste 22/40: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 23/40: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste 24/40: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 25/40: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 26/40: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 27/40: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=15, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=30, acertos(IoU 0.1)=24
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=28, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=27, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8321, RECALL=0.9202, F1=0.8739, AP_TESE=0.8757, AP_VOC=0.9277, AP50=0.7020, F1_IOU50=0.7425, THRESHOLD=0.5000, PREDICTIONS=679.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.60 (escolhido na validacao): PRECISION=0.8677, RECALL=0.8436, F1=0.8555, AP_TESE=0.8108, AP_VOC=0.9277, AP50=0.7020, F1_IOU50=0.7382, THRESHOLD=0.6000, PREDICTIONS=597.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=14.312s +- 1.460s, RAM +0 MiB (modelos em memoria=972 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=31.686s +- 3.686s, RAM +138 MiB (modelos em memoria=1667 MiB)
[RTN] OK: escalabilidade da agregacao | 185.9s
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.69 GB (download 21.84 + upload 21.84) |
[RTN] tracker > | treino local medio por cliente/rodada | 66.1 s |
[RTN] tracker > | tempo medio por epoca local | 66.0 s |
[RTN] tracker > | pico de VRAM num cliente | 2648 MiB |
[RTN] tracker > | pico de RAM (processo) | 4610 MiB |
[RTN] tracker > | energia da GPU nos clientes | 419.3 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 18.02 s |
[RTN] tracker > | pico de RAM na agregacao | +136 MiB medidos; 972 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 14.312, 10: 31.686 |
[RTN] tracker > | CodeCarbon (run inteiro) | 1.247 kWh, 0.137 kgCO2eq |
[RTN] rtn/run > execucao finalizada
[volcanopy] Job finished.
