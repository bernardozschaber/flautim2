━━━ Pod: kvol-tb-retinanet-fedprox-main-0 ━━━
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 22: PRECISION=0.7582, RECALL=0.9020, F1=0.8239, AP_TESE=0.8266, AP_VOC=0.8906, AP50=0.6173, F1_IOU50=0.6806, THRESHOLD=0.5000, PREDICTIONS=364.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8308
[RTN] fl/ckpt > sem melhora: AP atual=0.8906, melhor=0.8928 (rodada 20)
[RTN] fl/srv > rodada 22/30 concluida em 371s; loss_treino=0.7786, F1_val=0.8239, AP_VOC_val=0.8906
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.6142 (classification=0.2756, bbox_regression=0.3386), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7163, LOSS_CLASSIFICATION=0.3486, LOSS_BBOX_REGRESSION=0.3678, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=586 MiB, pico=2822 MiB
[RTN] tracker > rodada 23 cliente 0: treino=52.4s (52.4s/epoca), VRAM pico=2822 MiB, RAM pico=4541 MiB, energia GPU=7997 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.9226 (classification=0.5229, bbox_regression=0.3997), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8641, LOSS_CLASSIFICATION=0.4906, LOSS_BBOX_REGRESSION=0.3734, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=588 MiB, pico=2824 MiB
[RTN] tracker > rodada 23 cliente 1: treino=44.6s (44.6s/epoca), VRAM pico=2824 MiB, RAM pico=4541 MiB, energia GPU=6818 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.7673 (classification=0.4079, bbox_regression=0.3594), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.7739 (classification=0.3970, bbox_regression=0.3768), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8352, LOSS_CLASSIFICATION=0.4535, LOSS_BBOX_REGRESSION=0.3817, BOXES=5755.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=588 MiB, pico=2827 MiB
[RTN] tracker > rodada 23 cliente 2: treino=86.7s (86.7s/epoca), VRAM pico=2827 MiB, RAM pico=4541 MiB, energia GPU=13251 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.7275 (classification=0.3848, bbox_regression=0.3427), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.4658 (classification=0.2293, bbox_regression=0.2364), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6916, LOSS_CLASSIFICATION=0.3680, LOSS_BBOX_REGRESSION=0.3235, BOXES=829.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=589 MiB, pico=2826 MiB
[RTN] tracker > rodada 23 cliente 3: treino=75.3s (75.3s/epoca), VRAM pico=2826 MiB, RAM pico=4541 MiB, energia GPU=11519 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.6992 (classification=0.3419, bbox_regression=0.3572), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.6073 (classification=0.2729, bbox_regression=0.3343), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6914, LOSS_CLASSIFICATION=0.3437, LOSS_BBOX_REGRESSION=0.3477, BOXES=3188.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=591 MiB, pico=2828 MiB
[RTN] tracker > rodada 23 cliente 4: treino=74.7s (74.7s/epoca), VRAM pico=2828 MiB, RAM pico=4541 MiB, energia GPU=11422 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 23 servidor: agregacao=25.35s, RAM pico=4541 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=33.49 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 23: PRECISION=0.7493, RECALL=0.8889, F1=0.8132, AP_TESE=0.8289, AP_VOC=0.8967, AP50=0.6463, F1_IOU50=0.6876, THRESHOLD=0.5000, PREDICTIONS=363.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8336
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8928 -> 0.8967 na rodada 23; limiar escolhido=0.65
[RTN] fl/srv > rodada 23/30 concluida em 379s; loss_treino=0.7550, F1_val=0.8132, AP_VOC_val=0.8967
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.6720 (classification=0.3207, bbox_regression=0.3513), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7185, LOSS_CLASSIFICATION=0.3531, LOSS_BBOX_REGRESSION=0.3655, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=589 MiB, pico=2824 MiB
[RTN] tracker > rodada 24 cliente 0: treino=49.8s (49.8s/epoca), VRAM pico=2824 MiB, RAM pico=4541 MiB, energia GPU=7615 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.7899 (classification=0.4228, bbox_regression=0.3671), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8566, LOSS_CLASSIFICATION=0.4851, LOSS_BBOX_REGRESSION=0.3715, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=585 MiB, pico=2822 MiB
[RTN] tracker > rodada 24 cliente 1: treino=47.5s (47.5s/epoca), VRAM pico=2822 MiB, RAM pico=4541 MiB, energia GPU=7251 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.8624 (classification=0.4627, bbox_regression=0.3997), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.8609 (classification=0.4708, bbox_regression=0.3901), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.9291, LOSS_CLASSIFICATION=0.5520, LOSS_BBOX_REGRESSION=0.3771, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=589 MiB, pico=2823 MiB
[RTN] tracker > rodada 24 cliente 2: treino=83.3s (83.3s/epoca), VRAM pico=2823 MiB, RAM pico=4541 MiB, energia GPU=12736 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=0.6277 (classification=0.3167, bbox_regression=0.3109), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.4938 (classification=0.1999, bbox_regression=0.2938), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6277, LOSS_CLASSIFICATION=0.3108, LOSS_BBOX_REGRESSION=0.3168, BOXES=814.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=591 MiB, pico=2825 MiB
[RTN] tracker > rodada 24 cliente 3: treino=78.5s (78.5s/epoca), VRAM pico=2825 MiB, RAM pico=4541 MiB, energia GPU=11987 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.7372 (classification=0.3713, bbox_regression=0.3659), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.6633 (classification=0.3230, bbox_regression=0.3403), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7258, LOSS_CLASSIFICATION=0.3856, LOSS_BBOX_REGRESSION=0.3401, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=587 MiB, pico=2823 MiB
[RTN] tracker > rodada 24 cliente 4: treino=74.9s (74.9s/epoca), VRAM pico=2823 MiB, RAM pico=4541 MiB, energia GPU=11450 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 24 servidor: agregacao=26.45s, RAM pico=4541 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=34.95 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 24: PRECISION=0.7669, RECALL=0.8922, F1=0.8248, AP_TESE=0.8314, AP_VOC=0.8948, AP50=0.6318, F1_IOU50=0.6858, THRESHOLD=0.5000, PREDICTIONS=356.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8325
[RTN] fl/ckpt > sem melhora: AP atual=0.8948, melhor=0.8967 (rodada 23)
[RTN] fl/srv > rodada 24/30 concluida em 380s; loss_treino=0.7705, F1_val=0.8248, AP_VOC_val=0.8948
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.7500 (classification=0.3836, bbox_regression=0.3664), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7203, LOSS_CLASSIFICATION=0.3545, LOSS_BBOX_REGRESSION=0.3658, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=589 MiB, pico=2824 MiB
[RTN] tracker > rodada 25 cliente 0: treino=51.6s (51.6s/epoca), VRAM pico=2824 MiB, RAM pico=4541 MiB, energia GPU=7877 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7654 (classification=0.4190, bbox_regression=0.3464), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8678, LOSS_CLASSIFICATION=0.4940, LOSS_BBOX_REGRESSION=0.3738, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=588 MiB, pico=2822 MiB
[RTN] tracker > rodada 25 cliente 1: treino=46.4s (46.4s/epoca), VRAM pico=2822 MiB, RAM pico=4541 MiB, energia GPU=7090 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.9550 (classification=0.5747, bbox_regression=0.3804), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8063 (classification=0.4286, bbox_regression=0.3777), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8340, LOSS_CLASSIFICATION=0.4568, LOSS_BBOX_REGRESSION=0.3772, BOXES=5813.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=585 MiB, pico=2822 MiB
[RTN] tracker > rodada 25 cliente 2: treino=83.9s (83.9s/epoca), VRAM pico=2822 MiB, RAM pico=4541 MiB, energia GPU=12820 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.5869 (classification=0.2528, bbox_regression=0.3341), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.6358 (classification=0.3658, bbox_regression=0.2700), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7489, LOSS_CLASSIFICATION=0.4232, LOSS_BBOX_REGRESSION=0.3257, BOXES=855.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=588 MiB, pico=2826 MiB
[RTN] tracker > rodada 25 cliente 3: treino=80.4s (80.4s/epoca), VRAM pico=2826 MiB, RAM pico=4541 MiB, energia GPU=12276 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.6621 (classification=0.3120, bbox_regression=0.3500), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.6724 (classification=0.3162, bbox_regression=0.3561), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7088, LOSS_CLASSIFICATION=0.3633, LOSS_BBOX_REGRESSION=0.3455, BOXES=3182.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=587 MiB, pico=2825 MiB
[RTN] tracker > rodada 25 cliente 4: treino=73.2s (73.2s/epoca), VRAM pico=2825 MiB, RAM pico=4541 MiB, energia GPU=11190 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 25 servidor: agregacao=29.26s, RAM pico=4557 MiB (+16; modelos em memoria=972 MiB), comunicacao acumulada=36.41 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 25: PRECISION=0.7836, RECALL=0.8758, F1=0.8272, AP_TESE=0.8153, AP_VOC=0.8974, AP50=0.6399, F1_IOU50=0.6914, THRESHOLD=0.5000, PREDICTIONS=342.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8315
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8967 -> 0.8974 na rodada 25; limiar escolhido=0.55
[RTN] fl/srv > rodada 25/30 concluida em 385s; loss_treino=0.7733, F1_val=0.8272, AP_VOC_val=0.8974
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.7495 (classification=0.3991, bbox_regression=0.3504), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7201, LOSS_CLASSIFICATION=0.3552, LOSS_BBOX_REGRESSION=0.3649, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=587 MiB, pico=2824 MiB
[RTN] tracker > rodada 26 cliente 0: treino=51.0s (51.0s/epoca), VRAM pico=2824 MiB, RAM pico=4557 MiB, energia GPU=7793 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.8561 (classification=0.4900, bbox_regression=0.3661), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8567, LOSS_CLASSIFICATION=0.4826, LOSS_BBOX_REGRESSION=0.3741, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=585 MiB, pico=2823 MiB
[RTN] tracker > rodada 26 cliente 1: treino=45.5s (45.5s/epoca), VRAM pico=2823 MiB, RAM pico=4557 MiB, energia GPU=6963 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.8734 (classification=0.4824, bbox_regression=0.3910), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.6956 (classification=0.3495, bbox_regression=0.3461), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8236, LOSS_CLASSIFICATION=0.4442, LOSS_BBOX_REGRESSION=0.3794, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=588 MiB, pico=2824 MiB
[RTN] tracker > rodada 26 cliente 2: treino=83.6s (83.6s/epoca), VRAM pico=2824 MiB, RAM pico=4557 MiB, energia GPU=12795 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.6256 (classification=0.2630, bbox_regression=0.3626), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.5585 (classification=0.2567, bbox_regression=0.3018), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7391, LOSS_CLASSIFICATION=0.4249, LOSS_BBOX_REGRESSION=0.3143, BOXES=849.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=589 MiB, pico=2826 MiB
[RTN] tracker > rodada 26 cliente 3: treino=79.6s (79.6s/epoca), VRAM pico=2826 MiB, RAM pico=4557 MiB, energia GPU=12147 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.5789 (classification=0.2450, bbox_regression=0.3339), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.5843 (classification=0.2614, bbox_regression=0.3228), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6810, LOSS_CLASSIFICATION=0.3326, LOSS_BBOX_REGRESSION=0.3485, BOXES=3177.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=590 MiB, pico=2823 MiB
[RTN] tracker > rodada 26 cliente 4: treino=76.7s (76.7s/epoca), VRAM pico=2823 MiB, RAM pico=4557 MiB, energia GPU=11717 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 26 servidor: agregacao=25.98s, RAM pico=4557 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=37.86 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 26: PRECISION=0.7562, RECALL=0.8922, F1=0.8186, AP_TESE=0.8301, AP_VOC=0.8935, AP50=0.6595, F1_IOU50=0.6957, THRESHOLD=0.5000, PREDICTIONS=361.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8317
[RTN] fl/ckpt > sem melhora: AP atual=0.8935, melhor=0.8974 (rodada 25)
[RTN] fl/srv > rodada 26/30 concluida em 382s; loss_treino=0.7606, F1_val=0.8186, AP_VOC_val=0.8935
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6894 (classification=0.3312, bbox_regression=0.3582), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7179, LOSS_CLASSIFICATION=0.3523, LOSS_BBOX_REGRESSION=0.3655, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=588 MiB, pico=2824 MiB
[RTN] tracker > rodada 27 cliente 0: treino=49.4s (49.4s/epoca), VRAM pico=2824 MiB, RAM pico=4520 MiB, energia GPU=7558 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8704 (classification=0.5200, bbox_regression=0.3503), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8761, LOSS_CLASSIFICATION=0.5017, LOSS_BBOX_REGRESSION=0.3744, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=591 MiB, pico=2828 MiB
[RTN] tracker > rodada 27 cliente 1: treino=44.5s (44.5s/epoca), VRAM pico=2828 MiB, RAM pico=4520 MiB, energia GPU=6810 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.8160 (classification=0.4471, bbox_regression=0.3689), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=0.7747 (classification=0.4117, bbox_regression=0.3630), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8189, LOSS_CLASSIFICATION=0.4432, LOSS_BBOX_REGRESSION=0.3757, BOXES=5783.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=589 MiB, pico=2824 MiB
[RTN] tracker > rodada 27 cliente 2: treino=88.4s (88.4s/epoca), VRAM pico=2824 MiB, RAM pico=4520 MiB, energia GPU=13497 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.6016 (classification=0.2837, bbox_regression=0.3179), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.8362 (classification=0.5136, bbox_regression=0.3226), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6479, LOSS_CLASSIFICATION=0.3153, LOSS_BBOX_REGRESSION=0.3326, BOXES=851.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=586 MiB, pico=2822 MiB
[RTN] tracker > rodada 27 cliente 3: treino=78.8s (78.8s/epoca), VRAM pico=2822 MiB, RAM pico=4520 MiB, energia GPU=12035 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.7321 (classification=0.3473, bbox_regression=0.3849), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.5803 (classification=0.2616, bbox_regression=0.3187), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7223, LOSS_CLASSIFICATION=0.3774, LOSS_BBOX_REGRESSION=0.3449, BOXES=3239.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=588 MiB, pico=2824 MiB
[RTN] tracker > rodada 27 cliente 4: treino=78.1s (78.1s/epoca), VRAM pico=2824 MiB, RAM pico=4520 MiB, energia GPU=11907 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 27 servidor: agregacao=25.85s, RAM pico=4541 MiB (+21; modelos em memoria=972 MiB), comunicacao acumulada=39.32 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 27: PRECISION=0.7655, RECALL=0.8856, F1=0.8212, AP_TESE=0.8232, AP_VOC=0.8914, AP50=0.6428, F1_IOU50=0.6909, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8287
[RTN] fl/ckpt > sem melhora: AP atual=0.8914, melhor=0.8974 (rodada 25)
[RTN] fl/srv > rodada 27/30 concluida em 384s; loss_treino=0.7493, F1_val=0.8212, AP_VOC_val=0.8914
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7475 (classification=0.3799, bbox_regression=0.3676), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7248, LOSS_CLASSIFICATION=0.3592, LOSS_BBOX_REGRESSION=0.3656, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=588 MiB, pico=2827 MiB
[RTN] tracker > rodada 28 cliente 0: treino=49.2s (49.2s/epoca), VRAM pico=2827 MiB, RAM pico=4541 MiB, energia GPU=7537 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.9528 (classification=0.5851, bbox_regression=0.3678), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8752, LOSS_CLASSIFICATION=0.5005, LOSS_BBOX_REGRESSION=0.3747, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=589 MiB, pico=2826 MiB
[RTN] tracker > rodada 28 cliente 1: treino=47.9s (47.9s/epoca), VRAM pico=2826 MiB, RAM pico=4541 MiB, energia GPU=7305 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.8711 (classification=0.4795, bbox_regression=0.3916), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.7967 (classification=0.4216, bbox_regression=0.3752), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8390, LOSS_CLASSIFICATION=0.4595, LOSS_BBOX_REGRESSION=0.3796, BOXES=5754.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=591 MiB, pico=2828 MiB
[RTN] tracker > rodada 28 cliente 2: treino=91.3s (91.3s/epoca), VRAM pico=2828 MiB, RAM pico=4541 MiB, energia GPU=13918 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.8005 (classification=0.4293, bbox_regression=0.3713), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.6635 (classification=0.2829, bbox_regression=0.3806), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6624, LOSS_CLASSIFICATION=0.3456, LOSS_BBOX_REGRESSION=0.3168, BOXES=840.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=589 MiB, pico=2824 MiB
[RTN] tracker > rodada 28 cliente 3: treino=82.1s (82.1s/epoca), VRAM pico=2824 MiB, RAM pico=4541 MiB, energia GPU=12516 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=0.7505 (classification=0.3818, bbox_regression=0.3687), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.6767 (classification=0.3204, bbox_regression=0.3562), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6775, LOSS_CLASSIFICATION=0.3251, LOSS_BBOX_REGRESSION=0.3524, BOXES=3225.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=585 MiB, pico=2822 MiB
[RTN] tracker > rodada 28 cliente 4: treino=78.8s (78.8s/epoca), VRAM pico=2822 MiB, RAM pico=4541 MiB, energia GPU=12038 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 28 servidor: agregacao=26.50s, RAM pico=4541 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=40.77 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 28: PRECISION=0.7692, RECALL=0.8824, F1=0.8219, AP_TESE=0.8210, AP_VOC=0.8982, AP50=0.6739, F1_IOU50=0.7002, THRESHOLD=0.5000, PREDICTIONS=351.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8265
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8974 -> 0.8982 na rodada 28; limiar escolhido=0.55
[RTN] fl/srv > rodada 28/30 concluida em 397s; loss_treino=0.7488, F1_val=0.8219, AP_VOC_val=0.8982
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.7159 (classification=0.3565, bbox_regression=0.3594), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7219, LOSS_CLASSIFICATION=0.3557, LOSS_BBOX_REGRESSION=0.3662, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=589 MiB, pico=2823 MiB
[RTN] tracker > rodada 29 cliente 0: treino=51.4s (51.4s/epoca), VRAM pico=2823 MiB, RAM pico=4494 MiB, energia GPU=7848 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=0.7032 (classification=0.3487, bbox_regression=0.3546), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8980, LOSS_CLASSIFICATION=0.5204, LOSS_BBOX_REGRESSION=0.3776, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=590 MiB, pico=2825 MiB
[RTN] tracker > rodada 29 cliente 1: treino=47.1s (47.1s/epoca), VRAM pico=2825 MiB, RAM pico=4494 MiB, energia GPU=7200 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.8954 (classification=0.5082, bbox_regression=0.3872), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.6768 (classification=0.3234, bbox_regression=0.3534), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8286, LOSS_CLASSIFICATION=0.4472, LOSS_BBOX_REGRESSION=0.3814, BOXES=5782.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=591 MiB, pico=2823 MiB
[RTN] tracker > rodada 29 cliente 2: treino=88.9s (88.9s/epoca), VRAM pico=2823 MiB, RAM pico=4494 MiB, energia GPU=13556 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=1.6351 (classification=1.4408, bbox_regression=0.1943), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.5334 (classification=0.2068, bbox_regression=0.3266), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6345, LOSS_CLASSIFICATION=0.3134, LOSS_BBOX_REGRESSION=0.3210, BOXES=799.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=589 MiB, pico=2820 MiB
[RTN] tracker > rodada 29 cliente 3: treino=80.7s (80.6s/epoca), VRAM pico=2820 MiB, RAM pico=4494 MiB, energia GPU=12321 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.6103 (classification=0.2735, bbox_regression=0.3368), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.7151 (classification=0.3593, bbox_regression=0.3558), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7281, LOSS_CLASSIFICATION=0.3791, LOSS_BBOX_REGRESSION=0.3489, BOXES=3218.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=586 MiB, pico=2823 MiB
[RTN] tracker > rodada 29 cliente 4: treino=79.9s (79.9s/epoca), VRAM pico=2823 MiB, RAM pico=4494 MiB, energia GPU=12177 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 29 servidor: agregacao=10.18s, RAM pico=4533 MiB (+38; modelos em memoria=972 MiB), comunicacao acumulada=42.23 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 29: PRECISION=0.7684, RECALL=0.8889, F1=0.8242, AP_TESE=0.8237, AP_VOC=0.8924, AP50=0.6464, F1_IOU50=0.6909, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8307
[RTN] fl/ckpt > sem melhora: AP atual=0.8924, melhor=0.8982 (rodada 28)
[RTN] fl/srv > rodada 29/30 concluida em 378s; loss_treino=0.7534, F1_val=0.8242, AP_VOC_val=0.8924
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.6711 (classification=0.3079, bbox_regression=0.3633), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7306, LOSS_CLASSIFICATION=0.3649, LOSS_BBOX_REGRESSION=0.3657, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=592 MiB, pico=2827 MiB
[RTN] tracker > rodada 30 cliente 0: treino=53.2s (53.2s/epoca), VRAM pico=2827 MiB, RAM pico=4533 MiB, energia GPU=8112 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9288 (classification=0.5488, bbox_regression=0.3800), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8806, LOSS_CLASSIFICATION=0.5032, LOSS_BBOX_REGRESSION=0.3774, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=588 MiB, pico=2826 MiB
[RTN] tracker > rodada 30 cliente 1: treino=44.8s (44.8s/epoca), VRAM pico=2826 MiB, RAM pico=4533 MiB, energia GPU=6852 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.9319 (classification=0.5295, bbox_regression=0.4024), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.8439 (classification=0.4486, bbox_regression=0.3953), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8197, LOSS_CLASSIFICATION=0.4396, LOSS_BBOX_REGRESSION=0.3801, BOXES=5816.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=587 MiB, pico=2827 MiB
[RTN] tracker > rodada 30 cliente 2: treino=86.9s (86.9s/epoca), VRAM pico=2827 MiB, RAM pico=4533 MiB, energia GPU=13267 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.7023 (classification=0.3906, bbox_regression=0.3117), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.6071 (classification=0.3182, bbox_regression=0.2890), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6241, LOSS_CLASSIFICATION=0.3015, LOSS_BBOX_REGRESSION=0.3227, BOXES=870.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=590 MiB, pico=2823 MiB
[RTN] tracker > rodada 30 cliente 3: treino=80.2s (80.2s/epoca), VRAM pico=2823 MiB, RAM pico=4533 MiB, energia GPU=12228 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.5882 (classification=0.2427, bbox_regression=0.3455), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.8105 (classification=0.4133, bbox_regression=0.3972), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7565, LOSS_CLASSIFICATION=0.4142, LOSS_BBOX_REGRESSION=0.3423, BOXES=3232.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=585 MiB, pico=2822 MiB
[RTN] tracker > rodada 30 cliente 4: treino=78.0s (78.0s/epoca), VRAM pico=2822 MiB, RAM pico=4533 MiB, energia GPU=11894 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 30 servidor: agregacao=29.65s, RAM pico=4543 MiB (+10; modelos em memoria=972 MiB), comunicacao acumulada=43.69 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 30: PRECISION=0.7620, RECALL=0.8791, F1=0.8164, AP_TESE=0.8205, AP_VOC=0.8937, AP50=0.6463, F1_IOU50=0.6859, THRESHOLD=0.5000, PREDICTIONS=353.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8260
[RTN] fl/ckpt > sem melhora: AP atual=0.8937, melhor=0.8982 (rodada 28)
[RTN] fl/srv > rodada 30/30 concluida em 392s; loss_treino=0.7540, F1_val=0.8164, AP_VOC_val=0.8937
[RTN] OK: treino federado (fedprox) | 11659.3s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 28 com limiar 0.55
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=45, acertos(IoU 0.1)=32
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=23, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=46, acertos(IoU 0.1)=36
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=24, acertos(IoU 0.1)=18
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=28
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=16, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=25, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=59, acertos(IoU 0.1)=41
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 18/40: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=19, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste 19/40: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 20/40: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 21/40: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste 22/40: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 23/40: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste 24/40: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 25/40: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 26/40: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 27/40: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=28, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=25, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=23, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8379, RECALL=0.9007, F1=0.8681, AP_TESE=0.8617, AP_VOC=0.9242, AP50=0.6851, F1_IOU50=0.7331, THRESHOLD=0.5000, PREDICTIONS=660.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.55 (escolhido na validacao): PRECISION=0.8535, RECALL=0.8632, F1=0.8583, AP_TESE=0.8303, AP_VOC=0.9242, AP50=0.6851, F1_IOU50=0.7320, THRESHOLD=0.5500, PREDICTIONS=621.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=25.828s +- 0.371s, RAM +44 MiB (modelos em memoria=972 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=49.734s +- 3.015s, RAM +138 MiB (modelos em memoria=1667 MiB)
[RTN] OK: escalabilidade da agregacao | 286.8s
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.69 GB (download 21.84 + upload 21.84) |
[RTN] tracker > | treino local medio por cliente/rodada | 69.5 s |
[RTN] tracker > | tempo medio por epoca local | 69.5 s |
[RTN] tracker > | pico de VRAM num cliente | 2828 MiB |
[RTN] tracker > | pico de RAM (processo) | 4557 MiB |
[RTN] tracker > | energia da GPU nos clientes | 441.8 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 21.85 s |
[RTN] tracker > | pico de RAM na agregacao | +147 MiB medidos; 972 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 25.828, 10: 49.734 |
[RTN] tracker > | CodeCarbon (run inteiro) | 1.339 kWh, 0.147 kgCO2eq |
[RTN] rtn/run > execucao finalizada
[volcanopy] Job finished.
