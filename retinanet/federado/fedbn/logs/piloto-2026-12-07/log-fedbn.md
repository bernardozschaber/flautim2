━━━ Pod: kvol-tb-retinanet-fedbn-main-0 ━━━
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 22: PRECISION=0.7493, RECALL=0.9379, F1=0.8331, AP_TESE=0.8614, AP_VOC=0.9103, AP50=0.6462, F1_IOU50=0.6909, THRESHOLD=0.5000, PREDICTIONS=383.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8567
[RTN] fl/ckpt > sem melhora: AP atual=0.9103, melhor=0.9204 (rodada 21)
[RTN] fl/srv > rodada 22/30 concluida em 376s; loss_treino=0.7831, F1_val=0.8331, AP_VOC_val=0.9103
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.6102 (classification=0.2729, bbox_regression=0.3373), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7149, LOSS_CLASSIFICATION=0.3472, LOSS_BBOX_REGRESSION=0.3678, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 23 cliente 0: treino=49.2s (49.2s/epoca), VRAM pico=2546 MiB, RAM pico=4577 MiB, energia GPU=7496 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.9308 (classification=0.5261, bbox_regression=0.4047), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8610, LOSS_CLASSIFICATION=0.4883, LOSS_BBOX_REGRESSION=0.3727, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2585 MiB
[RTN] tracker > rodada 23 cliente 1: treino=46.6s (46.6s/epoca), VRAM pico=2585 MiB, RAM pico=4577 MiB, energia GPU=7103 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.7609 (classification=0.4036, bbox_regression=0.3573), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.7716 (classification=0.3957, bbox_regression=0.3759), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8365, LOSS_CLASSIFICATION=0.4548, LOSS_BBOX_REGRESSION=0.3817, BOXES=5755.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2631 MiB
[RTN] tracker > rodada 23 cliente 2: treino=83.0s (83.0s/epoca), VRAM pico=2631 MiB, RAM pico=4577 MiB, energia GPU=12656 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.7228 (classification=0.3752, bbox_regression=0.3476), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.4503 (classification=0.2121, bbox_regression=0.2382), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6775, LOSS_CLASSIFICATION=0.3554, LOSS_BBOX_REGRESSION=0.3221, BOXES=829.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2527 MiB
[RTN] tracker > rodada 23 cliente 3: treino=77.6s (77.6s/epoca), VRAM pico=2527 MiB, RAM pico=4577 MiB, energia GPU=11828 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.6924 (classification=0.3366, bbox_regression=0.3558), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.6170 (classification=0.2806, bbox_regression=0.3364), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6839, LOSS_CLASSIFICATION=0.3367, LOSS_BBOX_REGRESSION=0.3473, BOXES=3188.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2641 MiB
[RTN] tracker > rodada 23 cliente 4: treino=71.6s (71.6s/epoca), VRAM pico=2641 MiB, RAM pico=4577 MiB, energia GPU=10930 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 23 servidor: agregacao=19.08s, RAM pico=4580 MiB (+4; modelos em memoria=969 MiB), comunicacao acumulada=33.40 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 23: PRECISION=0.7634, RECALL=0.9281, F1=0.8378, AP_TESE=0.8597, AP_VOC=0.9187, AP50=0.6953, F1_IOU50=0.7109, THRESHOLD=0.5000, PREDICTIONS=372.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8567
[RTN] fl/ckpt > sem melhora: AP atual=0.9187, melhor=0.9204 (rodada 21)
[RTN] fl/srv > rodada 23/30 concluida em 367s; loss_treino=0.7497, F1_val=0.8378, AP_VOC_val=0.9187
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.6716 (classification=0.3208, bbox_regression=0.3508), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7198, LOSS_CLASSIFICATION=0.3546, LOSS_BBOX_REGRESSION=0.3652, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 24 cliente 0: treino=49.2s (49.2s/epoca), VRAM pico=2546 MiB, RAM pico=4580 MiB, energia GPU=7520 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.7709 (classification=0.4059, bbox_regression=0.3650), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8500, LOSS_CLASSIFICATION=0.4792, LOSS_BBOX_REGRESSION=0.3708, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 24 cliente 1: treino=44.7s (44.6s/epoca), VRAM pico=2590 MiB, RAM pico=4580 MiB, energia GPU=6805 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.8639 (classification=0.4632, bbox_regression=0.4008), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.8574 (classification=0.4671, bbox_regression=0.3903), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.9220, LOSS_CLASSIFICATION=0.5453, LOSS_BBOX_REGRESSION=0.3767, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 24 cliente 2: treino=83.4s (83.3s/epoca), VRAM pico=2635 MiB, RAM pico=4580 MiB, energia GPU=12733 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=0.6223 (classification=0.3145, bbox_regression=0.3078), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.4733 (classification=0.1812, bbox_regression=0.2921), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6217, LOSS_CLASSIFICATION=0.3053, LOSS_BBOX_REGRESSION=0.3164, BOXES=814.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2518 MiB
[RTN] tracker > rodada 24 cliente 3: treino=77.3s (77.3s/epoca), VRAM pico=2518 MiB, RAM pico=4580 MiB, energia GPU=11813 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.7191 (classification=0.3550, bbox_regression=0.3640), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.6453 (classification=0.3063, bbox_regression=0.3390), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7235, LOSS_CLASSIFICATION=0.3835, LOSS_BBOX_REGRESSION=0.3400, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2644 MiB
[RTN] tracker > rodada 24 cliente 4: treino=78.2s (78.2s/epoca), VRAM pico=2644 MiB, RAM pico=4580 MiB, energia GPU=11917 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 24 servidor: agregacao=17.85s, RAM pico=4580 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=34.85 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 24: PRECISION=0.7721, RECALL=0.9412, F1=0.8483, AP_TESE=0.8751, AP_VOC=0.9198, AP50=0.6455, F1_IOU50=0.6892, THRESHOLD=0.5000, PREDICTIONS=373.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8659
[RTN] fl/ckpt > sem melhora: AP atual=0.9198, melhor=0.9204 (rodada 21)
[RTN] fl/srv > rodada 24/30 concluida em 369s; loss_treino=0.7660, F1_val=0.8483, AP_VOC_val=0.9198
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.7591 (classification=0.3894, bbox_regression=0.3698), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7206, LOSS_CLASSIFICATION=0.3550, LOSS_BBOX_REGRESSION=0.3656, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2545 MiB
[RTN] tracker > rodada 25 cliente 0: treino=50.1s (50.1s/epoca), VRAM pico=2545 MiB, RAM pico=4580 MiB, energia GPU=7645 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.8127 (classification=0.4583, bbox_regression=0.3544), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8657, LOSS_CLASSIFICATION=0.4927, LOSS_BBOX_REGRESSION=0.3730, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 25 cliente 1: treino=46.1s (46.1s/epoca), VRAM pico=2586 MiB, RAM pico=4580 MiB, energia GPU=7028 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.9357 (classification=0.5572, bbox_regression=0.3785), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.7981 (classification=0.4205, bbox_regression=0.3776), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8284, LOSS_CLASSIFICATION=0.4508, LOSS_BBOX_REGRESSION=0.3776, BOXES=5813.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 25 cliente 2: treino=84.4s (84.3s/epoca), VRAM pico=2636 MiB, RAM pico=4580 MiB, energia GPU=12864 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.6121 (classification=0.2691, bbox_regression=0.3431), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.6347 (classification=0.3632, bbox_regression=0.2714), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7166, LOSS_CLASSIFICATION=0.3916, LOSS_BBOX_REGRESSION=0.3250, BOXES=855.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2517 MiB
[RTN] tracker > rodada 25 cliente 3: treino=81.2s (81.2s/epoca), VRAM pico=2517 MiB, RAM pico=4580 MiB, energia GPU=12388 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.6672 (classification=0.3159, bbox_regression=0.3513), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.6707 (classification=0.3125, bbox_regression=0.3582), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7091, LOSS_CLASSIFICATION=0.3633, LOSS_BBOX_REGRESSION=0.3457, BOXES=3182.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 25 cliente 4: treino=73.8s (73.8s/epoca), VRAM pico=2639 MiB, RAM pico=4580 MiB, energia GPU=11270 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 25 servidor: agregacao=20.17s, RAM pico=4580 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=36.30 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 25: PRECISION=0.8035, RECALL=0.9085, F1=0.8528, AP_TESE=0.8514, AP_VOC=0.9183, AP50=0.6668, F1_IOU50=0.7055, THRESHOLD=0.5000, PREDICTIONS=346.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8650
[RTN] fl/ckpt > sem melhora: AP atual=0.9183, melhor=0.9204 (rodada 21)
[RTN] fl/srv > rodada 25/30 concluida em 375s; loss_treino=0.7640, F1_val=0.8528, AP_VOC_val=0.9183
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.7467 (classification=0.3977, bbox_regression=0.3491), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7193, LOSS_CLASSIFICATION=0.3541, LOSS_BBOX_REGRESSION=0.3652, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2547 MiB
[RTN] tracker > rodada 26 cliente 0: treino=48.8s (48.8s/epoca), VRAM pico=2547 MiB, RAM pico=4580 MiB, energia GPU=7466 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.8478 (classification=0.4853, bbox_regression=0.3625), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8568, LOSS_CLASSIFICATION=0.4836, LOSS_BBOX_REGRESSION=0.3732, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 26 cliente 1: treino=47.3s (47.3s/epoca), VRAM pico=2590 MiB, RAM pico=4580 MiB, energia GPU=7219 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.8567 (classification=0.4664, bbox_regression=0.3903), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.6867 (classification=0.3409, bbox_regression=0.3458), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8211, LOSS_CLASSIFICATION=0.4423, LOSS_BBOX_REGRESSION=0.3788, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 26 cliente 2: treino=83.2s (83.2s/epoca), VRAM pico=2635 MiB, RAM pico=4580 MiB, energia GPU=12712 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.6350 (classification=0.2659, bbox_regression=0.3690), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.5450 (classification=0.2395, bbox_regression=0.3055), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7269, LOSS_CLASSIFICATION=0.4128, LOSS_BBOX_REGRESSION=0.3141, BOXES=849.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2516 MiB
[RTN] tracker > rodada 26 cliente 3: treino=80.7s (80.7s/epoca), VRAM pico=2516 MiB, RAM pico=4580 MiB, energia GPU=12300 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.5841 (classification=0.2498, bbox_regression=0.3343), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.5825 (classification=0.2590, bbox_regression=0.3235), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6823, LOSS_CLASSIFICATION=0.3344, LOSS_BBOX_REGRESSION=0.3480, BOXES=3177.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 26 cliente 4: treino=72.2s (72.2s/epoca), VRAM pico=2643 MiB, RAM pico=4580 MiB, energia GPU=11019 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 26 servidor: agregacao=15.96s, RAM pico=4580 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=37.75 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 26: PRECISION=0.7593, RECALL=0.9379, F1=0.8392, AP_TESE=0.8719, AP_VOC=0.9192, AP50=0.6641, F1_IOU50=0.7018, THRESHOLD=0.5000, PREDICTIONS=378.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8622
[RTN] fl/ckpt > sem melhora: AP atual=0.9192, melhor=0.9204 (rodada 21)
[RTN] fl/srv > rodada 26/30 concluida em 367s; loss_treino=0.7573, F1_val=0.8392, AP_VOC_val=0.9192
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6829 (classification=0.3301, bbox_regression=0.3529), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7173, LOSS_CLASSIFICATION=0.3521, LOSS_BBOX_REGRESSION=0.3653, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 27 cliente 0: treino=48.8s (48.8s/epoca), VRAM pico=2546 MiB, RAM pico=4580 MiB, energia GPU=7449 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8556 (classification=0.5067, bbox_regression=0.3489), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8709, LOSS_CLASSIFICATION=0.4984, LOSS_BBOX_REGRESSION=0.3725, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 27 cliente 1: treino=41.2s (41.2s/epoca), VRAM pico=2586 MiB, RAM pico=4580 MiB, energia GPU=6308 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.8331 (classification=0.4628, bbox_regression=0.3702), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=0.7835 (classification=0.4210, bbox_regression=0.3625), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8196, LOSS_CLASSIFICATION=0.4436, LOSS_BBOX_REGRESSION=0.3760, BOXES=5783.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2631 MiB
[RTN] tracker > rodada 27 cliente 2: treino=79.8s (79.8s/epoca), VRAM pico=2631 MiB, RAM pico=4580 MiB, energia GPU=12213 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.6090 (classification=0.2893, bbox_regression=0.3197), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.8417 (classification=0.5214, bbox_regression=0.3203), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6438, LOSS_CLASSIFICATION=0.3117, LOSS_BBOX_REGRESSION=0.3321, BOXES=851.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2518 MiB
[RTN] tracker > rodada 27 cliente 3: treino=74.4s (74.4s/epoca), VRAM pico=2518 MiB, RAM pico=4580 MiB, energia GPU=11382 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.7277 (classification=0.3432, bbox_regression=0.3845), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.5810 (classification=0.2645, bbox_regression=0.3165), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7290, LOSS_CLASSIFICATION=0.3837, LOSS_BBOX_REGRESSION=0.3453, BOXES=3239.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 27 cliente 4: treino=75.1s (75.1s/epoca), VRAM pico=2638 MiB, RAM pico=4580 MiB, energia GPU=11457 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 27 servidor: agregacao=20.94s, RAM pico=4580 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=39.20 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 27: PRECISION=0.7760, RECALL=0.9281, F1=0.8452, AP_TESE=0.8632, AP_VOC=0.9188, AP50=0.6619, F1_IOU50=0.6994, THRESHOLD=0.5000, PREDICTIONS=366.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8599
[RTN] fl/ckpt > sem melhora: AP atual=0.9188, melhor=0.9204 (rodada 21)
[RTN] fl/srv > rodada 27/30 concluida em 358s; loss_treino=0.7492, F1_val=0.8452, AP_VOC_val=0.9188
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7453 (classification=0.3792, bbox_regression=0.3661), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7229, LOSS_CLASSIFICATION=0.3573, LOSS_BBOX_REGRESSION=0.3656, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2547 MiB
[RTN] tracker > rodada 28 cliente 0: treino=50.2s (50.2s/epoca), VRAM pico=2547 MiB, RAM pico=4580 MiB, energia GPU=7662 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.9135 (classification=0.5482, bbox_regression=0.3653), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8684, LOSS_CLASSIFICATION=0.4946, LOSS_BBOX_REGRESSION=0.3738, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 28 cliente 1: treino=45.5s (45.5s/epoca), VRAM pico=2586 MiB, RAM pico=4580 MiB, energia GPU=6952 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.8767 (classification=0.4874, bbox_regression=0.3893), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.7853 (classification=0.4134, bbox_regression=0.3719), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8375, LOSS_CLASSIFICATION=0.4582, LOSS_BBOX_REGRESSION=0.3793, BOXES=5754.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2633 MiB
[RTN] tracker > rodada 28 cliente 2: treino=83.5s (83.5s/epoca), VRAM pico=2633 MiB, RAM pico=4580 MiB, energia GPU=12764 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.7741 (classification=0.4059, bbox_regression=0.3682), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.6612 (classification=0.2871, bbox_regression=0.3741), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6486, LOSS_CLASSIFICATION=0.3326, LOSS_BBOX_REGRESSION=0.3159, BOXES=840.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 28 cliente 3: treino=78.7s (78.7s/epoca), VRAM pico=2520 MiB, RAM pico=4580 MiB, energia GPU=12008 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=0.7558 (classification=0.3862, bbox_regression=0.3696), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.6818 (classification=0.3274, bbox_regression=0.3544), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6806, LOSS_CLASSIFICATION=0.3280, LOSS_BBOX_REGRESSION=0.3526, BOXES=3225.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 28 cliente 4: treino=73.3s (73.3s/epoca), VRAM pico=2648 MiB, RAM pico=4580 MiB, energia GPU=11182 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 28 servidor: agregacao=17.91s, RAM pico=4580 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=40.66 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 28: PRECISION=0.7775, RECALL=0.9248, F1=0.8448, AP_TESE=0.8592, AP_VOC=0.9173, AP50=0.6650, F1_IOU50=0.7015, THRESHOLD=0.5000, PREDICTIONS=364.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8612
[RTN] fl/ckpt > sem melhora: AP atual=0.9173, melhor=0.9204 (rodada 21)
[RTN] fl/srv > rodada 28/30 concluida em 370s; loss_treino=0.7446, F1_val=0.8448, AP_VOC_val=0.9173
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.7157 (classification=0.3563, bbox_regression=0.3594), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7223, LOSS_CLASSIFICATION=0.3560, LOSS_BBOX_REGRESSION=0.3663, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 29 cliente 0: treino=51.7s (51.7s/epoca), VRAM pico=2546 MiB, RAM pico=4580 MiB, energia GPU=7890 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=0.6986 (classification=0.3461, bbox_regression=0.3524), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8938, LOSS_CLASSIFICATION=0.5167, LOSS_BBOX_REGRESSION=0.3771, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2585 MiB
[RTN] tracker > rodada 29 cliente 1: treino=44.0s (44.0s/epoca), VRAM pico=2585 MiB, RAM pico=4580 MiB, energia GPU=6727 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.8982 (classification=0.5098, bbox_regression=0.3884), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.6884 (classification=0.3347, bbox_regression=0.3538), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8298, LOSS_CLASSIFICATION=0.4484, LOSS_BBOX_REGRESSION=0.3813, BOXES=5782.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 29 cliente 2: treino=79.6s (79.6s/epoca), VRAM pico=2637 MiB, RAM pico=4580 MiB, energia GPU=12180 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=1.5664 (classification=1.3658, bbox_regression=0.2006), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.5138 (classification=0.1882, bbox_regression=0.3257), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6247, LOSS_CLASSIFICATION=0.3045, LOSS_BBOX_REGRESSION=0.3201, BOXES=799.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 29 cliente 3: treino=77.9s (77.9s/epoca), VRAM pico=2521 MiB, RAM pico=4580 MiB, energia GPU=11890 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.6060 (classification=0.2698, bbox_regression=0.3362), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.7070 (classification=0.3543, bbox_regression=0.3527), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7265, LOSS_CLASSIFICATION=0.3775, LOSS_BBOX_REGRESSION=0.3490, BOXES=3218.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 29 cliente 4: treino=73.3s (73.3s/epoca), VRAM pico=2648 MiB, RAM pico=4580 MiB, energia GPU=11195 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 29 servidor: agregacao=10.09s, RAM pico=4580 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=42.11 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 29: PRECISION=0.7814, RECALL=0.9346, F1=0.8512, AP_TESE=0.8695, AP_VOC=0.9179, AP50=0.6444, F1_IOU50=0.6905, THRESHOLD=0.5000, PREDICTIONS=366.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8534
[RTN] fl/ckpt > sem melhora: AP atual=0.9179, melhor=0.9204 (rodada 21)
[RTN] fl/srv > rodada 29/30 concluida em 355s; loss_treino=0.7506, F1_val=0.8512, AP_VOC_val=0.9179
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.6792 (classification=0.3160, bbox_regression=0.3632), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7279, LOSS_CLASSIFICATION=0.3630, LOSS_BBOX_REGRESSION=0.3649, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 30 cliente 0: treino=49.4s (49.4s/epoca), VRAM pico=2546 MiB, RAM pico=4580 MiB, energia GPU=7540 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9113 (classification=0.5313, bbox_regression=0.3800), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8776, LOSS_CLASSIFICATION=0.5007, LOSS_BBOX_REGRESSION=0.3768, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 30 cliente 1: treino=44.1s (44.1s/epoca), VRAM pico=2586 MiB, RAM pico=4580 MiB, energia GPU=6733 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.9410 (classification=0.5389, bbox_regression=0.4021), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.8405 (classification=0.4441, bbox_regression=0.3964), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8187, LOSS_CLASSIFICATION=0.4386, LOSS_BBOX_REGRESSION=0.3800, BOXES=5816.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 30 cliente 2: treino=81.6s (81.5s/epoca), VRAM pico=2637 MiB, RAM pico=4580 MiB, energia GPU=12453 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.6972 (classification=0.3947, bbox_regression=0.3026), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.5585 (classification=0.2745, bbox_regression=0.2841), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6130, LOSS_CLASSIFICATION=0.2913, LOSS_BBOX_REGRESSION=0.3217, BOXES=870.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 30 cliente 3: treino=77.9s (77.9s/epoca), VRAM pico=2523 MiB, RAM pico=4580 MiB, energia GPU=11898 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.5967 (classification=0.2455, bbox_regression=0.3512), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.8247 (classification=0.4253, bbox_regression=0.3994), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7613, LOSS_CLASSIFICATION=0.4193, LOSS_BBOX_REGRESSION=0.3420, BOXES=3232.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 30 cliente 4: treino=75.7s (75.7s/epoca), VRAM pico=2648 MiB, RAM pico=4580 MiB, energia GPU=11548 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 30 servidor: agregacao=17.95s, RAM pico=4580 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=43.56 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 30: PRECISION=0.7830, RECALL=0.9314, F1=0.8507, AP_TESE=0.8694, AP_VOC=0.9194, AP50=0.6570, F1_IOU50=0.7045, THRESHOLD=0.5000, PREDICTIONS=364.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8609
[RTN] fl/ckpt > sem melhora: AP atual=0.9194, melhor=0.9204 (rodada 21)
[RTN] fl/srv > rodada 30/30 concluida em 365s; loss_treino=0.7514, F1_val=0.8507, AP_VOC_val=0.9194
[RTN] OK: treino federado (fedbn) | 11233.0s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 21 com limiar 0.60
[RTN] rtn/aval > teste c0 1/2: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c0 2/2: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c1 1/4: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=37, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste c1 2/4: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste c1 3/4: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > teste c1 4/4: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=13, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste c2 1/7: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=43, acertos(IoU 0.1)=30
[RTN] rtn/aval > teste c2 2/7: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=20, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste c2 3/7: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste c2 4/7: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=44, acertos(IoU 0.1)=36
[RTN] rtn/aval > teste c2 5/7: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=53, acertos(IoU 0.1)=38
[RTN] rtn/aval > teste c2 6/7: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste c2 7/7: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=30, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste c3 1/12: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste c3 2/12: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c3 3/12: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 4/12: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=17, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste c3 5/12: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c3 6/12: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 7/12: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c3 8/12: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste c3 9/12: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 10/12: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste c3 11/12: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste c3 12/12: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste c4 1/15: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=28
[RTN] rtn/aval > teste c4 2/15: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c4 3/15: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste c4 4/15: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste c4 5/15: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c4 6/15: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c4 7/15: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=19, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste c4 8/15: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste c4 9/15: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste c4 10/15: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c4 11/15: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=23, acertos(IoU 0.1)=20
[RTN] rtn/aval > teste c4 12/15: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste c4 13/15: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=26, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste c4 14/15: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=24, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste c4 15/15: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8194, RECALL=0.9088, F1=0.8618, AP_TESE=0.8624, AP_VOC=0.9242, AP50=0.7040, F1_IOU50=0.7413, THRESHOLD=0.5000, PREDICTIONS=681.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.60 (escolhido na validacao): PRECISION=0.8763, RECALL=0.8420, F1=0.8588, AP_TESE=0.8070, AP_VOC=0.9242, AP50=0.7040, F1_IOU50=0.7375, THRESHOLD=0.6000, PREDICTIONS=590.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=9.399s +- 0.994s, RAM +21 MiB (modelos em memoria=969 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=18.849s +- 0.783s, RAM +130 MiB (modelos em memoria=1662 MiB)
[RTN] OK: escalabilidade da agregacao | 143.6s
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.56 GB (download 21.78 + upload 21.78) |
[RTN] tracker > | treino local medio por cliente/rodada | 67.1 s |
[RTN] tracker > | tempo medio por epoca local | 67.1 s |
[RTN] tracker > | pico de VRAM num cliente | 2648 MiB |
[RTN] tracker > | pico de RAM (processo) | 4609 MiB |
[RTN] tracker > | energia da GPU nos clientes | 425.9 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 19.17 s |
[RTN] tracker > | pico de RAM na agregacao | +135 MiB medidos; 969 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 9.399, 10: 18.849 |
[RTN] tracker > | CodeCarbon (run inteiro) | 1.274 kWh, 0.140 kgCO2eq |
[RTN] rtn/run > execucao finalizada
[volcanopy] Job finished.
