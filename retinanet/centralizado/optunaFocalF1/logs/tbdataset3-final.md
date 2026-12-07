━━━ Pod: kvol-tbdataset3-main-0 ━━━
[RTN] rtn/treino > epoca 20/30, lote 275/278: loss=0.6291 (classification=0.3431, bbox_regression=0.2860), lr=5.34e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.6041, LOSS_CLASSIFICATION=0.2993, LOSS_BBOX_REGRESSION=0.3048, BOXES=13887.0000, lotes=278/278 (nao finitos=0), lr=5.33e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] [TRAIN] Epoch [20] Training Loss: 0.6041, Time: 338.65 seconds
[RTN] rtn/dados > montando o dataloader de validacao: itens=108, batch_size=4, shuffle=False, num_workers=0
[RTN] rtn/valid > inicio da validacao da epoca 20
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=25, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=35, acertos(IoU 0.1)=25
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/valid > resultado da epoca 20: loss=1.1262, PRECISION=0.8066, RECALL=0.8725, F1=0.8383, AP_TESE=0.8126, AP_VOC=0.9058, AP50=0.7301, F1_IOU50=0.7441, THRESHOLD=0.5000, PREDICTIONS=331.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8383
[RTN] INICIO: salvar o checkpoint em /output/retinanet_bacilos.pt
[RTN] OK: salvar o checkpoint em /output/retinanet_bacilos.pt | 0.4s
[RTN] rtn/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9016 -> 0.9058; limiar de score escolhido=0.50
[RTN] [TEST] Epoch [20] Test Loss: 1.1262, Time: 39.33 seconds
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 21/30; lotes=278
[RTN] rtn/treino > epoca 21/30, lote 25/278: loss=0.6647 (classification=0.3388, bbox_regression=0.3259), lr=5.25e-04
[RTN] rtn/treino > epoca 21/30, lote 50/278: loss=0.8343 (classification=0.5284, bbox_regression=0.3059), lr=5.16e-04
[RTN] rtn/treino > epoca 21/30, lote 75/278: loss=0.4038 (classification=0.1893, bbox_regression=0.2146), lr=5.08e-04
[RTN] rtn/treino > epoca 21/30, lote 100/278: loss=0.5519 (classification=0.2752, bbox_regression=0.2767), lr=5.00e-04
[RTN] rtn/treino > epoca 21/30, lote 125/278: loss=0.5210 (classification=0.2515, bbox_regression=0.2695), lr=4.92e-04
[RTN] rtn/treino > epoca 21/30, lote 150/278: loss=0.5971 (classification=0.2916, bbox_regression=0.3055), lr=4.84e-04
[RTN] rtn/treino > epoca 21/30, lote 175/278: loss=0.4459 (classification=0.1580, bbox_regression=0.2879), lr=4.76e-04
[RTN] rtn/treino > epoca 21/30, lote 200/278: loss=0.6903 (classification=0.3625, bbox_regression=0.3278), lr=4.68e-04
[RTN] rtn/treino > epoca 21/30, lote 225/278: loss=0.5275 (classification=0.2347, bbox_regression=0.2928), lr=4.60e-04
[RTN] rtn/treino > epoca 21/30, lote 250/278: loss=0.6267 (classification=0.3285, bbox_regression=0.2982), lr=4.52e-04
[RTN] rtn/treino > epoca 21/30, lote 275/278: loss=0.4942 (classification=0.2087, bbox_regression=0.2854), lr=4.44e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.6020, LOSS_CLASSIFICATION=0.2945, LOSS_BBOX_REGRESSION=0.3075, BOXES=13818.0000, lotes=278/278 (nao finitos=0), lr=4.43e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2651 MiB
[RTN] [TRAIN] Epoch [21] Training Loss: 0.6020, Time: 325.45 seconds
[RTN] rtn/dados > montando o dataloader de validacao: itens=108, batch_size=4, shuffle=False, num_workers=0
[RTN] rtn/valid > inicio da validacao da epoca 21
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=24, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=34, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] rtn/valid > resultado da epoca 21: loss=1.1087, PRECISION=0.8075, RECALL=0.8497, F1=0.8280, AP_TESE=0.7972, AP_VOC=0.9086, AP50=0.7357, F1_IOU50=0.7420, THRESHOLD=0.5000, PREDICTIONS=322.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8280
[RTN] INICIO: salvar o checkpoint em /output/retinanet_bacilos.pt
[RTN] OK: salvar o checkpoint em /output/retinanet_bacilos.pt | 0.4s
[RTN] rtn/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9058 -> 0.9086; limiar de score escolhido=0.50
[RTN] [TEST] Epoch [21] Test Loss: 1.1087, Time: 42.19 seconds
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 22/30; lotes=278
[RTN] rtn/treino > epoca 22/30, lote 25/278: loss=0.4464 (classification=0.1916, bbox_regression=0.2548), lr=4.35e-04
[RTN] rtn/treino > epoca 22/30, lote 50/278: loss=0.6409 (classification=0.2903, bbox_regression=0.3507), lr=4.28e-04
[RTN] rtn/treino > epoca 22/30, lote 75/278: loss=0.4068 (classification=0.1723, bbox_regression=0.2344), lr=4.20e-04
[RTN] rtn/treino > epoca 22/30, lote 100/278: loss=0.8068 (classification=0.4695, bbox_regression=0.3373), lr=4.13e-04
[RTN] rtn/treino > epoca 22/30, lote 125/278: loss=0.5014 (classification=0.2175, bbox_regression=0.2839), lr=4.05e-04
[RTN] rtn/treino > epoca 22/30, lote 150/278: loss=0.4275 (classification=0.1666, bbox_regression=0.2609), lr=3.98e-04
[RTN] rtn/treino > epoca 22/30, lote 175/278: loss=0.6906 (classification=0.3335, bbox_regression=0.3570), lr=3.90e-04
[RTN] rtn/treino > epoca 22/30, lote 200/278: loss=0.6107 (classification=0.2924, bbox_regression=0.3183), lr=3.83e-04
[RTN] rtn/treino > epoca 22/30, lote 225/278: loss=0.6577 (classification=0.3403, bbox_regression=0.3174), lr=3.75e-04
[RTN] rtn/treino > epoca 22/30, lote 250/278: loss=0.6694 (classification=0.3345, bbox_regression=0.3349), lr=3.68e-04
[RTN] rtn/treino > epoca 22/30, lote 275/278: loss=0.6282 (classification=0.3207, bbox_regression=0.3075), lr=3.61e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6292, LOSS_CLASSIFICATION=0.3253, LOSS_BBOX_REGRESSION=0.3039, BOXES=13744.0000, lotes=278/278 (nao finitos=0), lr=3.60e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] [TRAIN] Epoch [22] Training Loss: 0.6292, Time: 332.22 seconds
[RTN] rtn/dados > montando o dataloader de validacao: itens=108, batch_size=4, shuffle=False, num_workers=0
[RTN] rtn/valid > inicio da validacao da epoca 22
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=33, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=35, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/valid > resultado da epoca 22: loss=1.0700, PRECISION=0.8012, RECALL=0.8693, F1=0.8339, AP_TESE=0.8130, AP_VOC=0.9093, AP50=0.7228, F1_IOU50=0.7367, THRESHOLD=0.5000, PREDICTIONS=332.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8339
[RTN] INICIO: salvar o checkpoint em /output/retinanet_bacilos.pt
[RTN] OK: salvar o checkpoint em /output/retinanet_bacilos.pt | 0.4s
[RTN] rtn/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9086 -> 0.9093; limiar de score escolhido=0.50
[RTN] [TEST] Epoch [22] Test Loss: 1.0700, Time: 40.47 seconds
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 23/30; lotes=278
[RTN] rtn/treino > epoca 23/30, lote 25/278: loss=0.5867 (classification=0.2780, bbox_regression=0.3087), lr=3.53e-04
[RTN] rtn/treino > epoca 23/30, lote 50/278: loss=0.6283 (classification=0.2971, bbox_regression=0.3312), lr=3.46e-04
[RTN] rtn/treino > epoca 23/30, lote 75/278: loss=0.8798 (classification=0.6215, bbox_regression=0.2584), lr=3.39e-04
[RTN] rtn/treino > epoca 23/30, lote 100/278: loss=0.5800 (classification=0.2709, bbox_regression=0.3091), lr=3.32e-04
[RTN] rtn/treino > epoca 23/30, lote 125/278: loss=0.5188 (classification=0.2539, bbox_regression=0.2649), lr=3.25e-04
[RTN] rtn/treino > epoca 23/30, lote 150/278: loss=0.6333 (classification=0.3304, bbox_regression=0.3030), lr=3.18e-04
[RTN] rtn/treino > epoca 23/30, lote 175/278: loss=0.6272 (classification=0.3080, bbox_regression=0.3192), lr=3.11e-04
[RTN] rtn/treino > epoca 23/30, lote 200/278: loss=0.5272 (classification=0.2269, bbox_regression=0.3003), lr=3.05e-04
[RTN] rtn/treino > epoca 23/30, lote 225/278: loss=0.6107 (classification=0.2861, bbox_regression=0.3246), lr=2.98e-04
[RTN] rtn/treino > epoca 23/30, lote 250/278: loss=0.7310 (classification=0.3984, bbox_regression=0.3327), lr=2.91e-04
[RTN] rtn/treino > epoca 23/30, lote 275/278: loss=0.5432 (classification=0.2426, bbox_regression=0.3006), lr=2.85e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.5896, LOSS_CLASSIFICATION=0.2840, LOSS_BBOX_REGRESSION=0.3056, BOXES=13841.0000, lotes=278/278 (nao finitos=0), lr=2.84e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] [TRAIN] Epoch [23] Training Loss: 0.5896, Time: 342.63 seconds
[RTN] rtn/dados > montando o dataloader de validacao: itens=108, batch_size=4, shuffle=False, num_workers=0
[RTN] rtn/valid > inicio da validacao da epoca 23
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=29, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=36, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/valid > resultado da epoca 23: loss=1.0667, PRECISION=0.7970, RECALL=0.8595, F1=0.8270, AP_TESE=0.8021, AP_VOC=0.9043, AP50=0.7275, F1_IOU50=0.7327, THRESHOLD=0.5000, PREDICTIONS=330.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8351
[RTN] rtn/ckpt > sem melhora: AP atual=0.9043, melhor=0.9093
[RTN] [TEST] Epoch [23] Test Loss: 1.0667, Time: 37.35 seconds
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 24/30; lotes=278
[RTN] rtn/treino > epoca 24/30, lote 25/278: loss=0.6687 (classification=0.3416, bbox_regression=0.3271), lr=2.78e-04
[RTN] rtn/treino > epoca 24/30, lote 50/278: loss=0.6165 (classification=0.3130, bbox_regression=0.3034), lr=2.71e-04
[RTN] rtn/treino > epoca 24/30, lote 75/278: loss=0.5955 (classification=0.2766, bbox_regression=0.3189), lr=2.65e-04
[RTN] rtn/treino > epoca 24/30, lote 100/278: loss=0.5271 (classification=0.2496, bbox_regression=0.2774), lr=2.59e-04
[RTN] rtn/treino > epoca 24/30, lote 125/278: loss=0.6040 (classification=0.3108, bbox_regression=0.2931), lr=2.53e-04
[RTN] rtn/treino > epoca 24/30, lote 150/278: loss=0.6403 (classification=0.3038, bbox_regression=0.3365), lr=2.47e-04
[RTN] rtn/treino > epoca 24/30, lote 175/278: loss=0.6472 (classification=0.3238, bbox_regression=0.3235), lr=2.40e-04
[RTN] rtn/treino > epoca 24/30, lote 200/278: loss=0.4585 (classification=0.2012, bbox_regression=0.2573), lr=2.35e-04
[RTN] rtn/treino > epoca 24/30, lote 225/278: loss=0.5794 (classification=0.2524, bbox_regression=0.3270), lr=2.29e-04
[RTN] rtn/treino > epoca 24/30, lote 250/278: loss=0.6741 (classification=0.3382, bbox_regression=0.3359), lr=2.23e-04
[RTN] rtn/treino > epoca 24/30, lote 275/278: loss=0.6058 (classification=0.3029, bbox_regression=0.3029), lr=2.17e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.5953, LOSS_CLASSIFICATION=0.2889, LOSS_BBOX_REGRESSION=0.3064, BOXES=13845.0000, lotes=278/278 (nao finitos=0), lr=2.16e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2651 MiB
[RTN] [TRAIN] Epoch [24] Training Loss: 0.5953, Time: 324.46 seconds
[RTN] rtn/dados > montando o dataloader de validacao: itens=108, batch_size=4, shuffle=False, num_workers=0
[RTN] rtn/valid > inicio da validacao da epoca 24
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=31, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=37, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=27
[RTN] rtn/valid > resultado da epoca 24: loss=1.0891, PRECISION=0.7801, RECALL=0.8693, F1=0.8223, AP_TESE=0.8133, AP_VOC=0.9057, AP50=0.7572, F1_IOU50=0.7419, THRESHOLD=0.5000, PREDICTIONS=341.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8322
[RTN] rtn/ckpt > sem melhora: AP atual=0.9057, melhor=0.9093
[RTN] [TEST] Epoch [24] Test Loss: 1.0891, Time: 42.94 seconds
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 25/30; lotes=278
[RTN] rtn/treino > epoca 25/30, lote 25/278: loss=0.5752 (classification=0.2515, bbox_regression=0.3237), lr=2.11e-04
[RTN] rtn/treino > epoca 25/30, lote 50/278: loss=0.6278 (classification=0.2900, bbox_regression=0.3378), lr=2.05e-04
[RTN] rtn/treino > epoca 25/30, lote 75/278: loss=0.4695 (classification=0.1868, bbox_regression=0.2826), lr=2.00e-04
[RTN] rtn/treino > epoca 25/30, lote 100/278: loss=0.5657 (classification=0.2539, bbox_regression=0.3118), lr=1.94e-04
[RTN] rtn/treino > epoca 25/30, lote 125/278: loss=0.6557 (classification=0.3399, bbox_regression=0.3159), lr=1.89e-04
[RTN] rtn/treino > epoca 25/30, lote 150/278: loss=0.5229 (classification=0.1916, bbox_regression=0.3314), lr=1.84e-04
[RTN] rtn/treino > epoca 25/30, lote 175/278: loss=0.6009 (classification=0.2571, bbox_regression=0.3438), lr=1.78e-04
[RTN] rtn/treino > epoca 25/30, lote 200/278: loss=0.5273 (classification=0.2349, bbox_regression=0.2924), lr=1.73e-04
[RTN] rtn/treino > epoca 25/30, lote 225/278: loss=0.5992 (classification=0.2910, bbox_regression=0.3083), lr=1.68e-04
[RTN] rtn/treino > epoca 25/30, lote 250/278: loss=0.4939 (classification=0.2035, bbox_regression=0.2904), lr=1.63e-04
[RTN] rtn/treino > epoca 25/30, lote 275/278: loss=0.5306 (classification=0.2407, bbox_regression=0.2899), lr=1.58e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6009, LOSS_CLASSIFICATION=0.2960, LOSS_BBOX_REGRESSION=0.3050, BOXES=13805.0000, lotes=278/278 (nao finitos=0), lr=1.58e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] [TRAIN] Epoch [25] Training Loss: 0.6009, Time: 321.16 seconds
[RTN] rtn/dados > montando o dataloader de validacao: itens=108, batch_size=4, shuffle=False, num_workers=0
[RTN] rtn/valid > inicio da validacao da epoca 25
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=32, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=38, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] rtn/valid > resultado da epoca 25: loss=1.0798, PRECISION=0.7952, RECALL=0.8627, F1=0.8276, AP_TESE=0.8087, AP_VOC=0.9054, AP50=0.7170, F1_IOU50=0.7273, THRESHOLD=0.5000, PREDICTIONS=332.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8333
[RTN] rtn/ckpt > sem melhora: AP atual=0.9054, melhor=0.9093
[RTN] [TEST] Epoch [25] Test Loss: 1.0798, Time: 46.13 seconds
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 26/30; lotes=278
[RTN] rtn/treino > epoca 26/30, lote 25/278: loss=0.6502 (classification=0.3375, bbox_regression=0.3126), lr=1.53e-04
[RTN] rtn/treino > epoca 26/30, lote 50/278: loss=0.5373 (classification=0.2647, bbox_regression=0.2726), lr=1.48e-04
[RTN] rtn/treino > epoca 26/30, lote 75/278: loss=0.6053 (classification=0.3061, bbox_regression=0.2992), lr=1.44e-04
[RTN] rtn/treino > epoca 26/30, lote 100/278: loss=0.5363 (classification=0.2372, bbox_regression=0.2990), lr=1.39e-04
[RTN] rtn/treino > epoca 26/30, lote 125/278: loss=0.6108 (classification=0.2970, bbox_regression=0.3138), lr=1.34e-04
[RTN] rtn/treino > epoca 26/30, lote 150/278: loss=0.6926 (classification=0.3097, bbox_regression=0.3829), lr=1.30e-04
[RTN] rtn/treino > epoca 26/30, lote 175/278: loss=0.4723 (classification=0.1971, bbox_regression=0.2752), lr=1.26e-04
[RTN] rtn/treino > epoca 26/30, lote 200/278: loss=0.4938 (classification=0.2084, bbox_regression=0.2855), lr=1.21e-04
[RTN] rtn/treino > epoca 26/30, lote 225/278: loss=0.6429 (classification=0.3123, bbox_regression=0.3306), lr=1.17e-04
[RTN] rtn/treino > epoca 26/30, lote 250/278: loss=0.5376 (classification=0.2545, bbox_regression=0.2831), lr=1.13e-04
[RTN] rtn/treino > epoca 26/30, lote 275/278: loss=0.3955 (classification=0.1231, bbox_regression=0.2723), lr=1.09e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6056, LOSS_CLASSIFICATION=0.3003, LOSS_BBOX_REGRESSION=0.3054, BOXES=13917.0000, lotes=278/278 (nao finitos=0), lr=1.09e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] [TRAIN] Epoch [26] Training Loss: 0.6056, Time: 326.61 seconds
[RTN] rtn/dados > montando o dataloader de validacao: itens=108, batch_size=4, shuffle=False, num_workers=0
[RTN] rtn/valid > inicio da validacao da epoca 26
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=30, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=36, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] rtn/valid > resultado da epoca 26: loss=1.0289, PRECISION=0.7917, RECALL=0.8693, F1=0.8287, AP_TESE=0.8135, AP_VOC=0.9028, AP50=0.7265, F1_IOU50=0.7352, THRESHOLD=0.5000, PREDICTIONS=336.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8390
[RTN] rtn/ckpt > sem melhora: AP atual=0.9028, melhor=0.9093
[RTN] [TEST] Epoch [26] Test Loss: 1.0289, Time: 40.80 seconds
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 27/30; lotes=278
[RTN] rtn/treino > epoca 27/30, lote 25/278: loss=0.7055 (classification=0.3557, bbox_regression=0.3499), lr=1.05e-04
[RTN] rtn/treino > epoca 27/30, lote 50/278: loss=0.5626 (classification=0.2587, bbox_regression=0.3039), lr=1.01e-04
[RTN] rtn/treino > epoca 27/30, lote 75/278: loss=0.6528 (classification=0.3327, bbox_regression=0.3201), lr=9.72e-05
[RTN] rtn/treino > epoca 27/30, lote 100/278: loss=0.7392 (classification=0.3383, bbox_regression=0.4009), lr=9.36e-05
[RTN] rtn/treino > epoca 27/30, lote 125/278: loss=0.5426 (classification=0.2632, bbox_regression=0.2794), lr=9.00e-05
[RTN] rtn/treino > epoca 27/30, lote 150/278: loss=0.5395 (classification=0.2385, bbox_regression=0.3010), lr=8.65e-05
[RTN] rtn/treino > epoca 27/30, lote 175/278: loss=0.6282 (classification=0.3228, bbox_regression=0.3055), lr=8.31e-05
[RTN] rtn/treino > epoca 27/30, lote 200/278: loss=0.6197 (classification=0.3284, bbox_regression=0.2913), lr=7.98e-05
[RTN] rtn/treino > epoca 27/30, lote 225/278: loss=0.5906 (classification=0.2858, bbox_regression=0.3048), lr=7.66e-05
[RTN] rtn/treino > epoca 27/30, lote 250/278: loss=0.6195 (classification=0.3183, bbox_regression=0.3012), lr=7.34e-05
[RTN] rtn/treino > epoca 27/30, lote 275/278: loss=0.6637 (classification=0.3479, bbox_regression=0.3158), lr=7.04e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.5953, LOSS_CLASSIFICATION=0.2928, LOSS_BBOX_REGRESSION=0.3024, BOXES=13803.0000, lotes=278/278 (nao finitos=0), lr=7.00e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2651 MiB
[RTN] [TRAIN] Epoch [27] Training Loss: 0.5953, Time: 322.04 seconds
[RTN] rtn/dados > montando o dataloader de validacao: itens=108, batch_size=4, shuffle=False, num_workers=0
[RTN] rtn/valid > inicio da validacao da epoca 27
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=30, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=37, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/valid > resultado da epoca 27: loss=1.0846, PRECISION=0.8012, RECALL=0.8693, F1=0.8339, AP_TESE=0.8187, AP_VOC=0.9062, AP50=0.7500, F1_IOU50=0.7461, THRESHOLD=0.5000, PREDICTIONS=332.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8368
[RTN] rtn/ckpt > sem melhora: AP atual=0.9062, melhor=0.9093
[RTN] [TEST] Epoch [27] Test Loss: 1.0846, Time: 41.32 seconds
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 28/30; lotes=278
[RTN] rtn/treino > epoca 28/30, lote 25/278: loss=0.5365 (classification=0.2479, bbox_regression=0.2886), lr=6.70e-05
[RTN] rtn/treino > epoca 28/30, lote 50/278: loss=0.6756 (classification=0.3602, bbox_regression=0.3153), lr=6.42e-05
[RTN] rtn/treino > epoca 28/30, lote 75/278: loss=0.6242 (classification=0.3142, bbox_regression=0.3100), lr=6.14e-05
[RTN] rtn/treino > epoca 28/30, lote 100/278: loss=0.5521 (classification=0.2414, bbox_regression=0.3107), lr=5.87e-05
[RTN] rtn/treino > epoca 28/30, lote 125/278: loss=0.5247 (classification=0.2285, bbox_regression=0.2961), lr=5.61e-05
[RTN] rtn/treino > epoca 28/30, lote 150/278: loss=0.5235 (classification=0.2188, bbox_regression=0.3048), lr=5.35e-05
[RTN] rtn/treino > epoca 28/30, lote 175/278: loss=0.6302 (classification=0.3139, bbox_regression=0.3163), lr=5.11e-05
[RTN] rtn/treino > epoca 28/30, lote 200/278: loss=0.5940 (classification=0.3025, bbox_regression=0.2915), lr=4.88e-05
[RTN] rtn/treino > epoca 28/30, lote 225/278: loss=0.6021 (classification=0.3043, bbox_regression=0.2978), lr=4.65e-05
[RTN] rtn/treino > epoca 28/30, lote 250/278: loss=0.5854 (classification=0.2799, bbox_regression=0.3055), lr=4.43e-05
[RTN] rtn/treino > epoca 28/30, lote 275/278: loss=0.6624 (classification=0.3412, bbox_regression=0.3212), lr=4.22e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6126, LOSS_CLASSIFICATION=0.3084, LOSS_BBOX_REGRESSION=0.3042, BOXES=13845.0000, lotes=278/278 (nao finitos=0), lr=4.20e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2653 MiB
[RTN] [TRAIN] Epoch [28] Training Loss: 0.6126, Time: 319.35 seconds
[RTN] rtn/dados > montando o dataloader de validacao: itens=108, batch_size=4, shuffle=False, num_workers=0
[RTN] rtn/valid > inicio da validacao da epoca 28
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=26, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=35, acertos(IoU 0.1)=25
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/valid > resultado da epoca 28: loss=1.0400, PRECISION=0.8031, RECALL=0.8529, F1=0.8273, AP_TESE=0.8024, AP_VOC=0.9058, AP50=0.7472, F1_IOU50=0.7448, THRESHOLD=0.5000, PREDICTIONS=325.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8333
[RTN] rtn/ckpt > sem melhora: AP atual=0.9058, melhor=0.9093
[RTN] [TEST] Epoch [28] Test Loss: 1.0400, Time: 34.96 seconds
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 29/30; lotes=278
[RTN] rtn/treino > epoca 29/30, lote 25/278: loss=0.3859 (classification=0.1608, bbox_regression=0.2251), lr=4.00e-05
[RTN] rtn/treino > epoca 29/30, lote 50/278: loss=0.5391 (classification=0.2411, bbox_regression=0.2981), lr=3.81e-05
[RTN] rtn/treino > epoca 29/30, lote 75/278: loss=0.7131 (classification=0.3819, bbox_regression=0.3312), lr=3.63e-05
[RTN] rtn/treino > epoca 29/30, lote 100/278: loss=0.5857 (classification=0.2710, bbox_regression=0.3147), lr=3.46e-05
[RTN] rtn/treino > epoca 29/30, lote 125/278: loss=0.6132 (classification=0.3074, bbox_regression=0.3057), lr=3.30e-05
[RTN] rtn/treino > epoca 29/30, lote 150/278: loss=0.6675 (classification=0.3062, bbox_regression=0.3613), lr=3.15e-05
[RTN] rtn/treino > epoca 29/30, lote 175/278: loss=0.5443 (classification=0.2643, bbox_regression=0.2800), lr=3.00e-05
[RTN] rtn/treino > epoca 29/30, lote 200/278: loss=0.6880 (classification=0.3707, bbox_regression=0.3173), lr=2.87e-05
[RTN] rtn/treino > epoca 29/30, lote 225/278: loss=0.6628 (classification=0.3209, bbox_regression=0.3420), lr=2.74e-05
[RTN] rtn/treino > epoca 29/30, lote 250/278: loss=0.5115 (classification=0.2492, bbox_regression=0.2623), lr=2.63e-05
[RTN] rtn/treino > epoca 29/30, lote 275/278: loss=0.4297 (classification=0.1677, bbox_regression=0.2620), lr=2.52e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.5939, LOSS_CLASSIFICATION=0.2917, LOSS_BBOX_REGRESSION=0.3022, BOXES=13903.0000, lotes=278/278 (nao finitos=0), lr=2.51e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2653 MiB
[RTN] [TRAIN] Epoch [29] Training Loss: 0.5939, Time: 314.43 seconds
[RTN] rtn/dados > montando o dataloader de validacao: itens=108, batch_size=4, shuffle=False, num_workers=0
[RTN] rtn/valid > inicio da validacao da epoca 29
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=29, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=37, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/valid > resultado da epoca 29: loss=1.0794, PRECISION=0.7958, RECALL=0.8660, F1=0.8294, AP_TESE=0.8124, AP_VOC=0.9055, AP50=0.7446, F1_IOU50=0.7418, THRESHOLD=0.5000, PREDICTIONS=333.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8309
[RTN] rtn/ckpt > sem melhora: AP atual=0.9055, melhor=0.9093
[RTN] [TEST] Epoch [29] Test Loss: 1.0794, Time: 43.88 seconds
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 30/30; lotes=278
[RTN] rtn/treino > epoca 30/30, lote 25/278: loss=0.5733 (classification=0.2568, bbox_regression=0.3165), lr=2.41e-05
[RTN] rtn/treino > epoca 30/30, lote 50/278: loss=0.5915 (classification=0.2863, bbox_regression=0.3053), lr=2.32e-05
[RTN] rtn/treino > epoca 30/30, lote 75/278: loss=0.3993 (classification=0.1525, bbox_regression=0.2468), lr=2.24e-05
[RTN] rtn/treino > epoca 30/30, lote 100/278: loss=0.4909 (classification=0.1997, bbox_regression=0.2912), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 125/278: loss=0.6769 (classification=0.4045, bbox_regression=0.2723), lr=2.11e-05
[RTN] rtn/treino > epoca 30/30, lote 150/278: loss=0.5285 (classification=0.2321, bbox_regression=0.2964), lr=2.06e-05
[RTN] rtn/treino > epoca 30/30, lote 175/278: loss=0.6993 (classification=0.3459, bbox_regression=0.3534), lr=2.02e-05
[RTN] rtn/treino > epoca 30/30, lote 200/278: loss=0.6825 (classification=0.3308, bbox_regression=0.3518), lr=1.99e-05
[RTN] rtn/treino > epoca 30/30, lote 225/278: loss=0.6252 (classification=0.3150, bbox_regression=0.3102), lr=1.96e-05
[RTN] rtn/treino > epoca 30/30, lote 250/278: loss=0.6038 (classification=0.2738, bbox_regression=0.3300), lr=1.95e-05
[RTN] rtn/treino > epoca 30/30, lote 275/278: loss=0.5558 (classification=0.2503, bbox_regression=0.3055), lr=1.94e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.5902, LOSS_CLASSIFICATION=0.2857, LOSS_BBOX_REGRESSION=0.3045, BOXES=13880.0000, lotes=278/278 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2653 MiB
[RTN] [TRAIN] Epoch [30] Training Loss: 0.5902, Time: 321.26 seconds
[RTN] rtn/dados > montando o dataloader de validacao: itens=108, batch_size=4, shuffle=False, num_workers=0
[RTN] rtn/valid > inicio da validacao da epoca 30
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=28, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=36, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] rtn/valid > resultado da epoca 30: loss=1.0502, PRECISION=0.7952, RECALL=0.8627, F1=0.8276, AP_TESE=0.8124, AP_VOC=0.9083, AP50=0.7425, F1_IOU50=0.7398, THRESHOLD=0.5000, PREDICTIONS=332.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8377
[RTN] rtn/ckpt > sem melhora: AP atual=0.9083, melhor=0.9093
[RTN] [TEST] Epoch [30] Test Loss: 1.0502, Time: 33.01 seconds
[RTN] Model training finished
[RTN] Model weights successfully copied - /output/model_final.pt
[RTN] Finishing Centralized Training
[RTN] OK: treino final (Experiment.run) | 11160.5s
[RTN] rtn/teste > iniciando a avaliacao final do conjunto de teste
[RTN] INICIO: carregar o melhor modelo (/output/retinanet_bacilos.pt)
[RTN] rtn/ckpt > checkpoint da epoca 22 com limiar de score 0.50
[RTN] OK: carregar o melhor modelo (/output/retinanet_bacilos.pt) | 0.1s
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=20, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=41, acertos(IoU 0.1)=30
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=29
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=17, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=45, acertos(IoU 0.1)=34
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 18/40: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=20, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste 19/40: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 20/40: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 21/40: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste 22/40: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 23/40: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste 24/40: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 25/40: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 26/40: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 27/40: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=24, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=24, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=12, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=22, acertos(IoU 0.1)=19
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=25, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=29, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/teste > limiar 0.50 (tese): PRECISION=0.8546, RECALL=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369, AP50=0.7439, F1_IOU50=0.7661, THRESHOLD=0.5000, PREDICTIONS=626.0000, GROUND_TRUTH=614.0000
[RTN] rtn/teste > alvo da tese (Exp. 8.1, Faster R-CNN + particao): PRECISION=0.8769, RECALL=0.9341, F1=0.9046, AP=0.8664
[RTN] rtn/teste > metricas finais: {'PRECISION': 0.854632587859425, 'RECALL': 0.8713355048859935, 'F1': 0.8629032258064517, 'AP_TESE': 0.8426627253627654, 'AP_VOC': 0.9368780342544426, 'AP50': 0.7438769565937376, 'F1_IOU50': 0.7661290322580645, 'THRESHOLD': 0.5, 'PREDICTIONS': 626.0, 'GROUND_TRUTH': 614.0}
[RTN] rtn/run > metricas no conjunto de teste: {'PRECISION': 0.854632587859425, 'RECALL': 0.8713355048859935, 'F1': 0.8629032258064517, 'AP_TESE': 0.8426627253627654, 'AP_VOC': 0.9368780342544426, 'AP50': 0.7438769565937376, 'F1_IOU50': 0.7661290322580645, 'THRESHOLD': 0.5, 'PREDICTIONS': 626.0, 'GROUND_TRUTH': 614.0}
[RTN] rtn/teste > referencia RetinaNet da tese (Thales, dataset-2/3): P=0.9078/0.9285, R=0.5002/0.5314, F1=0.6447/0.6748, AP=0.4707/0.5040
[RTN] rtn/run > execucao finalizada
[volcanopy] Job finished.
