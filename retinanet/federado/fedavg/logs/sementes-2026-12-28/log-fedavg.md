[RTN] sementes > 5 sementes [42, 43, 44, 45, 46], split fixo=42, saida=/output/seed_<s>
[RTN] sementes > ===== semente 42 (1/5) =====
[RTN] rtn/run > experimento federado: retinanet-fedavg
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fedavg-3/input codigo=/nfs/tmp/bernardozschaber/fedavg-3/input output=/output/seed_42
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fedavg', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_42', 'RETINA_SEED': '42', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=42, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 54 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/Annotation.csv (113694 bytes)
[RTN] rtn/dados > csv interpretado: 3145 linhas; colunas=['filename', 'xmin', 'ymin', 'xmax', 'ymax', 'label']
[RTN] rtn/dados > rotulos presentes: {'bacillus': 2941, 'cluster': 204}; o detector e de uma classe, entao todos contam como objeto positivo
[RTN] rtn/dados > anotacoes validas: 3145 caixas em 200 imagens; duplicatas removidas=0
[RTN] rtn/dados > tamanho das caixas (px originais, sqrt(area)): p10=51.4, mediana=72.3, p90=116.5; largura mediana=71.0, altura mediana=78.0
[RTN] rtn/dados > escala das imagens: 0.5533 (automatica (bacilo mediano -> 40 px)); bacilo mediano passa a ter ~40.0 px
[RTN] OK: ler o Annotation.csv | 0.0s
[RTN] INICIO: validar e carregar as imagens anotadas
[RTN] rtn/dados > imagem excluida por configuracao: S4F18.jpg
[RTN] rtn/dados > conferindo a leitura de 199 imagens anotadas
[RTN] rtn/dados > tamanho original das imagens: largura 794-2560, altura 797-2557
[RTN] rtn/dados > validacao das imagens concluida: legiveis=199, ignoradas=0; cache em RAM=589 MiB (199 imagens)
[RTN] OK: validar e carregar as imagens anotadas | 6.4s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.1s
[RTN] OK: construcao do Dataset | 6.5s
[RTN] INICIO: montar servidor e clientes
[RTN] rtn/modelo > iniciando a construcao do retinanet R50-FPN v2
[RTN] rtn/modelo > backbone pre-treinado COCO: True
[RTN] INICIO: carregar o detector e o backbone ResNet-50
Downloading: "https://download.pytorch.org/models/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth" to /root/.cache/torch/hub/checkpoints/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth

0.1%
0.2%
0.3%
0.3%
0.4%
0.5%
0.6%
0.7%
0.8%
0.9%
0.9%
1.0%
1.1%
1.2%
1.3%
1.4%
1.5%
1.5%
1.6%
1.7%
1.8%
1.9%
2.0%
2.1%
2.1%
2.2%
2.3%
2.4%
2.5%
2.6%
2.7%
2.7%
2.8%
2.9%
3.0%
3.1%
3.2%
3.3%
3.3%
3.4%
3.5%
3.6%
3.7%
3.8%
3.9%
3.9%
4.0%
4.1%
4.2%
4.3%
4.4%
4.5%
4.5%
4.6%
4.7%
4.8%
4.9%
5.0%
5.1%
5.1%
5.2%
5.3%
5.4%
5.5%
5.6%
5.6%
5.7%
5.8%
5.9%
6.0%
6.1%
6.2%
6.2%
6.3%
6.4%
6.5%
6.6%
6.7%
6.8%
6.8%
6.9%
7.0%
7.1%
7.2%
7.3%
7.4%
7.4%
7.5%
7.6%
7.7%
7.8%
7.9%
8.0%
8.0%
8.1%
8.2%
8.3%
8.4%
8.5%
8.6%
8.6%
8.7%
8.8%
8.9%
9.0%
9.1%
9.2%
9.2%
9.3%
9.4%
9.5%
9.6%
9.7%
9.8%
9.8%
9.9%
10.0%
10.1%
10.2%
10.3%
10.4%
10.4%
10.5%
10.6%
10.7%
10.8%
10.9%
11.0%
11.0%
11.1%
11.2%
11.3%
11.4%
11.5%
11.6%
11.6%
11.7%
11.8%
11.9%
12.0%
12.1%
12.2%
12.2%
12.3%
12.4%
12.5%
12.6%
12.7%
12.8%
12.8%
12.9%
13.0%
13.1%
13.2%
13.3%
13.4%
13.4%
13.5%
13.6%
13.7%
13.8%
13.9%
14.0%
14.0%
14.1%
14.2%
14.3%
14.4%
14.5%
14.6%
14.6%
14.7%
14.8%
14.9%
15.0%
15.1%
15.2%
15.2%
15.3%
15.4%
15.5%
15.6%
15.7%
15.7%
15.8%
15.9%
16.0%
16.1%
16.2%
16.3%
16.3%
16.4%
16.5%
16.6%
16.7%
16.8%
16.9%
16.9%
17.0%
17.1%
17.2%
17.3%
17.4%
17.5%
17.5%
17.6%
17.7%
17.8%
17.9%
18.0%
18.1%
18.1%
18.2%
18.3%
18.4%
18.5%
18.6%
18.7%
18.7%
18.8%
18.9%
19.0%
19.1%
19.2%
19.3%
19.3%
19.4%
19.5%
19.6%
19.7%
19.8%
19.9%
19.9%
20.0%
20.1%
20.2%
20.3%
20.4%
20.5%
20.5%
20.6%
20.7%
20.8%
20.9%
21.0%
21.1%
21.1%
21.2%
21.3%
21.4%
21.5%
21.6%
21.7%
21.7%
21.8%
21.9%
22.0%
22.1%
22.2%
22.3%
22.3%
22.4%
22.5%
22.6%
22.7%
22.8%
22.9%
22.9%
23.0%
23.1%
23.2%
23.3%
23.4%
23.5%
23.5%
23.6%
23.7%
23.8%
23.9%
24.0%
24.1%
24.1%
24.2%
24.3%
24.4%
24.5%
24.6%
24.7%
24.7%
24.8%
24.9%
25.0%
25.1%
25.2%
25.3%
25.3%
25.4%
25.5%
25.6%
25.7%
25.8%
25.8%
25.9%
26.0%
26.1%
26.2%
26.3%
26.4%
26.4%
26.5%
26.6%
26.7%
26.8%
26.9%
27.0%
27.0%
27.1%
27.2%
27.3%
27.4%
27.5%
27.6%
27.6%
27.7%
27.8%
27.9%
28.0%
28.1%
28.2%
28.2%
28.3%
28.4%
28.5%
28.6%
28.7%
28.8%
28.8%
28.9%
29.0%
29.1%
29.2%
29.3%
29.4%
29.4%
29.5%
29.6%
29.7%
29.8%
29.9%
30.0%
30.0%
30.1%
30.2%
30.3%
30.4%
30.5%
30.6%
30.6%
30.7%
30.8%
30.9%
31.0%
31.1%
31.2%
31.2%
31.3%
31.4%
31.5%
31.6%
31.7%
31.8%
31.8%
31.9%
32.0%
32.1%
32.2%
32.3%
32.4%
32.4%
32.5%
32.6%
32.7%
32.8%
32.9%
33.0%
33.0%
33.1%
33.2%
33.3%
33.4%
33.5%
33.6%
33.6%
33.7%
33.8%
33.9%
34.0%
34.1%
34.2%
34.2%
34.3%
34.4%
34.5%
34.6%
34.7%
34.8%
34.8%
34.9%
35.0%
35.1%
35.2%
35.3%
35.4%
35.4%
35.5%
35.6%
35.7%
35.8%
35.9%
35.9%
36.0%
36.1%
36.2%
36.3%
36.4%
36.5%
36.5%
36.6%
36.7%
36.8%
36.9%
37.0%
37.1%
37.1%
37.2%
37.3%
37.4%
37.5%
37.6%
37.7%
37.7%
37.8%
37.9%
38.0%
38.1%
38.2%
38.3%
38.3%
38.4%
38.5%
38.6%
38.7%
38.8%
38.9%
38.9%
39.0%
39.1%
39.2%
39.3%
39.4%
39.5%
39.5%
39.6%
39.7%
39.8%
39.9%
40.0%
40.1%
40.1%
40.2%
40.3%
40.4%
40.5%
40.6%
40.7%
40.7%
40.8%
40.9%
41.0%
41.1%
41.2%
41.3%
41.3%
41.4%
41.5%
41.6%
41.7%
41.8%
41.9%
41.9%
42.0%
42.1%
42.2%
42.3%
42.4%
42.5%
42.5%
42.6%
42.7%
42.8%
42.9%
43.0%
43.1%
43.1%
43.2%
43.3%
43.4%
43.5%
43.6%
43.7%
43.7%
43.8%
43.9%
44.0%
44.1%
44.2%
44.3%
44.3%
44.4%
44.5%
44.6%
44.7%
44.8%
44.9%
44.9%
45.0%
45.1%
45.2%
45.3%
45.4%
45.5%
45.5%
45.6%
45.7%
45.8%
45.9%
46.0%
46.0%
46.1%
46.2%
46.3%
46.4%
46.5%
46.6%
46.6%
46.7%
46.8%
46.9%
47.0%
47.1%
47.2%
47.2%
47.3%
47.4%
47.5%
47.6%
47.7%
47.8%
47.8%
47.9%
48.0%
48.1%
48.2%
48.3%
48.4%
48.4%
48.5%
48.6%
48.7%
48.8%
48.9%
49.0%
49.0%
49.1%
49.2%
49.3%
49.4%
49.5%
49.6%
49.6%
49.7%
49.8%
49.9%
50.0%
50.1%
50.2%
50.2%
50.3%
50.4%
50.5%
50.6%
50.7%
50.8%
50.8%
50.9%
51.0%
51.1%
51.2%
51.3%
51.4%
51.4%
51.5%
51.6%
51.7%
51.8%
51.9%
52.0%
52.0%
52.1%
52.2%
52.3%
52.4%
52.5%
52.6%
52.6%
52.7%
52.8%
52.9%
53.0%
53.1%
53.2%
53.2%
53.3%
53.4%
53.5%
53.6%
53.7%
53.8%
53.8%
53.9%
54.0%
54.1%
54.2%
54.3%
54.4%
54.4%
54.5%
54.6%
54.7%
54.8%
54.9%
55.0%
55.0%
55.1%
55.2%
55.3%
55.4%
55.5%
55.6%
55.6%
55.7%
55.8%
55.9%
56.0%
56.1%
56.2%
56.2%
56.3%
56.4%
56.5%
56.6%
56.7%
56.7%
56.8%
56.9%
57.0%
57.1%
57.2%
57.3%
57.3%
57.4%
57.5%
57.6%
57.7%
57.8%
57.9%
57.9%
58.0%
58.1%
58.2%
58.3%
58.4%
58.5%
58.5%
58.6%
58.7%
58.8%
58.9%
59.0%
59.1%
59.1%
59.2%
59.3%
59.4%
59.5%
59.6%
59.7%
59.7%
59.8%
59.9%
60.0%
60.1%
60.2%
60.3%
60.3%
60.4%
60.5%
60.6%
60.7%
60.8%
60.9%
60.9%
61.0%
61.1%
61.2%
61.3%
61.4%
61.5%
61.5%
61.6%
61.7%
61.8%
61.9%
62.0%
62.1%
62.1%
62.2%
62.3%
62.4%
62.5%
62.6%
62.7%
62.7%
62.8%
62.9%
63.0%
63.1%
63.2%
63.3%
63.3%
63.4%
63.5%
63.6%
63.7%
63.8%
63.9%
63.9%
64.0%
64.1%
64.2%
64.3%
64.4%
64.5%
64.5%
64.6%
64.7%
64.8%
64.9%
65.0%
65.1%
65.1%
65.2%
65.3%
65.4%
65.5%
65.6%
65.7%
65.7%
65.8%
65.9%
66.0%
66.1%
66.2%
66.3%
66.3%
66.4%
66.5%
66.6%
66.7%
66.8%
66.8%
66.9%
67.0%
67.1%
67.2%
67.3%
67.4%
67.4%
67.5%
67.6%
67.7%
67.8%
67.9%
68.0%
68.0%
68.1%
68.2%
68.3%
68.4%
68.5%
68.6%
68.6%
68.7%
68.8%
68.9%
69.0%
69.1%
69.2%
69.2%
69.3%
69.4%
69.5%
69.6%
69.7%
69.8%
69.8%
69.9%
70.0%
70.1%
70.2%
70.3%
70.4%
70.4%
70.5%
70.6%
70.7%
70.8%
70.9%
71.0%
71.0%
71.1%
71.2%
71.3%
71.4%
71.5%
71.6%
71.6%
71.7%
71.8%
71.9%
72.0%
72.1%
72.2%
72.2%
72.3%
72.4%
72.5%
72.6%
72.7%
72.8%
72.8%
72.9%
73.0%
73.1%
73.2%
73.3%
73.4%
73.4%
73.5%
73.6%
73.7%
73.8%
73.9%
74.0%
74.0%
74.1%
74.2%
74.3%
74.4%
74.5%
74.6%
74.6%
74.7%
74.8%
74.9%
75.0%
75.1%
75.2%
75.2%
75.3%
75.4%
75.5%
75.6%
75.7%
75.8%
75.8%
75.9%
76.0%
76.1%
76.2%
76.3%
76.4%
76.4%
76.5%
76.6%
76.7%
76.8%
76.9%
76.9%
77.0%
77.1%
77.2%
77.3%
77.4%
77.5%
77.5%
77.6%
77.7%
77.8%
77.9%
78.0%
78.1%
78.1%
78.2%
78.3%
78.4%
78.5%
78.6%
78.7%
78.7%
78.8%
78.9%
79.0%
79.1%
79.2%
79.3%
79.3%
79.4%
79.5%
79.6%
79.7%
79.8%
79.9%
79.9%
80.0%
80.1%
80.2%
80.3%
80.4%
80.5%
80.5%
80.6%
80.7%
80.8%
80.9%
81.0%
81.1%
81.1%
81.2%
81.3%
81.4%
81.5%
81.6%
81.7%
81.7%
81.8%
81.9%
82.0%
82.1%
82.2%
82.3%
82.3%
82.4%
82.5%
82.6%
82.7%
82.8%
82.9%
82.9%
83.0%
83.1%
83.2%
83.3%
83.4%
83.5%
83.5%
83.6%
83.7%
83.8%
83.9%
84.0%
84.1%
84.1%
84.2%
84.3%
84.4%
84.5%
84.6%
84.7%
84.7%
84.8%
84.9%
85.0%
85.1%
85.2%
85.3%
85.3%
85.4%
85.5%
85.6%
85.7%
85.8%
85.9%
85.9%
86.0%
86.1%
86.2%
86.3%
86.4%
86.5%
86.5%
86.6%
86.7%
86.8%
86.9%
87.0%
87.0%
87.1%
87.2%
87.3%
87.4%
87.5%
87.6%
87.6%
87.7%
87.8%
87.9%
88.0%
88.1%
88.2%
88.2%
88.3%
88.4%
88.5%
88.6%
88.7%
88.8%
88.8%
88.9%
89.0%
89.1%
89.2%
89.3%
89.4%
89.4%
89.5%
89.6%
89.7%
89.8%
89.9%
90.0%
90.0%
90.1%
90.2%
90.3%
90.4%
90.5%
90.6%
90.6%
90.7%
90.8%
90.9%
91.0%
91.1%
91.2%
91.2%
91.3%
91.4%
91.5%
91.6%
91.7%
91.8%
91.8%
91.9%
92.0%
92.1%
92.2%
92.3%
92.4%
92.4%
92.5%
92.6%
92.7%
92.8%
92.9%
93.0%
93.0%
93.1%
93.2%
93.3%
93.4%
93.5%
93.6%
93.6%
93.7%
93.8%
93.9%
94.0%
94.1%
94.2%
94.2%
94.3%
94.4%
94.5%
94.6%
94.7%
94.8%
94.8%
94.9%
95.0%
95.1%
95.2%
95.3%
95.4%
95.4%
95.5%
95.6%
95.7%
95.8%
95.9%
96.0%
96.0%
96.1%
96.2%
96.3%
96.4%
96.5%
96.6%
96.6%
96.7%
96.8%
96.9%
97.0%
97.1%
97.1%
97.2%
97.3%
97.4%
97.5%
97.6%
97.7%
97.7%
97.8%
97.9%
98.0%
98.1%
98.2%
98.3%
98.3%
98.4%
98.5%
98.6%
98.7%
98.8%
98.9%
98.9%
99.0%
99.1%
99.2%
99.3%
99.4%
99.5%
99.5%
99.6%
99.7%
99.8%
99.9%
100.0%
100.0%
[RTN] OK: carregar o detector e o backbone ResNet-50 | 5.0s
[RTN] INICIO: ajustar ancoras e cabeca de classificacao
[RTN] OK: ajustar ancoras e cabeca de classificacao | 0.0s
[RTN] rtn/modelo > ancoras: ((16, 20, 25), (32, 40, 51), (64, 81, 102), (128, 161, 203), (256, 323, 406)); classes=2 (inclui o fundo); camadas treinaveis do backbone=5
[RTN] rtn/modelo > entrada fixa em 640x640; score_thresh=0.05, nms_thresh=0.3, detections_per_img=300
[RTN] rtn/modelo > parametros: total=36,352,630, treinaveis=36,352,630
[RTN] rtn/modelo > construcao concluida
[RTN] rtn/exp > experimento centralizado criado
[RTN] rtn/exp > dispositivo selecionado: cuda
[RTN] rtn/exp > gpu: NVIDIA H200 MIG 1g.18gb; CUDA=12.6
[RTN] rtn/exp > treinamento: epochs=30, lr=0.0019415041246955004, momentum=0.9481744067950815, weight_decay=0.0003462732784236152, warmup=300 passos + cosseno, grad_clip=5.0
[RTN] rtn/exp > avaliacao (protocolo da tese): IoU=0.1, limiar de score=0.5, NMS entre ladrilhos=0.25
[RTN] rtn/exp > checkpoint: /output/seed_42/retinanet_bacilos.pt
[RTN] fl/srv > estrategia=fedavg; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.6 MB (362/362 tensores; BatchNorm: 265 tensores, agregados)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.4s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 08:36:57] offline tracker init
[codecarbon WARNING @ 08:36:57] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fedavg-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_42/tracker
[RTN] OK: montar servidor e clientes | 7.5s
[RTN] INICIO: treino federado (fedavg)
[RTN] fl/srv > INICIO: fedavg, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[19, 18, 12, 14]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fedavg-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.5871 (classification=1.9732, bbox_regression=0.6139), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.4706, LOSS_CLASSIFICATION=1.8583, LOSS_BBOX_REGRESSION=0.6123, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2548 MiB
[RTN] tracker > rodada 1 cliente 0: treino=7.2s (7.2s/epoca), VRAM pico=2548 MiB, RAM pico=3397 MiB, energia GPU=1154 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[20, 20, 12, 4]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=3.0221 (classification=2.4319, bbox_regression=0.5902), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.7438, LOSS_CLASSIFICATION=2.1468, LOSS_BBOX_REGRESSION=0.5969, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2587 MiB
[RTN] tracker > rodada 1 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2587 MiB, RAM pico=3442 MiB, energia GPU=949 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[0, 3, 9, 26]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.4491 (classification=1.8689, bbox_regression=0.5802), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=1.9782 (classification=1.4149, bbox_regression=0.5633), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.5343, LOSS_CLASSIFICATION=1.9411, LOSS_BBOX_REGRESSION=0.5932, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2633 MiB
[RTN] tracker > rodada 1 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2633 MiB, RAM pico=3543 MiB, energia GPU=1701 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[1, 2, 2, 13]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=2.6367 (classification=2.0337, bbox_regression=0.6030), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.4660 (classification=1.8578, bbox_regression=0.6082), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.9626, LOSS_CLASSIFICATION=2.3780, LOSS_BBOX_REGRESSION=0.5847, BOXES=850.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2533 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2533 MiB, RAM pico=3658 MiB, energia GPU=1586 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[28, 10, 4, 2]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=3.1310 (classification=2.5120, bbox_regression=0.6190), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=2.2839 (classification=1.6722, bbox_regression=0.6118), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.5806, LOSS_CLASSIFICATION=1.9706, LOSS_BBOX_REGRESSION=0.6100, BOXES=3209.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2646 MiB
[RTN] tracker > rodada 1 cliente 4: treino=8.9s (8.9s/epoca), VRAM pico=2646 MiB, RAM pico=3924 MiB, energia GPU=1481 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.05s, RAM pico=3920 MiB (+140; modelos em memoria=972 MiB), comunicacao acumulada=1.46 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=5, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] fl/valid > rodada 1: PRECISION=0.4348, RECALL=0.0980, F1=0.1600, AP_TESE=0.0471, AP_VOC=0.2357, AP50=0.0401, F1_IOU50=0.0693, THRESHOLD=0.5000, PREDICTIONS=69.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.3000, F1_BEST_THRESHOLD=0.3253
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.2357 na rodada 1; limiar escolhido=0.30
[RTN] fl/srv > rodada 1/30 concluida em 45s; loss_treino=2.6653, F1_val=0.1600, AP_VOC_val=0.2357
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.2993 (classification=0.6939, bbox_regression=0.6055), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.3753, LOSS_CLASSIFICATION=0.7758, LOSS_BBOX_REGRESSION=0.5996, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2546 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.2s (6.2s/epoca), VRAM pico=2546 MiB, RAM pico=4715 MiB, energia GPU=1024 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.6127 (classification=1.0219, bbox_regression=0.5908), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.6296, LOSS_CLASSIFICATION=1.0423, LOSS_BBOX_REGRESSION=0.5873, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2585 MiB
[RTN] tracker > rodada 2 cliente 1: treino=5.7s (5.7s/epoca), VRAM pico=2585 MiB, RAM pico=4598 MiB, energia GPU=938 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.8485 (classification=1.2611, bbox_regression=0.5874), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=4.3911 (classification=3.9714, bbox_regression=0.4197), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.8585, LOSS_CLASSIFICATION=1.2924, LOSS_BBOX_REGRESSION=0.5661, BOXES=5752.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2640 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.1s (10.1s/epoca), VRAM pico=2640 MiB, RAM pico=4739 MiB, energia GPU=1684 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=1.9850 (classification=1.3924, bbox_regression=0.5926), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=1.6560 (classification=1.0219, bbox_regression=0.6341), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.0389, LOSS_CLASSIFICATION=1.4597, LOSS_BBOX_REGRESSION=0.5792, BOXES=863.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2519 MiB
[RTN] tracker > rodada 2 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2519 MiB, RAM pico=4868 MiB, energia GPU=1617 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=1.8411 (classification=1.2410, bbox_regression=0.6001), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=4.0158 (classification=3.5973, bbox_regression=0.4185), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.0813, LOSS_CLASSIFICATION=1.4954, LOSS_BBOX_REGRESSION=0.5859, BOXES=3202.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2645 MiB
[RTN] tracker > rodada 2 cliente 4: treino=9.0s (8.9s/epoca), VRAM pico=2645 MiB, RAM pico=5053 MiB, energia GPU=1483 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.04s, RAM pico=5082 MiB (+140; modelos em memoria=972 MiB), comunicacao acumulada=2.91 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=34, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=26, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=60, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=12, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=25, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=24, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=25, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=70, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=26, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=39, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=35, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=57, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=41, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=24, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=91, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=21, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 2: PRECISION=0.3191, RECALL=0.6830, F1=0.4350, AP_TESE=0.4161, AP_VOC=0.5364, AP50=0.1769, F1_IOU50=0.2164, THRESHOLD=0.5000, PREDICTIONS=655.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.7500, F1_BEST_THRESHOLD=0.5224
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.2357 -> 0.5364 na rodada 2; limiar escolhido=0.75
[RTN] fl/srv > rodada 2/30 concluida em 44s; loss_treino=1.8468, F1_val=0.4350, AP_VOC_val=0.5364
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.2498 (classification=0.6870, bbox_regression=0.5628), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1260, LOSS_CLASSIFICATION=0.5567, LOSS_BBOX_REGRESSION=0.5692, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2548 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5473 MiB, energia GPU=1065 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.3322 (classification=0.7523, bbox_regression=0.5799), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4058, LOSS_CLASSIFICATION=0.8363, LOSS_BBOX_REGRESSION=0.5695, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2589 MiB
[RTN] tracker > rodada 3 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2589 MiB, RAM pico=5463 MiB, energia GPU=965 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=1.5403 (classification=0.9721, bbox_regression=0.5681), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.3490 (classification=0.8123, bbox_regression=0.5368), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4941, LOSS_CLASSIFICATION=0.9473, LOSS_BBOX_REGRESSION=0.5468, BOXES=5798.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2638 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2638 MiB, RAM pico=5481 MiB, energia GPU=1720 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=1.6242 (classification=1.0728, bbox_regression=0.5514), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=1.2915 (classification=0.7140, bbox_regression=0.5775), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.6409, LOSS_CLASSIFICATION=1.0933, LOSS_BBOX_REGRESSION=0.5476, BOXES=863.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2527 MiB
[RTN] tracker > rodada 3 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2527 MiB, RAM pico=5449 MiB, energia GPU=1610 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.4062 (classification=0.8328, bbox_regression=0.5734), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.0818 (classification=0.5324, bbox_regression=0.5495), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.3373, LOSS_CLASSIFICATION=0.7691, LOSS_BBOX_REGRESSION=0.5682, BOXES=3191.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2638 MiB
[RTN] tracker > rodada 3 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2638 MiB, RAM pico=5432 MiB, energia GPU=1544 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.04s, RAM pico=5316 MiB (+116; modelos em memoria=972 MiB), comunicacao acumulada=4.37 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=28, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=24, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=23, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=44, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=18, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=24, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=18, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=31, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=26, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=60, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=17, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=33, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=35, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=49, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=24, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=28, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=78, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] fl/valid > rodada 3: PRECISION=0.3950, RECALL=0.7680, F1=0.5216, AP_TESE=0.5625, AP_VOC=0.6711, AP50=0.2680, F1_IOU50=0.2908, THRESHOLD=0.5000, PREDICTIONS=595.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.7500, F1_BEST_THRESHOLD=0.6298
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.5364 -> 0.6711 na rodada 3; limiar escolhido=0.75
[RTN] fl/srv > rodada 3/30 concluida em 45s; loss_treino=1.4263, F1_val=0.5216, AP_VOC_val=0.6711
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=1.0765 (classification=0.5375, bbox_regression=0.5390), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0701, LOSS_CLASSIFICATION=0.5317, LOSS_BBOX_REGRESSION=0.5384, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5694 MiB, energia GPU=1066 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.0893 (classification=0.5481, bbox_regression=0.5413), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2357, LOSS_CLASSIFICATION=0.6913, LOSS_BBOX_REGRESSION=0.5444, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2587 MiB
[RTN] tracker > rodada 4 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2587 MiB, RAM pico=5651 MiB, energia GPU=955 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.4259 (classification=0.8908, bbox_regression=0.5350), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.2117 (classification=0.6832, bbox_regression=0.5286), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.3288, LOSS_CLASSIFICATION=0.7994, LOSS_BBOX_REGRESSION=0.5294, BOXES=5799.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 4 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2639 MiB, RAM pico=5656 MiB, energia GPU=1737 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=1.1874 (classification=0.6522, bbox_regression=0.5353), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=0.9448 (classification=0.4038, bbox_regression=0.5409), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.5777, LOSS_CLASSIFICATION=1.0676, LOSS_BBOX_REGRESSION=0.5101, BOXES=812.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2520 MiB
[RTN] tracker > rodada 4 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2520 MiB, RAM pico=5670 MiB, energia GPU=1578 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
/nfs/tmp/bernardozschaber/fedavg-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.1756 (classification=0.6399, bbox_regression=0.5357), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=1.0678 (classification=0.5448, bbox_regression=0.5230), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.3641, LOSS_CLASSIFICATION=0.8417, LOSS_BBOX_REGRESSION=0.5224, BOXES=3226.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2647 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2647 MiB, RAM pico=5645 MiB, energia GPU=1522 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.05s, RAM pico=5332 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=5.82 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=26, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=37, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=29, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=14, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=44, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] fl/valid > rodada 4: PRECISION=0.6401, RECALL=0.7614, F1=0.6955, AP_TESE=0.6398, AP_VOC=0.7636, AP50=0.3007, F1_IOU50=0.3940, THRESHOLD=0.5000, PREDICTIONS=364.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.7154
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6711 -> 0.7636 na rodada 4; limiar escolhido=0.55
[RTN] fl/srv > rodada 4/30 concluida em 44s; loss_treino=1.3440, F1_val=0.6955, AP_VOC_val=0.7636
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=0.9678 (classification=0.4595, bbox_regression=0.5083), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9761, LOSS_CLASSIFICATION=0.4662, LOSS_BBOX_REGRESSION=0.5099, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2548 MiB
[RTN] tracker > rodada 5 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5703 MiB, energia GPU=1050 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=1.2605 (classification=0.7302, bbox_regression=0.5302), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1953, LOSS_CLASSIFICATION=0.6692, LOSS_BBOX_REGRESSION=0.5261, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 5 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2588 MiB, RAM pico=5694 MiB, energia GPU=976 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.2604 (classification=0.7391, bbox_regression=0.5213), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.2744 (classification=0.7611, bbox_regression=0.5133), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1894, LOSS_CLASSIFICATION=0.6797, LOSS_BBOX_REGRESSION=0.5097, BOXES=5828.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2631 MiB
[RTN] tracker > rodada 5 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2631 MiB, RAM pico=5738 MiB, energia GPU=1763 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=1.0737 (classification=0.5643, bbox_regression=0.5093), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=2.3431 (classification=1.8927, bbox_regression=0.4504), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.0716, LOSS_CLASSIFICATION=0.6029, LOSS_BBOX_REGRESSION=0.4687, BOXES=828.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2528 MiB
[RTN] tracker > rodada 5 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2528 MiB, RAM pico=5667 MiB, energia GPU=1604 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=0.9362 (classification=0.4502, bbox_regression=0.4861), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=1.0426 (classification=0.5403, bbox_regression=0.5023), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1885, LOSS_CLASSIFICATION=0.6858, LOSS_BBOX_REGRESSION=0.5027, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2647 MiB
[RTN] tracker > rodada 5 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2647 MiB, RAM pico=5606 MiB, energia GPU=1535 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.05s, RAM pico=5340 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=7.28 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=26, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=31, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=10, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=38, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=17, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=46, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=23
[RTN] fl/valid > rodada 5: PRECISION=0.6429, RECALL=0.8235, F1=0.7221, AP_TESE=0.7265, AP_VOC=0.8192, AP50=0.3478, F1_IOU50=0.4441, THRESHOLD=0.5000, PREDICTIONS=392.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.7504
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7636 -> 0.8192 na rodada 5; limiar escolhido=0.60
[RTN] fl/srv > rodada 5/30 concluida em 45s; loss_treino=1.1298, F1_val=0.7221, AP_VOC_val=0.8192
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=0.8996 (classification=0.4065, bbox_regression=0.4931), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9406, LOSS_CLASSIFICATION=0.4547, LOSS_BBOX_REGRESSION=0.4859, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 6 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5690 MiB, energia GPU=1050 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=1.0677 (classification=0.5683, bbox_regression=0.4993), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1495, LOSS_CLASSIFICATION=0.6431, LOSS_BBOX_REGRESSION=0.5064, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 6 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2593 MiB, RAM pico=5605 MiB, energia GPU=966 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=0.9261 (classification=0.4463, bbox_regression=0.4798), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.1540 (classification=0.6667, bbox_regression=0.4873), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1720, LOSS_CLASSIFICATION=0.6832, LOSS_BBOX_REGRESSION=0.4888, BOXES=5805.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2639 MiB, RAM pico=5682 MiB, energia GPU=1724 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=1.1072 (classification=0.6066, bbox_regression=0.5006), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=0.9827 (classification=0.4923, bbox_regression=0.4904), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0799, LOSS_CLASSIFICATION=0.6314, LOSS_BBOX_REGRESSION=0.4485, BOXES=830.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2528 MiB
[RTN] tracker > rodada 6 cliente 3: treino=9.4s (9.4s/epoca), VRAM pico=2528 MiB, RAM pico=5613 MiB, energia GPU=1578 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=0.9755 (classification=0.5038, bbox_regression=0.4717), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=0.9343 (classification=0.4601, bbox_regression=0.4742), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0594, LOSS_CLASSIFICATION=0.5751, LOSS_BBOX_REGRESSION=0.4843, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2652 MiB, RAM pico=5668 MiB, energia GPU=1531 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.05s, RAM pico=5353 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=8.74 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=24, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=31, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=33, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=24, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=48, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=24, acertos(IoU 0.1)=22
[RTN] fl/valid > rodada 6: PRECISION=0.7516, RECALL=0.7908, F1=0.7707, AP_TESE=0.7295, AP_VOC=0.8431, AP50=0.4056, F1_IOU50=0.5287, THRESHOLD=0.5000, PREDICTIONS=322.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.7848
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8192 -> 0.8431 na rodada 6; limiar escolhido=0.60
[RTN] fl/srv > rodada 6/30 concluida em 45s; loss_treino=1.0870, F1_val=0.7707, AP_VOC_val=0.8431
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.8269 (classification=0.3785, bbox_regression=0.4485), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8750, LOSS_CLASSIFICATION=0.4163, LOSS_BBOX_REGRESSION=0.4587, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5703 MiB, energia GPU=1061 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=0.9778 (classification=0.4957, bbox_regression=0.4820), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0711, LOSS_CLASSIFICATION=0.5872, LOSS_BBOX_REGRESSION=0.4839, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 7 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2589 MiB, RAM pico=5698 MiB, energia GPU=954 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=1.0335 (classification=0.5534, bbox_regression=0.4801), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=1.0535 (classification=0.5817, bbox_regression=0.4718), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0443, LOSS_CLASSIFICATION=0.5752, LOSS_BBOX_REGRESSION=0.4691, BOXES=5789.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 7 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2638 MiB, RAM pico=5694 MiB, energia GPU=1737 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=0.7493 (classification=0.3032, bbox_regression=0.4461), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=0.8185 (classification=0.3848, bbox_regression=0.4337), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9498, LOSS_CLASSIFICATION=0.5320, LOSS_BBOX_REGRESSION=0.4178, BOXES=837.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 7 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2524 MiB, RAM pico=5627 MiB, energia GPU=1604 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=0.8712 (classification=0.4061, bbox_regression=0.4652), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=1.2429 (classification=0.8030, bbox_regression=0.4399), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9208, LOSS_CLASSIFICATION=0.4655, LOSS_BBOX_REGRESSION=0.4553, BOXES=3235.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2645 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2645 MiB, RAM pico=5627 MiB, energia GPU=1510 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.04s, RAM pico=5356 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=10.19 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=33, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=45, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 7: PRECISION=0.6897, RECALL=0.8791, F1=0.7730, AP_TESE=0.7996, AP_VOC=0.8681, AP50=0.4801, F1_IOU50=0.5661, THRESHOLD=0.5000, PREDICTIONS=390.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8129
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8431 -> 0.8681 na rodada 7; limiar escolhido=0.60
[RTN] fl/srv > rodada 7/30 concluida em 44s; loss_treino=0.9724, F1_val=0.7730, AP_VOC_val=0.8681
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.7915 (classification=0.3490, bbox_regression=0.4425), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8334, LOSS_CLASSIFICATION=0.3970, LOSS_BBOX_REGRESSION=0.4364, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 8 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5711 MiB, energia GPU=1062 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=0.9484 (classification=0.4920, bbox_regression=0.4564), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0379, LOSS_CLASSIFICATION=0.5738, LOSS_BBOX_REGRESSION=0.4641, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 8 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2593 MiB, RAM pico=5647 MiB, energia GPU=976 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=1.0357 (classification=0.5655, bbox_regression=0.4702), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=0.9859 (classification=0.5410, bbox_regression=0.4449), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9894, LOSS_CLASSIFICATION=0.5365, LOSS_BBOX_REGRESSION=0.4528, BOXES=5810.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2637 MiB
[RTN] tracker > rodada 8 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2637 MiB, RAM pico=5725 MiB, energia GPU=1785 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=0.8938 (classification=0.4644, bbox_regression=0.4294), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.8372 (classification=0.4179, bbox_regression=0.4192), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9574, LOSS_CLASSIFICATION=0.5598, LOSS_BBOX_REGRESSION=0.3976, BOXES=815.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2521 MiB
[RTN] tracker > rodada 8 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2521 MiB, RAM pico=5653 MiB, energia GPU=1589 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=0.8036 (classification=0.3687, bbox_regression=0.4349), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=0.8858 (classification=0.4801, bbox_regression=0.4057), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8550, LOSS_CLASSIFICATION=0.4296, LOSS_BBOX_REGRESSION=0.4254, BOXES=3239.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 8 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2652 MiB, RAM pico=5606 MiB, energia GPU=1534 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.05s, RAM pico=5356 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=11.65 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=40, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 8: PRECISION=0.7994, RECALL=0.8595, F1=0.8283, AP_TESE=0.7921, AP_VOC=0.8730, AP50=0.5379, F1_IOU50=0.6457, THRESHOLD=0.5000, PREDICTIONS=329.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8319
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8681 -> 0.8730 na rodada 8; limiar escolhido=0.55
[RTN] fl/srv > rodada 8/30 concluida em 46s; loss_treino=0.9349, F1_val=0.8283, AP_VOC_val=0.8730
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.7782 (classification=0.3620, bbox_regression=0.4163), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8164, LOSS_CLASSIFICATION=0.3981, LOSS_BBOX_REGRESSION=0.4183, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5678 MiB, energia GPU=1075 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=1.0372 (classification=0.5957, bbox_regression=0.4416), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=1.0086, LOSS_CLASSIFICATION=0.5644, LOSS_BBOX_REGRESSION=0.4442, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 9 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2593 MiB, RAM pico=5653 MiB, energia GPU=980 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=1.0422 (classification=0.5812, bbox_regression=0.4610), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=0.9863 (classification=0.5453, bbox_regression=0.4410), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=1.0459, LOSS_CLASSIFICATION=0.6109, LOSS_BBOX_REGRESSION=0.4349, BOXES=5768.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 9 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5699 MiB, energia GPU=1749 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=0.7262 (classification=0.3451, bbox_regression=0.3812), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=2.3433 (classification=2.0446, bbox_regression=0.2988), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8790, LOSS_CLASSIFICATION=0.4999, LOSS_BBOX_REGRESSION=0.3791, BOXES=837.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2525 MiB
[RTN] tracker > rodada 9 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2525 MiB, RAM pico=5600 MiB, energia GPU=1600 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=0.7973 (classification=0.3948, bbox_regression=0.4025), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=0.8450 (classification=0.4203, bbox_regression=0.4247), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8857, LOSS_CLASSIFICATION=0.4780, LOSS_BBOX_REGRESSION=0.4077, BOXES=3206.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2641 MiB, RAM pico=5637 MiB, energia GPU=1535 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.07s, RAM pico=5318 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=13.11 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=41, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 9: PRECISION=0.7326, RECALL=0.8954, F1=0.8059, AP_TESE=0.8178, AP_VOC=0.8762, AP50=0.5379, F1_IOU50=0.6206, THRESHOLD=0.5000, PREDICTIONS=374.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8350
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8730 -> 0.8762 na rodada 9; limiar escolhido=0.60
[RTN] fl/srv > rodada 9/30 concluida em 45s; loss_treino=0.9308, F1_val=0.8059, AP_VOC_val=0.8762
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.7442 (classification=0.3533, bbox_regression=0.3909), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7781, LOSS_CLASSIFICATION=0.3738, LOSS_BBOX_REGRESSION=0.4043, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.3s (6.3s/epoca), VRAM pico=2549 MiB, RAM pico=5663 MiB, energia GPU=1038 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=0.9754 (classification=0.5393, bbox_regression=0.4361), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9691, LOSS_CLASSIFICATION=0.5396, LOSS_BBOX_REGRESSION=0.4295, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2588 MiB
[RTN] tracker > rodada 10 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2588 MiB, RAM pico=5576 MiB, energia GPU=963 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=0.9157 (classification=0.5307, bbox_regression=0.3851), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=0.8398 (classification=0.4134, bbox_regression=0.4264), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9976, LOSS_CLASSIFICATION=0.5705, LOSS_BBOX_REGRESSION=0.4271, BOXES=5783.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2642 MiB
[RTN] tracker > rodada 10 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2642 MiB, RAM pico=5605 MiB, energia GPU=1718 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.8436 (classification=0.4279, bbox_regression=0.4157), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.6869 (classification=0.4015, bbox_regression=0.2853), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7637, LOSS_CLASSIFICATION=0.3958, LOSS_BBOX_REGRESSION=0.3679, BOXES=869.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2521 MiB
[RTN] tracker > rodada 10 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2521 MiB, RAM pico=5616 MiB, energia GPU=1610 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=0.9510 (classification=0.5265, bbox_regression=0.4245), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.5804 (classification=0.2400, bbox_regression=0.3403), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8190, LOSS_CLASSIFICATION=0.4215, LOSS_BBOX_REGRESSION=0.3975, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2642 MiB, RAM pico=5615 MiB, energia GPU=1823 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.05s, RAM pico=5321 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=14.56 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=25
[RTN] fl/valid > rodada 10: PRECISION=0.8069, RECALL=0.8464, F1=0.8262, AP_TESE=0.7744, AP_VOC=0.8583, AP50=0.5140, F1_IOU50=0.6284, THRESHOLD=0.5000, PREDICTIONS=321.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8262
[RTN] fl/ckpt > sem melhora: AP atual=0.8583, melhor=0.8762 (rodada 9)
[RTN] fl/srv > rodada 10/30 concluida em 45s; loss_treino=0.8652, F1_val=0.8262, AP_VOC_val=0.8583
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.7982 (classification=0.3994, bbox_regression=0.3988), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7664, LOSS_CLASSIFICATION=0.3706, LOSS_BBOX_REGRESSION=0.3958, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2547 MiB, RAM pico=5653 MiB, energia GPU=1341 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=1.2561 (classification=0.8101, bbox_regression=0.4460), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9588, LOSS_CLASSIFICATION=0.5435, LOSS_BBOX_REGRESSION=0.4153, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 11 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2588 MiB, RAM pico=5663 MiB, energia GPU=1279 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.9327 (classification=0.5039, bbox_regression=0.4288), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=1.1118 (classification=0.7663, bbox_regression=0.3455), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9579, LOSS_CLASSIFICATION=0.5424, LOSS_BBOX_REGRESSION=0.4154, BOXES=5737.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2636 MiB
[RTN] tracker > rodada 11 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2636 MiB, RAM pico=5677 MiB, energia GPU=2226 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.6191 (classification=0.3372, bbox_regression=0.2819), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=0.9298 (classification=0.5718, bbox_regression=0.3580), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7975, LOSS_CLASSIFICATION=0.4520, LOSS_BBOX_REGRESSION=0.3455, BOXES=791.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 11 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2524 MiB, RAM pico=5609 MiB, energia GPU=2072 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=1.0097 (classification=0.6496, bbox_regression=0.3600), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=0.6516 (classification=0.3156, bbox_regression=0.3359), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9192, LOSS_CLASSIFICATION=0.5285, LOSS_BBOX_REGRESSION=0.3907, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2648 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2648 MiB, RAM pico=5658 MiB, energia GPU=1861 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.04s, RAM pico=5328 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=16.02 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 11: PRECISION=0.7771, RECALL=0.8660, F1=0.8192, AP_TESE=0.8025, AP_VOC=0.8873, AP50=0.5849, F1_IOU50=0.6522, THRESHOLD=0.5000, PREDICTIONS=341.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8303
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8762 -> 0.8873 na rodada 11; limiar escolhido=0.55
[RTN] fl/srv > rodada 11/30 concluida em 46s; loss_treino=0.8824, F1_val=0.8192, AP_VOC_val=0.8873
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.7482 (classification=0.3670, bbox_regression=0.3812), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7668, LOSS_CLASSIFICATION=0.3784, LOSS_BBOX_REGRESSION=0.3884, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 12 cliente 0: treino=6.6s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5664 MiB, energia GPU=1359 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.9143 (classification=0.5136, bbox_regression=0.4007), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9415, LOSS_CLASSIFICATION=0.5334, LOSS_BBOX_REGRESSION=0.4080, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2588 MiB
[RTN] tracker > rodada 12 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2588 MiB, RAM pico=5601 MiB, energia GPU=1265 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=0.7011 (classification=0.3105, bbox_regression=0.3906), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=0.9795 (classification=0.5474, bbox_regression=0.4321), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9151, LOSS_CLASSIFICATION=0.5056, LOSS_BBOX_REGRESSION=0.4096, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 12 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2638 MiB, RAM pico=5625 MiB, energia GPU=2223 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.5821 (classification=0.2592, bbox_regression=0.3229), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=0.5491 (classification=0.2049, bbox_regression=0.3442), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7965, LOSS_CLASSIFICATION=0.4490, LOSS_BBOX_REGRESSION=0.3475, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 12 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2524 MiB, RAM pico=5588 MiB, energia GPU=2049 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.7347 (classification=0.3305, bbox_regression=0.4042), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=0.8117 (classification=0.4223, bbox_regression=0.3894), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.8017, LOSS_CLASSIFICATION=0.4271, LOSS_BBOX_REGRESSION=0.3746, BOXES=3198.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2643 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2643 MiB, RAM pico=5575 MiB, energia GPU=1901 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.04s, RAM pico=5336 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=17.47 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=33, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=32, acertos(IoU 0.1)=25
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=29, acertos(IoU 0.1)=25
[RTN] fl/valid > rodada 12: PRECISION=0.8339, RECALL=0.8203, F1=0.8270, AP_TESE=0.7680, AP_VOC=0.8762, AP50=0.6220, F1_IOU50=0.6985, THRESHOLD=0.5000, PREDICTIONS=301.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8270
[RTN] fl/ckpt > sem melhora: AP atual=0.8762, melhor=0.8873 (rodada 11)
[RTN] fl/srv > rodada 12/30 concluida em 45s; loss_treino=0.8429, F1_val=0.8270, AP_VOC_val=0.8762
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.7359 (classification=0.3612, bbox_regression=0.3746), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7565, LOSS_CLASSIFICATION=0.3710, LOSS_BBOX_REGRESSION=0.3855, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 13 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5635 MiB, energia GPU=1316 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=0.7427 (classification=0.3606, bbox_regression=0.3820), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9335, LOSS_CLASSIFICATION=0.5344, LOSS_BBOX_REGRESSION=0.3992, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 13 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2589 MiB, RAM pico=5642 MiB, energia GPU=1250 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.9339 (classification=0.5147, bbox_regression=0.4192), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.7922 (classification=0.4004, bbox_regression=0.3918), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8850, LOSS_CLASSIFICATION=0.4811, LOSS_BBOX_REGRESSION=0.4039, BOXES=5808.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 13 cliente 2: treino=10.7s (10.6s/epoca), VRAM pico=2638 MiB, RAM pico=5650 MiB, energia GPU=2258 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=0.8944 (classification=0.4940, bbox_regression=0.4003), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.9045 (classification=0.5494, bbox_regression=0.3551), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7727, LOSS_CLASSIFICATION=0.4319, LOSS_BBOX_REGRESSION=0.3409, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2526 MiB
[RTN] tracker > rodada 13 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2526 MiB, RAM pico=5603 MiB, energia GPU=2020 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.7305 (classification=0.3399, bbox_regression=0.3906), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.7472 (classification=0.3843, bbox_regression=0.3628), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8768, LOSS_CLASSIFICATION=0.5066, LOSS_BBOX_REGRESSION=0.3703, BOXES=3212.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2651 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2651 MiB, RAM pico=5604 MiB, energia GPU=1919 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.05s, RAM pico=5340 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=18.93 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=26
[RTN] fl/valid > rodada 13: PRECISION=0.7403, RECALL=0.8758, F1=0.8024, AP_TESE=0.8156, AP_VOC=0.8818, AP50=0.5888, F1_IOU50=0.6467, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8308
[RTN] fl/ckpt > sem melhora: AP atual=0.8818, melhor=0.8873 (rodada 11)
[RTN] fl/srv > rodada 13/30 concluida em 45s; loss_treino=0.8438, F1_val=0.8024, AP_VOC_val=0.8818
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.7609 (classification=0.3902, bbox_regression=0.3708), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7450, LOSS_CLASSIFICATION=0.3671, LOSS_BBOX_REGRESSION=0.3779, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2547 MiB
[RTN] tracker > rodada 14 cliente 0: treino=6.3s (6.3s/epoca), VRAM pico=2547 MiB, RAM pico=5651 MiB, energia GPU=1304 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=0.7798 (classification=0.4131, bbox_regression=0.3668), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8990, LOSS_CLASSIFICATION=0.5060, LOSS_BBOX_REGRESSION=0.3930, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2591 MiB
[RTN] tracker > rodada 14 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2591 MiB, RAM pico=5569 MiB, energia GPU=1172 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.8116 (classification=0.4089, bbox_regression=0.4027), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=0.8272 (classification=0.4325, bbox_regression=0.3947), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8732, LOSS_CLASSIFICATION=0.4736, LOSS_BBOX_REGRESSION=0.3995, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2636 MiB
[RTN] tracker > rodada 14 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2636 MiB, RAM pico=5623 MiB, energia GPU=2151 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=0.9045 (classification=0.5027, bbox_regression=0.4018), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.5278 (classification=0.2336, bbox_regression=0.2942), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7036, LOSS_CLASSIFICATION=0.3610, LOSS_BBOX_REGRESSION=0.3425, BOXES=825.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2526 MiB
[RTN] tracker > rodada 14 cliente 3: treino=9.4s (9.4s/epoca), VRAM pico=2526 MiB, RAM pico=5627 MiB, energia GPU=1969 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.5676 (classification=0.3038, bbox_regression=0.2638), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.7126 (classification=0.3203, bbox_regression=0.3923), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7323, LOSS_CLASSIFICATION=0.3657, LOSS_BBOX_REGRESSION=0.3665, BOXES=3232.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2648 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2648 MiB, RAM pico=5617 MiB, energia GPU=1883 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.05s, RAM pico=5338 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=20.39 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 14: PRECISION=0.7946, RECALL=0.8595, F1=0.8257, AP_TESE=0.8028, AP_VOC=0.8887, AP50=0.6081, F1_IOU50=0.6782, THRESHOLD=0.5000, PREDICTIONS=331.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8356
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8873 -> 0.8887 na rodada 14; limiar escolhido=0.60
[RTN] fl/srv > rodada 14/30 concluida em 44s; loss_treino=0.7856, F1_val=0.8257, AP_VOC_val=0.8887
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.7067 (classification=0.3392, bbox_regression=0.3675), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7422, LOSS_CLASSIFICATION=0.3669, LOSS_BBOX_REGRESSION=0.3753, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5667 MiB, energia GPU=1347 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.7777 (classification=0.3973, bbox_regression=0.3804), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8931, LOSS_CLASSIFICATION=0.5049, LOSS_BBOX_REGRESSION=0.3883, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2586 MiB
[RTN] tracker > rodada 15 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2586 MiB, RAM pico=5630 MiB, energia GPU=1209 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=0.9614 (classification=0.5561, bbox_regression=0.4053), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=1.2072 (classification=0.7961, bbox_regression=0.4111), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8978, LOSS_CLASSIFICATION=0.5016, LOSS_BBOX_REGRESSION=0.3962, BOXES=5792.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2640 MiB
[RTN] tracker > rodada 15 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2640 MiB, RAM pico=5659 MiB, energia GPU=2204 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=0.6838 (classification=0.3407, bbox_regression=0.3431), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.8886 (classification=0.5356, bbox_regression=0.3530), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.6996, LOSS_CLASSIFICATION=0.3650, LOSS_BBOX_REGRESSION=0.3346, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2526 MiB
[RTN] tracker > rodada 15 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2526 MiB, RAM pico=5603 MiB, energia GPU=1989 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.7086 (classification=0.3450, bbox_regression=0.3636), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.6659 (classification=0.3040, bbox_regression=0.3619), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7061, LOSS_CLASSIFICATION=0.3417, LOSS_BBOX_REGRESSION=0.3644, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2647 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.0s (9.0s/epoca), VRAM pico=2647 MiB, RAM pico=5585 MiB, energia GPU=1905 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.05s, RAM pico=5360 MiB (+23; modelos em memoria=972 MiB), comunicacao acumulada=21.84 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 15: PRECISION=0.7775, RECALL=0.9020, F1=0.8351, AP_TESE=0.8476, AP_VOC=0.8994, AP50=0.6265, F1_IOU50=0.6868, THRESHOLD=0.5000, PREDICTIONS=355.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8506
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8887 -> 0.8994 na rodada 15; limiar escolhido=0.60
[RTN] fl/srv > rodada 15/30 concluida em 44s; loss_treino=0.7838, F1_val=0.8351, AP_VOC_val=0.8994
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.7331 (classification=0.3591, bbox_regression=0.3740), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7456, LOSS_CLASSIFICATION=0.3711, LOSS_BBOX_REGRESSION=0.3744, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5675 MiB, energia GPU=1310 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.9061 (classification=0.5022, bbox_regression=0.4039), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8861, LOSS_CLASSIFICATION=0.5039, LOSS_BBOX_REGRESSION=0.3822, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 16 cliente 1: treino=5.7s (5.7s/epoca), VRAM pico=2589 MiB, RAM pico=5650 MiB, energia GPU=1180 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=0.9221 (classification=0.5278, bbox_regression=0.3944), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8818 (classification=0.4776, bbox_regression=0.4042), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8502, LOSS_CLASSIFICATION=0.4590, LOSS_BBOX_REGRESSION=0.3913, BOXES=5785.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 16 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2639 MiB, RAM pico=5583 MiB, energia GPU=2183 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=1.1850 (classification=0.8015, bbox_regression=0.3835), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.6763 (classification=0.3383, bbox_regression=0.3380), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8261, LOSS_CLASSIFICATION=0.4969, LOSS_BBOX_REGRESSION=0.3293, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2526 MiB
[RTN] tracker > rodada 16 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2526 MiB, RAM pico=5605 MiB, energia GPU=1989 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.8128 (classification=0.4647, bbox_regression=0.3481), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.7225 (classification=0.3598, bbox_regression=0.3628), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.9093, LOSS_CLASSIFICATION=0.5506, LOSS_BBOX_REGRESSION=0.3588, BOXES=3223.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2642 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2642 MiB, RAM pico=5588 MiB, energia GPU=1917 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.05s, RAM pico=5361 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=23.30 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 16: PRECISION=0.7614, RECALL=0.8758, F1=0.8146, AP_TESE=0.8222, AP_VOC=0.8908, AP50=0.6293, F1_IOU50=0.6717, THRESHOLD=0.5000, PREDICTIONS=352.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8331
[RTN] fl/ckpt > sem melhora: AP atual=0.8908, melhor=0.8994 (rodada 15)
[RTN] fl/srv > rodada 16/30 concluida em 44s; loss_treino=0.8468, F1_val=0.8146, AP_VOC_val=0.8908
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.7296 (classification=0.3701, bbox_regression=0.3595), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7278, LOSS_CLASSIFICATION=0.3563, LOSS_BBOX_REGRESSION=0.3714, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 17 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5692 MiB, energia GPU=1253 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=0.9166 (classification=0.5281, bbox_regression=0.3885), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.9271, LOSS_CLASSIFICATION=0.5462, LOSS_BBOX_REGRESSION=0.3808, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 17 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2589 MiB, RAM pico=5665 MiB, energia GPU=1190 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.8108 (classification=0.4135, bbox_regression=0.3973), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=0.9828 (classification=0.5642, bbox_regression=0.4186), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8742, LOSS_CLASSIFICATION=0.4878, LOSS_BBOX_REGRESSION=0.3864, BOXES=5729.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 17 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2639 MiB, RAM pico=5676 MiB, energia GPU=2174 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.7296 (classification=0.3675, bbox_regression=0.3622), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=0.6153 (classification=0.2768, bbox_regression=0.3385), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.6470, LOSS_CLASSIFICATION=0.3203, LOSS_BBOX_REGRESSION=0.3268, BOXES=823.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2525 MiB
[RTN] tracker > rodada 17 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2525 MiB, RAM pico=5627 MiB, energia GPU=2048 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.6577 (classification=0.3021, bbox_regression=0.3556), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.6203 (classification=0.3022, bbox_regression=0.3181), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7181, LOSS_CLASSIFICATION=0.3561, LOSS_BBOX_REGRESSION=0.3620, BOXES=3215.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2646 MiB
[RTN] tracker > rodada 17 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2646 MiB, RAM pico=5581 MiB, energia GPU=1970 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.05s, RAM pico=5365 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=24.76 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 17: PRECISION=0.7917, RECALL=0.8693, F1=0.8287, AP_TESE=0.8166, AP_VOC=0.9000, AP50=0.6279, F1_IOU50=0.6854, THRESHOLD=0.5000, PREDICTIONS=336.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8378
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8994 -> 0.9000 na rodada 17; limiar escolhido=0.60
[RTN] fl/srv > rodada 17/30 concluida em 45s; loss_treino=0.7706, F1_val=0.8287, AP_VOC_val=0.9000
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.8230 (classification=0.4360, bbox_regression=0.3870), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7331, LOSS_CLASSIFICATION=0.3630, LOSS_BBOX_REGRESSION=0.3700, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 18 cliente 0: treino=6.2s (6.2s/epoca), VRAM pico=2550 MiB, RAM pico=5666 MiB, energia GPU=1226 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=0.8655 (classification=0.5054, bbox_regression=0.3601), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8707, LOSS_CLASSIFICATION=0.4932, LOSS_BBOX_REGRESSION=0.3775, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 18 cliente 1: treino=5.7s (5.7s/epoca), VRAM pico=2593 MiB, RAM pico=5657 MiB, energia GPU=1203 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.7914 (classification=0.4098, bbox_regression=0.3817), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.9360 (classification=0.5313, bbox_regression=0.4047), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8515, LOSS_CLASSIFICATION=0.4641, LOSS_BBOX_REGRESSION=0.3874, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2637 MiB
[RTN] tracker > rodada 18 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2637 MiB, RAM pico=5657 MiB, energia GPU=2157 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.6899 (classification=0.3736, bbox_regression=0.3163), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.8282 (classification=0.4731, bbox_regression=0.3551), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7054, LOSS_CLASSIFICATION=0.3786, LOSS_BBOX_REGRESSION=0.3268, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2530 MiB
[RTN] tracker > rodada 18 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2530 MiB, RAM pico=5630 MiB, energia GPU=2003 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=0.7140 (classification=0.3545, bbox_regression=0.3596), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.7680 (classification=0.3948, bbox_regression=0.3733), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8331, LOSS_CLASSIFICATION=0.4781, LOSS_BBOX_REGRESSION=0.3550, BOXES=3214.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2643 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2643 MiB, RAM pico=5652 MiB, energia GPU=1989 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.05s, RAM pico=5366 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=26.21 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=41, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 18: PRECISION=0.7527, RECALL=0.8954, F1=0.8179, AP_TESE=0.8376, AP_VOC=0.8976, AP50=0.6352, F1_IOU50=0.6806, THRESHOLD=0.5000, PREDICTIONS=364.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8350
[RTN] fl/ckpt > sem melhora: AP atual=0.8976, melhor=0.9000 (rodada 17)
[RTN] fl/srv > rodada 18/30 concluida em 45s; loss_treino=0.7975, F1_val=0.8179, AP_VOC_val=0.8976
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.6783 (classification=0.3205, bbox_regression=0.3578), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7268, LOSS_CLASSIFICATION=0.3584, LOSS_BBOX_REGRESSION=0.3684, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2548 MiB, RAM pico=5678 MiB, energia GPU=1376 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=0.8490 (classification=0.4621, bbox_regression=0.3869), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8788, LOSS_CLASSIFICATION=0.5030, LOSS_BBOX_REGRESSION=0.3757, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2595 MiB
[RTN] tracker > rodada 19 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2595 MiB, RAM pico=5675 MiB, energia GPU=1222 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=0.7654 (classification=0.3781, bbox_regression=0.3873), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.7928 (classification=0.4146, bbox_regression=0.3782), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8435, LOSS_CLASSIFICATION=0.4586, LOSS_BBOX_REGRESSION=0.3849, BOXES=5759.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2643 MiB
[RTN] tracker > rodada 19 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2643 MiB, RAM pico=5730 MiB, energia GPU=2136 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=0.8087 (classification=0.4262, bbox_regression=0.3825), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.9165 (classification=0.5591, bbox_regression=0.3574), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7357, LOSS_CLASSIFICATION=0.4125, LOSS_BBOX_REGRESSION=0.3233, BOXES=819.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2522 MiB
[RTN] tracker > rodada 19 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2522 MiB, RAM pico=5626 MiB, energia GPU=2037 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.8224 (classification=0.4469, bbox_regression=0.3755), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.6691 (classification=0.2924, bbox_regression=0.3768), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7347, LOSS_CLASSIFICATION=0.3776, LOSS_BBOX_REGRESSION=0.3571, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2639 MiB
[RTN] tracker > rodada 19 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2639 MiB, RAM pico=5666 MiB, energia GPU=2001 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.05s, RAM pico=5367 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=27.67 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=46, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=35
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 19: PRECISION=0.7639, RECALL=0.8987, F1=0.8258, AP_TESE=0.8427, AP_VOC=0.9035, AP50=0.6738, F1_IOU50=0.6937, THRESHOLD=0.5000, PREDICTIONS=360.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8333
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9000 -> 0.9035 na rodada 19; limiar escolhido=0.65
[RTN] fl/srv > rodada 19/30 concluida em 46s; loss_treino=0.7809, F1_val=0.8258, AP_VOC_val=0.9035
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.6738 (classification=0.3076, bbox_regression=0.3662), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7250, LOSS_CLASSIFICATION=0.3571, LOSS_BBOX_REGRESSION=0.3679, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2546 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2546 MiB, RAM pico=5663 MiB, energia GPU=1452 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.8111 (classification=0.4425, bbox_regression=0.3687), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8625, LOSS_CLASSIFICATION=0.4893, LOSS_BBOX_REGRESSION=0.3732, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2588 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2588 MiB, RAM pico=5647 MiB, energia GPU=1265 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.7614 (classification=0.4155, bbox_regression=0.3459), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.7889 (classification=0.4046, bbox_regression=0.3843), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8572, LOSS_CLASSIFICATION=0.4755, LOSS_BBOX_REGRESSION=0.3816, BOXES=5737.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2640 MiB
[RTN] tracker > rodada 20 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2640 MiB, RAM pico=5649 MiB, energia GPU=2280 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.4737 (classification=0.1863, bbox_regression=0.2874), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.7548 (classification=0.3888, bbox_regression=0.3661), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8126, LOSS_CLASSIFICATION=0.4990, LOSS_BBOX_REGRESSION=0.3136, BOXES=889.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 20 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2524 MiB, RAM pico=5626 MiB, energia GPU=2189 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.7251 (classification=0.3647, bbox_regression=0.3604), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.8534 (classification=0.5023, bbox_regression=0.3511), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7338, LOSS_CLASSIFICATION=0.3806, LOSS_BBOX_REGRESSION=0.3532, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.6s (9.5s/epoca), VRAM pico=2641 MiB, RAM pico=5675 MiB, energia GPU=2125 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.05s, RAM pico=5366 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=29.12 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=46, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=44, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 20: PRECISION=0.7328, RECALL=0.9052, F1=0.8099, AP_TESE=0.8433, AP_VOC=0.8989, AP50=0.6515, F1_IOU50=0.6696, THRESHOLD=0.5000, PREDICTIONS=378.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8353
[RTN] fl/ckpt > sem melhora: AP atual=0.8989, melhor=0.9035 (rodada 19)
[RTN] fl/srv > rodada 20/30 concluida em 46s; loss_treino=0.7998, F1_val=0.8099, AP_VOC_val=0.8989
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.6271 (classification=0.2856, bbox_regression=0.3415), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7211, LOSS_CLASSIFICATION=0.3548, LOSS_BBOX_REGRESSION=0.3663, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5681 MiB, energia GPU=1503 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=1.0512 (classification=0.6760, bbox_regression=0.3752), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8714, LOSS_CLASSIFICATION=0.4966, LOSS_BBOX_REGRESSION=0.3748, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2590 MiB
[RTN] tracker > rodada 21 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5651 MiB, energia GPU=1260 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.6563 (classification=0.2917, bbox_regression=0.3646), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=0.8554 (classification=0.4685, bbox_regression=0.3868), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8361, LOSS_CLASSIFICATION=0.4584, LOSS_BBOX_REGRESSION=0.3777, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2642 MiB
[RTN] tracker > rodada 21 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2642 MiB, RAM pico=5680 MiB, energia GPU=2413 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.6387 (classification=0.2786, bbox_regression=0.3600), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=1.3904 (classification=0.9890, bbox_regression=0.4014), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8603, LOSS_CLASSIFICATION=0.5322, LOSS_BBOX_REGRESSION=0.3281, BOXES=856.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2522 MiB
[RTN] tracker > rodada 21 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2522 MiB, RAM pico=5627 MiB, energia GPU=2155 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.6924 (classification=0.3397, bbox_regression=0.3527), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=0.6049 (classification=0.2548, bbox_regression=0.3500), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8327, LOSS_CLASSIFICATION=0.4806, LOSS_BBOX_REGRESSION=0.3521, BOXES=3179.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2652 MiB, RAM pico=5634 MiB, energia GPU=2091 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.05s, RAM pico=5371 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=30.58 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=35, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 21: PRECISION=0.8000, RECALL=0.8758, F1=0.8362, AP_TESE=0.8266, AP_VOC=0.9028, AP50=0.6449, F1_IOU50=0.6864, THRESHOLD=0.5000, PREDICTIONS=335.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8362
[RTN] fl/ckpt > sem melhora: AP atual=0.9028, melhor=0.9035 (rodada 19)
[RTN] fl/srv > rodada 21/30 concluida em 46s; loss_treino=0.8285, F1_val=0.8362, AP_VOC_val=0.9028
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.7671 (classification=0.4025, bbox_regression=0.3646), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7254, LOSS_CLASSIFICATION=0.3597, LOSS_BBOX_REGRESSION=0.3657, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 22 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5669 MiB, energia GPU=1480 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.8079 (classification=0.4481, bbox_regression=0.3598), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8628, LOSS_CLASSIFICATION=0.4905, LOSS_BBOX_REGRESSION=0.3724, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2587 MiB
[RTN] tracker > rodada 22 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2587 MiB, RAM pico=5643 MiB, energia GPU=1311 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.9287 (classification=0.5448, bbox_regression=0.3839), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.7659 (classification=0.3828, bbox_regression=0.3831), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8339, LOSS_CLASSIFICATION=0.4547, LOSS_BBOX_REGRESSION=0.3792, BOXES=5812.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2641 MiB
[RTN] tracker > rodada 22 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2641 MiB, RAM pico=5653 MiB, energia GPU=2366 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.5386 (classification=0.2030, bbox_regression=0.3356), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=0.7449 (classification=0.4632, bbox_regression=0.2817), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6471, LOSS_CLASSIFICATION=0.3357, LOSS_BBOX_REGRESSION=0.3114, BOXES=811.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2518 MiB
[RTN] tracker > rodada 22 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2518 MiB, RAM pico=5611 MiB, energia GPU=2230 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.6984 (classification=0.3423, bbox_regression=0.3561), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=0.5785 (classification=0.2638, bbox_regression=0.3147), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8125, LOSS_CLASSIFICATION=0.4635, LOSS_BBOX_REGRESSION=0.3490, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2638 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2638 MiB, RAM pico=5696 MiB, energia GPU=2148 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.05s, RAM pico=5374 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=32.04 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 22: PRECISION=0.7820, RECALL=0.8791, F1=0.8277, AP_TESE=0.8216, AP_VOC=0.9017, AP50=0.6405, F1_IOU50=0.6862, THRESHOLD=0.5000, PREDICTIONS=344.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8322
[RTN] fl/ckpt > sem melhora: AP atual=0.9017, melhor=0.9035 (rodada 19)
[RTN] fl/srv > rodada 22/30 concluida em 46s; loss_treino=0.7723, F1_val=0.8277, AP_VOC_val=0.9017
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.6491 (classification=0.2925, bbox_regression=0.3566), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7207, LOSS_CLASSIFICATION=0.3533, LOSS_BBOX_REGRESSION=0.3675, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2547 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2547 MiB, RAM pico=5664 MiB, energia GPU=1396 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.9298 (classification=0.5391, bbox_regression=0.3907), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8580, LOSS_CLASSIFICATION=0.4860, LOSS_BBOX_REGRESSION=0.3720, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2587 MiB
[RTN] tracker > rodada 23 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2587 MiB, RAM pico=5637 MiB, energia GPU=1292 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.8498 (classification=0.4679, bbox_regression=0.3820), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.8185 (classification=0.4124, bbox_regression=0.4062), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.9308, LOSS_CLASSIFICATION=0.5521, LOSS_BBOX_REGRESSION=0.3787, BOXES=5803.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2634 MiB
[RTN] tracker > rodada 23 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2634 MiB, RAM pico=5667 MiB, energia GPU=2350 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.6585 (classification=0.4137, bbox_regression=0.2447), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.4954 (classification=0.1785, bbox_regression=0.3169), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6612, LOSS_CLASSIFICATION=0.3356, LOSS_BBOX_REGRESSION=0.3255, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 23 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5651 MiB, energia GPU=2225 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.6523 (classification=0.2979, bbox_regression=0.3544), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.5931 (classification=0.2637, bbox_regression=0.3294), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7127, LOSS_CLASSIFICATION=0.3603, LOSS_BBOX_REGRESSION=0.3525, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2644 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2644 MiB, RAM pico=5652 MiB, energia GPU=2089 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.05s, RAM pico=5374 MiB (+2; modelos em memoria=972 MiB), comunicacao acumulada=33.49 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 23: PRECISION=0.7669, RECALL=0.8922, F1=0.8248, AP_TESE=0.8337, AP_VOC=0.9028, AP50=0.6472, F1_IOU50=0.6798, THRESHOLD=0.5000, PREDICTIONS=356.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8248
[RTN] fl/ckpt > sem melhora: AP atual=0.9028, melhor=0.9035 (rodada 19)
[RTN] fl/srv > rodada 23/30 concluida em 46s; loss_treino=0.7765, F1_val=0.8248, AP_VOC_val=0.9028
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.6745 (classification=0.3279, bbox_regression=0.3466), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7193, LOSS_CLASSIFICATION=0.3548, LOSS_BBOX_REGRESSION=0.3644, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5668 MiB, energia GPU=1518 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.7728 (classification=0.4188, bbox_regression=0.3540), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8679, LOSS_CLASSIFICATION=0.4989, LOSS_BBOX_REGRESSION=0.3690, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2592 MiB
[RTN] tracker > rodada 24 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2592 MiB, RAM pico=5662 MiB, energia GPU=1330 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.8438 (classification=0.4668, bbox_regression=0.3770), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.8872 (classification=0.4909, bbox_regression=0.3963), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8533, LOSS_CLASSIFICATION=0.4729, LOSS_BBOX_REGRESSION=0.3803, BOXES=5791.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2641 MiB
[RTN] tracker > rodada 24 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2641 MiB, RAM pico=5653 MiB, energia GPU=2245 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=0.9767 (classification=0.7327, bbox_regression=0.2440), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.3828 (classification=0.1717, bbox_regression=0.2111), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6855, LOSS_CLASSIFICATION=0.3741, LOSS_BBOX_REGRESSION=0.3115, BOXES=852.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2522 MiB
[RTN] tracker > rodada 24 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2522 MiB, RAM pico=5619 MiB, energia GPU=2168 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.7396 (classification=0.3744, bbox_regression=0.3652), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.6564 (classification=0.3268, bbox_regression=0.3296), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6935, LOSS_CLASSIFICATION=0.3482, LOSS_BBOX_REGRESSION=0.3453, BOXES=3221.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2648 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2648 MiB, RAM pico=5683 MiB, energia GPU=2105 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.06s, RAM pico=5376 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=34.95 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 24: PRECISION=0.7849, RECALL=0.8824, F1=0.8308, AP_TESE=0.8275, AP_VOC=0.9046, AP50=0.6549, F1_IOU50=0.6831, THRESHOLD=0.5000, PREDICTIONS=344.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8308
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9035 -> 0.9046 na rodada 24; limiar escolhido=0.50
[RTN] fl/srv > rodada 24/30 concluida em 46s; loss_treino=0.7596, F1_val=0.8308, AP_VOC_val=0.9046
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.7125 (classification=0.3502, bbox_regression=0.3623), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7213, LOSS_CLASSIFICATION=0.3564, LOSS_BBOX_REGRESSION=0.3649, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5678 MiB, energia GPU=1401 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7572 (classification=0.4023, bbox_regression=0.3549), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8701, LOSS_CLASSIFICATION=0.4969, LOSS_BBOX_REGRESSION=0.3732, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 25 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5660 MiB, energia GPU=1413 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.9269 (classification=0.5267, bbox_regression=0.4002), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8026 (classification=0.4244, bbox_regression=0.3782), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8326, LOSS_CLASSIFICATION=0.4523, LOSS_BBOX_REGRESSION=0.3804, BOXES=5773.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2640 MiB
[RTN] tracker > rodada 25 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2640 MiB, RAM pico=5630 MiB, energia GPU=2303 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=1.5899 (classification=1.3496, bbox_regression=0.2403), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.6445 (classification=0.2766, bbox_regression=0.3679), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6919, LOSS_CLASSIFICATION=0.3707, LOSS_BBOX_REGRESSION=0.3212, BOXES=829.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2521 MiB
[RTN] tracker > rodada 25 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2521 MiB, RAM pico=5607 MiB, energia GPU=2142 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.7507 (classification=0.3719, bbox_regression=0.3788), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.7827 (classification=0.4166, bbox_regression=0.3661), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6985, LOSS_CLASSIFICATION=0.3537, LOSS_BBOX_REGRESSION=0.3449, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2641 MiB, RAM pico=5588 MiB, energia GPU=2110 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.06s, RAM pico=5379 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=36.41 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 25: PRECISION=0.7752, RECALL=0.8791, F1=0.8239, AP_TESE=0.8215, AP_VOC=0.9027, AP50=0.6530, F1_IOU50=0.6891, THRESHOLD=0.5000, PREDICTIONS=347.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8297
[RTN] fl/ckpt > sem melhora: AP atual=0.9027, melhor=0.9046 (rodada 24)
[RTN] fl/srv > rodada 25/30 concluida em 46s; loss_treino=0.7576, F1_val=0.8239, AP_VOC_val=0.9027
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.7762 (classification=0.4185, bbox_regression=0.3577), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7323, LOSS_CLASSIFICATION=0.3656, LOSS_BBOX_REGRESSION=0.3667, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 26 cliente 0: treino=6.3s (6.3s/epoca), VRAM pico=2548 MiB, RAM pico=5668 MiB, energia GPU=1434 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.8438 (classification=0.4848, bbox_regression=0.3590), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8584, LOSS_CLASSIFICATION=0.4857, LOSS_BBOX_REGRESSION=0.3727, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2594 MiB
[RTN] tracker > rodada 26 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2594 MiB, RAM pico=5657 MiB, energia GPU=1331 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.8317 (classification=0.4371, bbox_regression=0.3946), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.8114 (classification=0.4482, bbox_regression=0.3632), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8198, LOSS_CLASSIFICATION=0.4441, LOSS_BBOX_REGRESSION=0.3757, BOXES=5801.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2641 MiB
[RTN] tracker > rodada 26 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2641 MiB, RAM pico=5652 MiB, energia GPU=2362 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.6353 (classification=0.3883, bbox_regression=0.2469), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.7068 (classification=0.3714, bbox_regression=0.3354), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6205, LOSS_CLASSIFICATION=0.3047, LOSS_BBOX_REGRESSION=0.3158, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2527 MiB
[RTN] tracker > rodada 26 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2527 MiB, RAM pico=5595 MiB, energia GPU=2232 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.6929 (classification=0.3528, bbox_regression=0.3401), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.5876 (classification=0.2526, bbox_regression=0.3350), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6846, LOSS_CLASSIFICATION=0.3415, LOSS_BBOX_REGRESSION=0.3431, BOXES=3195.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2645 MiB
[RTN] tracker > rodada 26 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2645 MiB, RAM pico=5686 MiB, energia GPU=2100 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.06s, RAM pico=5378 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=37.86 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 26: PRECISION=0.7746, RECALL=0.8987, F1=0.8321, AP_TESE=0.8382, AP_VOC=0.9022, AP50=0.6654, F1_IOU50=0.6929, THRESHOLD=0.5000, PREDICTIONS=355.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8321
[RTN] fl/ckpt > sem melhora: AP atual=0.9022, melhor=0.9046 (rodada 24)
[RTN] fl/srv > rodada 26/30 concluida em 46s; loss_treino=0.7344, F1_val=0.8321, AP_VOC_val=0.9022
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.7258 (classification=0.3646, bbox_regression=0.3611), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7241, LOSS_CLASSIFICATION=0.3590, LOSS_BBOX_REGRESSION=0.3650, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5683 MiB, energia GPU=1503 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8516 (classification=0.4998, bbox_regression=0.3518), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8693, LOSS_CLASSIFICATION=0.4975, LOSS_BBOX_REGRESSION=0.3719, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 27 cliente 1: treino=6.1s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5661 MiB, energia GPU=1305 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.7957 (classification=0.4224, bbox_regression=0.3734), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=0.7685 (classification=0.4018, bbox_regression=0.3667), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8300, LOSS_CLASSIFICATION=0.4481, LOSS_BBOX_REGRESSION=0.3819, BOXES=5782.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2636 MiB
[RTN] tracker > rodada 27 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2636 MiB, RAM pico=5683 MiB, energia GPU=2344 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.6528 (classification=0.3155, bbox_regression=0.3373), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=1.0170 (classification=0.6951, bbox_regression=0.3218), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6300, LOSS_CLASSIFICATION=0.3061, LOSS_BBOX_REGRESSION=0.3239, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2528 MiB
[RTN] tracker > rodada 27 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2528 MiB, RAM pico=5641 MiB, energia GPU=2175 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.6915 (classification=0.3030, bbox_regression=0.3886), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.5713 (classification=0.2501, bbox_regression=0.3212), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6878, LOSS_CLASSIFICATION=0.3361, LOSS_BBOX_REGRESSION=0.3517, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 27 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2641 MiB, RAM pico=5612 MiB, energia GPU=2162 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.06s, RAM pico=5380 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=39.32 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 27: PRECISION=0.7775, RECALL=0.8791, F1=0.8252, AP_TESE=0.8240, AP_VOC=0.9038, AP50=0.6470, F1_IOU50=0.6840, THRESHOLD=0.5000, PREDICTIONS=346.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8275
[RTN] fl/ckpt > sem melhora: AP atual=0.9038, melhor=0.9046 (rodada 24)
[RTN] fl/srv > rodada 27/30 concluida em 46s; loss_treino=0.7402, F1_val=0.8252, AP_VOC_val=0.9038
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7278 (classification=0.3605, bbox_regression=0.3674), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7309, LOSS_CLASSIFICATION=0.3639, LOSS_BBOX_REGRESSION=0.3670, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5681 MiB, energia GPU=1446 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.9314 (classification=0.5668, bbox_regression=0.3646), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8769, LOSS_CLASSIFICATION=0.5020, LOSS_BBOX_REGRESSION=0.3750, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2588 MiB
[RTN] tracker > rodada 28 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2588 MiB, RAM pico=5662 MiB, energia GPU=1300 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.7479 (classification=0.3922, bbox_regression=0.3557), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.7451 (classification=0.3792, bbox_regression=0.3660), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8189, LOSS_CLASSIFICATION=0.4410, LOSS_BBOX_REGRESSION=0.3779, BOXES=5781.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 28 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2639 MiB, RAM pico=5655 MiB, energia GPU=2325 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.8865 (classification=0.5243, bbox_regression=0.3622), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.5548 (classification=0.2389, bbox_regression=0.3159), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6982, LOSS_CLASSIFICATION=0.3750, LOSS_BBOX_REGRESSION=0.3231, BOXES=896.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2525 MiB
[RTN] tracker > rodada 28 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2525 MiB, RAM pico=5605 MiB, energia GPU=2150 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=0.6982 (classification=0.3277, bbox_regression=0.3705), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.7059 (classification=0.3505, bbox_regression=0.3555), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7335, LOSS_CLASSIFICATION=0.3895, LOSS_BBOX_REGRESSION=0.3440, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2651 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2651 MiB, RAM pico=5660 MiB, energia GPU=2079 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.05s, RAM pico=5380 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=40.77 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 28: PRECISION=0.7569, RECALL=0.8954, F1=0.8204, AP_TESE=0.8306, AP_VOC=0.9011, AP50=0.6521, F1_IOU50=0.6856, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8241
[RTN] fl/ckpt > sem melhora: AP atual=0.9011, melhor=0.9046 (rodada 24)
[RTN] fl/srv > rodada 28/30 concluida em 45s; loss_treino=0.7658, F1_val=0.8204, AP_VOC_val=0.9011
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.7374 (classification=0.3827, bbox_regression=0.3547), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7228, LOSS_CLASSIFICATION=0.3578, LOSS_BBOX_REGRESSION=0.3650, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2547 MiB
[RTN] tracker > rodada 29 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5686 MiB, energia GPU=1353 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=0.7470 (classification=0.3757, bbox_regression=0.3713), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8755, LOSS_CLASSIFICATION=0.5006, LOSS_BBOX_REGRESSION=0.3749, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2588 MiB
[RTN] tracker > rodada 29 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2588 MiB, RAM pico=5613 MiB, energia GPU=1278 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.9168 (classification=0.5374, bbox_regression=0.3794), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.6149 (classification=0.2714, bbox_regression=0.3436), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8189, LOSS_CLASSIFICATION=0.4401, LOSS_BBOX_REGRESSION=0.3788, BOXES=5769.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2643 MiB
[RTN] tracker > rodada 29 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2643 MiB, RAM pico=5660 MiB, energia GPU=2429 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=0.3843 (classification=0.1852, bbox_regression=0.1991), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.6632 (classification=0.3379, bbox_regression=0.3253), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7166, LOSS_CLASSIFICATION=0.3936, LOSS_BBOX_REGRESSION=0.3230, BOXES=871.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2519 MiB
[RTN] tracker > rodada 29 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2519 MiB, RAM pico=5570 MiB, energia GPU=2065 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.6884 (classification=0.3362, bbox_regression=0.3523), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.6296 (classification=0.3105, bbox_regression=0.3191), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7527, LOSS_CLASSIFICATION=0.4076, LOSS_BBOX_REGRESSION=0.3450, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 29 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2652 MiB, RAM pico=5612 MiB, energia GPU=2012 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.06s, RAM pico=5379 MiB (+52; modelos em memoria=972 MiB), comunicacao acumulada=42.23 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 29: PRECISION=0.7655, RECALL=0.8856, F1=0.8212, AP_TESE=0.8247, AP_VOC=0.9039, AP50=0.6469, F1_IOU50=0.6818, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8228
[RTN] fl/ckpt > sem melhora: AP atual=0.9039, melhor=0.9046 (rodada 24)
[RTN] fl/srv > rodada 29/30 concluida em 44s; loss_treino=0.7731, F1_val=0.8212, AP_VOC_val=0.9039
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.6941 (classification=0.3249, bbox_regression=0.3693), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7329, LOSS_CLASSIFICATION=0.3658, LOSS_BBOX_REGRESSION=0.3671, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 30 cliente 0: treino=6.3s (6.3s/epoca), VRAM pico=2550 MiB, RAM pico=5677 MiB, energia GPU=1392 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9468 (classification=0.5675, bbox_regression=0.3793), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8846, LOSS_CLASSIFICATION=0.5104, LOSS_BBOX_REGRESSION=0.3743, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 30 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5649 MiB, energia GPU=1380 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.9487 (classification=0.5468, bbox_regression=0.4019), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.7601 (classification=0.4014, bbox_regression=0.3587), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8330, LOSS_CLASSIFICATION=0.4582, LOSS_BBOX_REGRESSION=0.3748, BOXES=5740.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2642 MiB
[RTN] tracker > rodada 30 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2642 MiB, RAM pico=5670 MiB, energia GPU=2374 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.6547 (classification=0.3294, bbox_regression=0.3253), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.4641 (classification=0.1855, bbox_regression=0.2787), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6822, LOSS_CLASSIFICATION=0.3631, LOSS_BBOX_REGRESSION=0.3191, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2527 MiB
[RTN] tracker > rodada 30 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2527 MiB, RAM pico=5632 MiB, energia GPU=2132 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.5464 (classification=0.2179, bbox_regression=0.3285), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.8089 (classification=0.4195, bbox_regression=0.3894), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7593, LOSS_CLASSIFICATION=0.4121, LOSS_BBOX_REGRESSION=0.3472, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.4s (9.3s/epoca), VRAM pico=2652 MiB, RAM pico=5666 MiB, energia GPU=2051 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.05s, RAM pico=5377 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=43.69 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 30: PRECISION=0.7677, RECALL=0.8856, F1=0.8225, AP_TESE=0.8252, AP_VOC=0.9017, AP50=0.6461, F1_IOU50=0.6859, THRESHOLD=0.5000, PREDICTIONS=353.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8241
[RTN] fl/ckpt > sem melhora: AP atual=0.9017, melhor=0.9046 (rodada 24)
[RTN] fl/srv > rodada 30/30 concluida em 45s; loss_treino=0.7727, F1_val=0.8225, AP_VOC_val=0.9017
[RTN] OK: treino federado (fedavg) | 1354.7s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 24 com limiar 0.50
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=43, acertos(IoU 0.1)=31
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=22, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=47, acertos(IoU 0.1)=36
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=24, acertos(IoU 0.1)=18
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=28
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=26, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=58, acertos(IoU 0.1)=41
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 18/40: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=19, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste 19/40: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 20/40: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 21/40: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste 22/40: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 23/40: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste 24/40: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 25/40: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 26/40: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 27/40: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=27, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=26, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=27, acertos(IoU 0.1)=24
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=30, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8415, RECALL=0.8990, F1=0.8693, AP_TESE=0.8613, AP_VOC=0.9300, AP50=0.7056, F1_IOU50=0.7449, THRESHOLD=0.5000, PREDICTIONS=656.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.034s +- 0.004s, RAM +0 MiB (modelos em memoria=972 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.072s +- 0.001s, RAM +133 MiB (modelos em memoria=1667 MiB)
[RTN] OK: escalabilidade da agregacao | 1.0s
[codecarbon WARNING @ 08:59:38] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.69 GB (download 21.84 + upload 21.84) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.4 s |
[RTN] tracker > | tempo medio por epoca local | 8.4 s |
[RTN] tracker > | pico de VRAM num cliente | 2652 MiB |
[RTN] tracker > | pico de RAM (processo) | 5738 MiB |
[RTN] tracker > | energia da GPU nos clientes | 69.5 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.05 s |
[RTN] tracker > | pico de RAM na agregacao | +140 MiB medidos; 972 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.034, 10: 0.072 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 42: ok em 0.38 h
[RTN] sementes > ===== semente 43 (2/5) =====
[RTN] rtn/run > experimento federado: retinanet-fedavg
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fedavg-3/input codigo=/nfs/tmp/bernardozschaber/fedavg-3/input output=/output/seed_43
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fedavg', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_43', 'RETINA_SEED': '43', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=43, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 59 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/Annotation.csv (113694 bytes)
[RTN] rtn/dados > csv interpretado: 3145 linhas; colunas=['filename', 'xmin', 'ymin', 'xmax', 'ymax', 'label']
[RTN] rtn/dados > rotulos presentes: {'bacillus': 2941, 'cluster': 204}; o detector e de uma classe, entao todos contam como objeto positivo
[RTN] rtn/dados > anotacoes validas: 3145 caixas em 200 imagens; duplicatas removidas=0
[RTN] rtn/dados > tamanho das caixas (px originais, sqrt(area)): p10=51.4, mediana=72.3, p90=116.5; largura mediana=71.0, altura mediana=78.0
[RTN] rtn/dados > escala das imagens: 0.5533 (automatica (bacilo mediano -> 40 px)); bacilo mediano passa a ter ~40.0 px
[RTN] OK: ler o Annotation.csv | 0.0s
[RTN] INICIO: validar e carregar as imagens anotadas
[RTN] rtn/dados > imagem excluida por configuracao: S4F18.jpg
[RTN] rtn/dados > conferindo a leitura de 199 imagens anotadas
[RTN] rtn/dados > tamanho original das imagens: largura 794-2560, altura 797-2557
[RTN] rtn/dados > validacao das imagens concluida: legiveis=199, ignoradas=0; cache em RAM=589 MiB (199 imagens)
[RTN] OK: validar e carregar as imagens anotadas | 6.7s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.1s
[RTN] OK: construcao do Dataset | 6.9s
[RTN] INICIO: montar servidor e clientes
[RTN] rtn/modelo > iniciando a construcao do retinanet R50-FPN v2
[RTN] rtn/modelo > backbone pre-treinado COCO: True
[RTN] INICIO: carregar o detector e o backbone ResNet-50
[RTN] OK: carregar o detector e o backbone ResNet-50 | 0.4s
[RTN] INICIO: ajustar ancoras e cabeca de classificacao
[RTN] OK: ajustar ancoras e cabeca de classificacao | 0.0s
[RTN] rtn/modelo > ancoras: ((16, 20, 25), (32, 40, 51), (64, 81, 102), (128, 161, 203), (256, 323, 406)); classes=2 (inclui o fundo); camadas treinaveis do backbone=5
[RTN] rtn/modelo > entrada fixa em 640x640; score_thresh=0.05, nms_thresh=0.3, detections_per_img=300
[RTN] rtn/modelo > parametros: total=36,352,630, treinaveis=36,352,630
[RTN] rtn/modelo > construcao concluida
[RTN] rtn/exp > experimento centralizado criado
[RTN] rtn/exp > dispositivo selecionado: cuda
[RTN] rtn/exp > gpu: NVIDIA H200 MIG 1g.18gb; CUDA=12.6
[RTN] rtn/exp > treinamento: epochs=30, lr=0.0019415041246955004, momentum=0.9481744067950815, weight_decay=0.0003462732784236152, warmup=300 passos + cosseno, grad_clip=5.0
[RTN] rtn/exp > avaliacao (protocolo da tese): IoU=0.1, limiar de score=0.5, NMS entre ladrilhos=0.25
[RTN] rtn/exp > checkpoint: /output/seed_43/retinanet_bacilos.pt
[RTN] fl/srv > estrategia=fedavg; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.6 MB (362/362 tensores; BatchNorm: 265 tensores, agregados)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.5s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 08:59:51] offline tracker init
[codecarbon WARNING @ 08:59:51] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fedavg-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_43/tracker
[RTN] OK: montar servidor e clientes | 2.8s
[RTN] INICIO: treino federado (fedavg)
[RTN] fl/srv > INICIO: fedavg, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[7, 14, 6, 14]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fedavg-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.4286 (classification=1.8349, bbox_regression=0.5937), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.5397, LOSS_CLASSIFICATION=1.9281, LOSS_BBOX_REGRESSION=0.6116, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2545 MiB
[RTN] tracker > rodada 1 cliente 0: treino=7.0s (7.0s/epoca), VRAM pico=2545 MiB, RAM pico=3435 MiB, energia GPU=1535 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[18, 10, 17, 14]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=3.2000 (classification=2.5827, bbox_regression=0.6173), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.7371, LOSS_CLASSIFICATION=2.1406, LOSS_BBOX_REGRESSION=0.5965, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 1 cliente 1: treino=5.7s (5.7s/epoca), VRAM pico=2589 MiB, RAM pico=3409 MiB, energia GPU=1198 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[34, 23, 29, 29]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.5160 (classification=1.9056, bbox_regression=0.6104), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=10.8350 (classification=10.3767, bbox_regression=0.4582), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.8866, LOSS_CLASSIFICATION=2.2998, LOSS_BBOX_REGRESSION=0.5868, BOXES=5737.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2634 MiB
[RTN] tracker > rodada 1 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2634 MiB, RAM pico=3570 MiB, energia GPU=2329 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[3, 3, 3, 2]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=3.4102 (classification=2.9524, bbox_regression=0.4578), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.3293 (classification=1.7523, bbox_regression=0.5769), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=3.1289, LOSS_CLASSIFICATION=2.5618, LOSS_BBOX_REGRESSION=0.5671, BOXES=791.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2519 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2519 MiB, RAM pico=3696 MiB, energia GPU=2186 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[1, 20, 52, 2]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=3.4474 (classification=2.8841, bbox_regression=0.5633), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=2.1148 (classification=1.5120, bbox_regression=0.6028), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.6931, LOSS_CLASSIFICATION=2.0856, LOSS_BBOX_REGRESSION=0.6075, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2645 MiB
[RTN] tracker > rodada 1 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2645 MiB, RAM pico=3839 MiB, energia GPU=2057 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.06s, RAM pico=3898 MiB (+135; modelos em memoria=972 MiB), comunicacao acumulada=1.46 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=7, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=8, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=17, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=15
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=13, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] fl/valid > rodada 1: PRECISION=0.4744, RECALL=0.2418, F1=0.3203, AP_TESE=0.1327, AP_VOC=0.2917, AP50=0.0462, F1_IOU50=0.1299, THRESHOLD=0.5000, PREDICTIONS=156.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.4000, F1_BEST_THRESHOLD=0.3470
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.2917 na rodada 1; limiar escolhido=0.40
[RTN] fl/srv > rodada 1/30 concluida em 46s; loss_treino=2.8281, F1_val=0.3203, AP_VOC_val=0.2917
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.3900 (classification=0.7920, bbox_regression=0.5980), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.3951, LOSS_CLASSIFICATION=0.7965, LOSS_BBOX_REGRESSION=0.5986, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=4633 MiB, energia GPU=1506 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.5442 (classification=0.9712, bbox_regression=0.5731), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.7049, LOSS_CLASSIFICATION=1.1197, LOSS_BBOX_REGRESSION=0.5853, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 2 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2588 MiB, RAM pico=4584 MiB, energia GPU=1274 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.8026 (classification=1.2384, bbox_regression=0.5642), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=1.7793 (classification=1.2277, bbox_regression=0.5516), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.9583, LOSS_CLASSIFICATION=1.3865, LOSS_BBOX_REGRESSION=0.5718, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2634 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2634 MiB, RAM pico=4719 MiB, energia GPU=2355 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=2.3533 (classification=1.7601, bbox_regression=0.5932), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=1.4938 (classification=0.9210, bbox_regression=0.5728), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.1739, LOSS_CLASSIFICATION=1.6055, LOSS_BBOX_REGRESSION=0.5685, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2525 MiB
[RTN] tracker > rodada 2 cliente 3: treino=9.2s (9.2s/epoca), VRAM pico=2525 MiB, RAM pico=4827 MiB, energia GPU=2140 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
/nfs/tmp/bernardozschaber/fedavg-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=1.6936 (classification=1.1118, bbox_regression=0.5818), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=1.6609 (classification=1.0835, bbox_regression=0.5774), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.1207, LOSS_CLASSIFICATION=1.5336, LOSS_BBOX_REGRESSION=0.5871, BOXES=3198.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2640 MiB
[RTN] tracker > rodada 2 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2640 MiB, RAM pico=4998 MiB, energia GPU=2087 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.04s, RAM pico=5056 MiB (+136; modelos em memoria=972 MiB), comunicacao acumulada=2.91 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=18, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=27, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=12, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=33, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=10, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=19, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=20, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=38, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=23, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=51, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] fl/valid > rodada 2: PRECISION=0.4752, RECALL=0.5327, F1=0.5023, AP_TESE=0.3779, AP_VOC=0.4971, AP50=0.1056, F1_IOU50=0.2157, THRESHOLD=0.5000, PREDICTIONS=343.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.5023
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.2917 -> 0.4971 na rodada 2; limiar escolhido=0.50
[RTN] fl/srv > rodada 2/30 concluida em 45s; loss_treino=1.9260, F1_val=0.5023, AP_VOC_val=0.4971
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.1554 (classification=0.5891, bbox_regression=0.5663), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1399, LOSS_CLASSIFICATION=0.5699, LOSS_BBOX_REGRESSION=0.5700, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2550 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2550 MiB, RAM pico=5498 MiB, energia GPU=1413 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.1918 (classification=0.6293, bbox_regression=0.5625), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4147, LOSS_CLASSIFICATION=0.8468, LOSS_BBOX_REGRESSION=0.5679, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2590 MiB
[RTN] tracker > rodada 3 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2590 MiB, RAM pico=5477 MiB, energia GPU=1248 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=1.3213 (classification=0.7851, bbox_regression=0.5361), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.1681 (classification=0.6169, bbox_regression=0.5512), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.3472, LOSS_CLASSIFICATION=0.7977, LOSS_BBOX_REGRESSION=0.5494, BOXES=5808.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2636 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2636 MiB, RAM pico=5478 MiB, energia GPU=2374 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=1.4676 (classification=0.8902, bbox_regression=0.5774), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=1.3776 (classification=0.8285, bbox_regression=0.5491), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.6305, LOSS_CLASSIFICATION=1.0892, LOSS_BBOX_REGRESSION=0.5414, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2526 MiB
[RTN] tracker > rodada 3 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2526 MiB, RAM pico=5417 MiB, energia GPU=2175 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.4315 (classification=0.8414, bbox_regression=0.5901), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.2736 (classification=0.7322, bbox_regression=0.5414), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.7941, LOSS_CLASSIFICATION=1.2359, LOSS_BBOX_REGRESSION=0.5581, BOXES=3212.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2655 MiB
[RTN] tracker > rodada 3 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2655 MiB, RAM pico=5427 MiB, energia GPU=2104 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.04s, RAM pico=5302 MiB (+112; modelos em memoria=972 MiB), comunicacao acumulada=4.37 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=22, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=23, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=35, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=25, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=22, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=14, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=23, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=28, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=53, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=14, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=25, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=27, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=49, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=27, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=26, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=74, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=24, acertos(IoU 0.1)=18
[RTN] fl/valid > rodada 3: PRECISION=0.4365, RECALL=0.7745, F1=0.5583, AP_TESE=0.5619, AP_VOC=0.6713, AP50=0.2456, F1_IOU50=0.2874, THRESHOLD=0.5000, PREDICTIONS=543.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.7000, F1_BEST_THRESHOLD=0.6411
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.4971 -> 0.6713 na rodada 3; limiar escolhido=0.70
[RTN] fl/srv > rodada 3/30 concluida em 45s; loss_treino=1.4920, F1_val=0.5583, AP_VOC_val=0.6713
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=1.1359 (classification=0.6134, bbox_regression=0.5225), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0244, LOSS_CLASSIFICATION=0.4895, LOSS_BBOX_REGRESSION=0.5349, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2546 MiB, RAM pico=5673 MiB, energia GPU=1513 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.1049 (classification=0.5667, bbox_regression=0.5382), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2315, LOSS_CLASSIFICATION=0.6859, LOSS_BBOX_REGRESSION=0.5456, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2591 MiB
[RTN] tracker > rodada 4 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2591 MiB, RAM pico=5648 MiB, energia GPU=1354 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.1460 (classification=0.6095, bbox_regression=0.5365), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.1048 (classification=0.5744, bbox_regression=0.5304), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2727, LOSS_CLASSIFICATION=0.7461, LOSS_BBOX_REGRESSION=0.5266, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2633 MiB
[RTN] tracker > rodada 4 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2633 MiB, RAM pico=5623 MiB, energia GPU=2310 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=1.5152 (classification=0.9879, bbox_regression=0.5273), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=0.9416 (classification=0.4378, bbox_regression=0.5038), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2519, LOSS_CLASSIFICATION=0.7401, LOSS_BBOX_REGRESSION=0.5119, BOXES=825.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2526 MiB
[RTN] tracker > rodada 4 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2526 MiB, RAM pico=5684 MiB, energia GPU=2254 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.8044 (classification=1.3849, bbox_regression=0.4195), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=1.0169 (classification=0.4974, bbox_regression=0.5194), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.1645, LOSS_CLASSIFICATION=0.6345, LOSS_BBOX_REGRESSION=0.5301, BOXES=3232.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2648 MiB, RAM pico=5634 MiB, energia GPU=2193 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.05s, RAM pico=5301 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=5.82 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=24, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=16, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=34, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=45, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=12, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=25, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=43, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=8, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=22, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=20, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=39, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=21, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=24, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=54, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=25
[RTN] fl/valid > rodada 4: PRECISION=0.5114, RECALL=0.8824, F1=0.6475, AP_TESE=0.7350, AP_VOC=0.8006, AP50=0.3660, F1_IOU50=0.4005, THRESHOLD=0.5000, PREDICTIONS=528.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.7000, F1_BEST_THRESHOLD=0.7320
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6713 -> 0.8006 na rodada 4; limiar escolhido=0.70
[RTN] fl/srv > rodada 4/30 concluida em 47s; loss_treino=1.2005, F1_val=0.6475, AP_VOC_val=0.8006
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=0.8815 (classification=0.3826, bbox_regression=0.4989), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9708, LOSS_CLASSIFICATION=0.4644, LOSS_BBOX_REGRESSION=0.5064, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2546 MiB
[RTN] tracker > rodada 5 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2546 MiB, RAM pico=5567 MiB, energia GPU=1470 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=1.0081 (classification=0.4964, bbox_regression=0.5117), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1729, LOSS_CLASSIFICATION=0.6494, LOSS_BBOX_REGRESSION=0.5235, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2589 MiB
[RTN] tracker > rodada 5 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5563 MiB, energia GPU=1330 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.2403 (classification=0.7222, bbox_regression=0.5181), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.1279 (classification=0.6161, bbox_regression=0.5119), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.2124, LOSS_CLASSIFICATION=0.7059, LOSS_BBOX_REGRESSION=0.5065, BOXES=5792.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2643 MiB
[RTN] tracker > rodada 5 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2643 MiB, RAM pico=5538 MiB, energia GPU=2398 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=1.0338 (classification=0.5065, bbox_regression=0.5273), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=1.1590 (classification=0.6670, bbox_regression=0.4920), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1104, LOSS_CLASSIFICATION=0.6339, LOSS_BBOX_REGRESSION=0.4765, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2529 MiB
[RTN] tracker > rodada 5 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2529 MiB, RAM pico=5479 MiB, energia GPU=2180 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=1.0374 (classification=0.5260, bbox_regression=0.5114), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=1.2922 (classification=0.7966, bbox_regression=0.4956), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.0653, LOSS_CLASSIFICATION=0.5632, LOSS_BBOX_REGRESSION=0.5021, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2647 MiB
[RTN] tracker > rodada 5 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2647 MiB, RAM pico=5490 MiB, energia GPU=2094 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.04s, RAM pico=5211 MiB (+10; modelos em memoria=972 MiB), comunicacao acumulada=7.28 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=23, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=34, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=31, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=18, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=41, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=24
[RTN] fl/valid > rodada 5: PRECISION=0.6809, RECALL=0.8366, F1=0.7507, AP_TESE=0.7462, AP_VOC=0.8336, AP50=0.3807, F1_IOU50=0.4839, THRESHOLD=0.5000, PREDICTIONS=376.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.7716
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8006 -> 0.8336 na rodada 5; limiar escolhido=0.55
[RTN] fl/srv > rodada 5/30 concluida em 46s; loss_treino=1.1135, F1_val=0.7507, AP_VOC_val=0.8336
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=0.9016 (classification=0.4126, bbox_regression=0.4891), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9144, LOSS_CLASSIFICATION=0.4324, LOSS_BBOX_REGRESSION=0.4819, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2551 MiB
[RTN] tracker > rodada 6 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2551 MiB, RAM pico=5636 MiB, energia GPU=1464 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=1.1200 (classification=0.6080, bbox_regression=0.5120), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1161, LOSS_CLASSIFICATION=0.6155, LOSS_BBOX_REGRESSION=0.5006, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2590 MiB
[RTN] tracker > rodada 6 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5582 MiB, energia GPU=1329 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=1.0277 (classification=0.5569, bbox_regression=0.4708), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.0666 (classification=0.5772, bbox_regression=0.4895), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0956, LOSS_CLASSIFICATION=0.6069, LOSS_BBOX_REGRESSION=0.4887, BOXES=5785.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2636 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2636 MiB, RAM pico=5585 MiB, energia GPU=2399 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=1.4498 (classification=0.9799, bbox_regression=0.4699), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=1.2185 (classification=0.7661, bbox_regression=0.4524), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.2648, LOSS_CLASSIFICATION=0.8194, LOSS_BBOX_REGRESSION=0.4454, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 6 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2525 MiB, RAM pico=5583 MiB, energia GPU=2216 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=1.1765 (classification=0.7094, bbox_regression=0.4672), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=0.9014 (classification=0.4413, bbox_regression=0.4602), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.2589, LOSS_CLASSIFICATION=0.7889, LOSS_BBOX_REGRESSION=0.4700, BOXES=3223.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2645 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2645 MiB, RAM pico=5558 MiB, energia GPU=2113 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.04s, RAM pico=5211 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=8.74 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=23, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=32, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=44, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 6: PRECISION=0.6700, RECALL=0.8889, F1=0.7640, AP_TESE=0.7935, AP_VOC=0.8500, AP50=0.3988, F1_IOU50=0.5056, THRESHOLD=0.5000, PREDICTIONS=406.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8128
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8336 -> 0.8500 na rodada 6; limiar escolhido=0.60
[RTN] fl/srv > rodada 6/30 concluida em 47s; loss_treino=1.1476, F1_val=0.7640, AP_VOC_val=0.8500
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.8598 (classification=0.4175, bbox_regression=0.4423), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8613, LOSS_CLASSIFICATION=0.4066, LOSS_BBOX_REGRESSION=0.4546, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5575 MiB, energia GPU=1489 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=1.0636 (classification=0.5782, bbox_regression=0.4854), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0892, LOSS_CLASSIFICATION=0.6049, LOSS_BBOX_REGRESSION=0.4843, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2589 MiB
[RTN] tracker > rodada 7 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5553 MiB, energia GPU=1352 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=0.9680 (classification=0.4914, bbox_regression=0.4766), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=1.1058 (classification=0.6137, bbox_regression=0.4922), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0611, LOSS_CLASSIFICATION=0.5931, LOSS_BBOX_REGRESSION=0.4680, BOXES=5729.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2641 MiB
[RTN] tracker > rodada 7 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2641 MiB, RAM pico=5476 MiB, energia GPU=2338 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=0.8152 (classification=0.3665, bbox_regression=0.4487), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=0.7593 (classification=0.3502, bbox_regression=0.4091), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9129, LOSS_CLASSIFICATION=0.4969, LOSS_BBOX_REGRESSION=0.4159, BOXES=823.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2526 MiB
[RTN] tracker > rodada 7 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2526 MiB, RAM pico=5471 MiB, energia GPU=2218 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=1.1012 (classification=0.6431, bbox_regression=0.4581), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=0.7537 (classification=0.3348, bbox_regression=0.4190), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9477, LOSS_CLASSIFICATION=0.4931, LOSS_BBOX_REGRESSION=0.4547, BOXES=3215.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2646 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2646 MiB, RAM pico=5466 MiB, energia GPU=2164 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.05s, RAM pico=5220 MiB (+52; modelos em memoria=972 MiB), comunicacao acumulada=10.19 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 7: PRECISION=0.7652, RECALL=0.8627, F1=0.8111, AP_TESE=0.7956, AP_VOC=0.8646, AP50=0.4755, F1_IOU50=0.5714, THRESHOLD=0.5000, PREDICTIONS=345.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8230
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8500 -> 0.8646 na rodada 7; limiar escolhido=0.55
[RTN] fl/srv > rodada 7/30 concluida em 47s; loss_treino=0.9743, F1_val=0.8111, AP_VOC_val=0.8646
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.9313 (classification=0.4821, bbox_regression=0.4491), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8410, LOSS_CLASSIFICATION=0.4083, LOSS_BBOX_REGRESSION=0.4327, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 8 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5619 MiB, energia GPU=1449 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=0.9811 (classification=0.5354, bbox_regression=0.4457), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0345, LOSS_CLASSIFICATION=0.5720, LOSS_BBOX_REGRESSION=0.4625, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 8 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2593 MiB, RAM pico=5623 MiB, energia GPU=1346 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=1.0286 (classification=0.5670, bbox_regression=0.4616), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=1.0380 (classification=0.5809, bbox_regression=0.4571), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0049, LOSS_CLASSIFICATION=0.5512, LOSS_BBOX_REGRESSION=0.4537, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2637 MiB
[RTN] tracker > rodada 8 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2637 MiB, RAM pico=5597 MiB, energia GPU=2390 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=0.8440 (classification=0.4648, bbox_regression=0.3792), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.8978 (classification=0.4871, bbox_regression=0.4106), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9140, LOSS_CLASSIFICATION=0.5262, LOSS_BBOX_REGRESSION=0.3878, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2530 MiB
[RTN] tracker > rodada 8 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2530 MiB, RAM pico=5514 MiB, energia GPU=2231 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=1.0859 (classification=0.6460, bbox_regression=0.4399), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=1.0038 (classification=0.5512, bbox_regression=0.4526), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0479, LOSS_CLASSIFICATION=0.6241, LOSS_BBOX_REGRESSION=0.4238, BOXES=3214.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2643 MiB
[RTN] tracker > rodada 8 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2643 MiB, RAM pico=5580 MiB, energia GPU=2110 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.04s, RAM pico=5220 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=11.65 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=40, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 8: PRECISION=0.7872, RECALL=0.8464, F1=0.8157, AP_TESE=0.7849, AP_VOC=0.8628, AP50=0.5298, F1_IOU50=0.6110, THRESHOLD=0.5000, PREDICTIONS=329.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8200
[RTN] fl/ckpt > sem melhora: AP atual=0.8628, melhor=0.8646 (rodada 7)
[RTN] fl/srv > rodada 8/30 concluida em 47s; loss_treino=0.9722, F1_val=0.8157, AP_VOC_val=0.8628
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.7455 (classification=0.3326, bbox_regression=0.4130), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8067, LOSS_CLASSIFICATION=0.3929, LOSS_BBOX_REGRESSION=0.4139, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2548 MiB, RAM pico=5607 MiB, energia GPU=1516 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=1.0124 (classification=0.5624, bbox_regression=0.4501), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=1.0099, LOSS_CLASSIFICATION=0.5683, LOSS_BBOX_REGRESSION=0.4416, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2593 MiB
[RTN] tracker > rodada 9 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5506 MiB, energia GPU=1344 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=0.8890 (classification=0.4429, bbox_regression=0.4460), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=0.8957 (classification=0.4634, bbox_regression=0.4324), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9850, LOSS_CLASSIFICATION=0.5479, LOSS_BBOX_REGRESSION=0.4370, BOXES=5759.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 9 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2639 MiB, RAM pico=5523 MiB, energia GPU=2288 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=0.7450 (classification=0.3164, bbox_regression=0.4287), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=1.0309 (classification=0.6237, bbox_regression=0.4072), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8943, LOSS_CLASSIFICATION=0.5182, LOSS_BBOX_REGRESSION=0.3761, BOXES=819.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2524 MiB
[RTN] tracker > rodada 9 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5425 MiB, energia GPU=2222 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=0.9735 (classification=0.5411, bbox_regression=0.4324), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=0.8532 (classification=0.4194, bbox_regression=0.4338), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8491, LOSS_CLASSIFICATION=0.4381, LOSS_BBOX_REGRESSION=0.4111, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2639 MiB, RAM pico=5431 MiB, energia GPU=2133 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.06s, RAM pico=5239 MiB (+112; modelos em memoria=972 MiB), comunicacao acumulada=13.11 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 9: PRECISION=0.7507, RECALL=0.8856, F1=0.8126, AP_TESE=0.8056, AP_VOC=0.8726, AP50=0.5357, F1_IOU50=0.6147, THRESHOLD=0.5000, PREDICTIONS=361.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8308
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8646 -> 0.8726 na rodada 9; limiar escolhido=0.60
[RTN] fl/srv > rodada 9/30 concluida em 47s; loss_treino=0.9096, F1_val=0.8126, AP_VOC_val=0.8726
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.7511 (classification=0.3497, bbox_regression=0.4014), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7933, LOSS_CLASSIFICATION=0.3912, LOSS_BBOX_REGRESSION=0.4021, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2548 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5667 MiB, energia GPU=1443 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=0.9829 (classification=0.5588, bbox_regression=0.4240), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9888, LOSS_CLASSIFICATION=0.5628, LOSS_BBOX_REGRESSION=0.4260, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2592 MiB
[RTN] tracker > rodada 10 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2592 MiB, RAM pico=5640 MiB, energia GPU=1419 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=0.8514 (classification=0.4691, bbox_regression=0.3823), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=0.8913 (classification=0.4648, bbox_regression=0.4266), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9457, LOSS_CLASSIFICATION=0.5202, LOSS_BBOX_REGRESSION=0.4255, BOXES=5737.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2642 MiB
[RTN] tracker > rodada 10 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2642 MiB, RAM pico=5586 MiB, energia GPU=2295 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.6350 (classification=0.2924, bbox_regression=0.3426), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.8734 (classification=0.4787, bbox_regression=0.3948), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8597, LOSS_CLASSIFICATION=0.5077, LOSS_BBOX_REGRESSION=0.3520, BOXES=889.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2526 MiB
[RTN] tracker > rodada 10 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2526 MiB, RAM pico=5616 MiB, energia GPU=2212 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=0.9245 (classification=0.5243, bbox_regression=0.4001), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.8696 (classification=0.4735, bbox_regression=0.3960), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8580, LOSS_CLASSIFICATION=0.4609, LOSS_BBOX_REGRESSION=0.3971, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2641 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.6s (9.5s/epoca), VRAM pico=2641 MiB, RAM pico=5653 MiB, energia GPU=2123 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.04s, RAM pico=5239 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=14.56 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 10: PRECISION=0.7890, RECALL=0.8922, F1=0.8374, AP_TESE=0.8166, AP_VOC=0.8748, AP50=0.5769, F1_IOU50=0.6687, THRESHOLD=0.5000, PREDICTIONS=346.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8386
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8726 -> 0.8748 na rodada 10; limiar escolhido=0.55
[RTN] fl/srv > rodada 10/30 concluida em 47s; loss_treino=0.8886, F1_val=0.8374, AP_VOC_val=0.8748
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.6679 (classification=0.3031, bbox_regression=0.3648), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7692, LOSS_CLASSIFICATION=0.3758, LOSS_BBOX_REGRESSION=0.3933, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2551 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2551 MiB, RAM pico=5639 MiB, energia GPU=1463 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=1.1647 (classification=0.7579, bbox_regression=0.4068), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9723, LOSS_CLASSIFICATION=0.5571, LOSS_BBOX_REGRESSION=0.4152, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2590 MiB
[RTN] tracker > rodada 11 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5632 MiB, energia GPU=1403 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.7140 (classification=0.3229, bbox_regression=0.3912), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=0.9212 (classification=0.4991, bbox_regression=0.4221), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9292, LOSS_CLASSIFICATION=0.5163, LOSS_BBOX_REGRESSION=0.4129, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 11 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2638 MiB, RAM pico=5627 MiB, energia GPU=2250 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.7940 (classification=0.3990, bbox_regression=0.3950), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=1.4012 (classification=0.9723, bbox_regression=0.4289), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9883, LOSS_CLASSIFICATION=0.6294, LOSS_BBOX_REGRESSION=0.3589, BOXES=856.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 11 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2523 MiB, RAM pico=5576 MiB, energia GPU=1795 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=0.8077 (classification=0.4132, bbox_regression=0.3945), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=0.7225 (classification=0.3314, bbox_regression=0.3911), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9542, LOSS_CLASSIFICATION=0.5673, LOSS_BBOX_REGRESSION=0.3868, BOXES=3179.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2655 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2655 MiB, RAM pico=5540 MiB, energia GPU=1933 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.05s, RAM pico=5236 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=16.02 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 11: PRECISION=0.7736, RECALL=0.8824, F1=0.8244, AP_TESE=0.8138, AP_VOC=0.8756, AP50=0.5818, F1_IOU50=0.6504, THRESHOLD=0.5000, PREDICTIONS=349.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8282
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8748 -> 0.8756 na rodada 11; limiar escolhido=0.60
[RTN] fl/srv > rodada 11/30 concluida em 47s; loss_treino=0.9305, F1_val=0.8244, AP_VOC_val=0.8756
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.7854 (classification=0.3921, bbox_regression=0.3933), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7664, LOSS_CLASSIFICATION=0.3788, LOSS_BBOX_REGRESSION=0.3876, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 12 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5679 MiB, energia GPU=1576 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.8953 (classification=0.5072, bbox_regression=0.3881), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9494, LOSS_CLASSIFICATION=0.5441, LOSS_BBOX_REGRESSION=0.4053, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2589 MiB
[RTN] tracker > rodada 12 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2589 MiB, RAM pico=5615 MiB, energia GPU=1412 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=1.0830 (classification=0.6497, bbox_regression=0.4333), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=0.8320 (classification=0.4180, bbox_regression=0.4140), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.8995, LOSS_CLASSIFICATION=0.4914, LOSS_BBOX_REGRESSION=0.4081, BOXES=5812.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 12 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2639 MiB, RAM pico=5553 MiB, energia GPU=2412 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.6459 (classification=0.2819, bbox_regression=0.3641), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=1.8013 (classification=1.4941, bbox_regression=0.3071), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7419, LOSS_CLASSIFICATION=0.4038, LOSS_BBOX_REGRESSION=0.3381, BOXES=811.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2518 MiB
[RTN] tracker > rodada 12 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2518 MiB, RAM pico=5569 MiB, energia GPU=2314 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.7733 (classification=0.3922, bbox_regression=0.3811), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=0.6209 (classification=0.2792, bbox_regression=0.3416), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9494, LOSS_CLASSIFICATION=0.5720, LOSS_BBOX_REGRESSION=0.3774, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2638 MiB, RAM pico=5612 MiB, energia GPU=2058 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.04s, RAM pico=5234 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=17.47 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 12: PRECISION=0.7708, RECALL=0.8791, F1=0.8214, AP_TESE=0.8056, AP_VOC=0.8711, AP50=0.6417, F1_IOU50=0.6931, THRESHOLD=0.5000, PREDICTIONS=349.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8267
[RTN] fl/ckpt > sem melhora: AP atual=0.8711, melhor=0.8756 (rodada 11)
[RTN] fl/srv > rodada 12/30 concluida em 47s; loss_treino=0.8599, F1_val=0.8214, AP_VOC_val=0.8711
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.6778 (classification=0.3100, bbox_regression=0.3678), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7549, LOSS_CLASSIFICATION=0.3714, LOSS_BBOX_REGRESSION=0.3835, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2547 MiB
[RTN] tracker > rodada 13 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2547 MiB, RAM pico=5655 MiB, energia GPU=1479 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=1.0565 (classification=0.6405, bbox_regression=0.4160), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9430, LOSS_CLASSIFICATION=0.5468, LOSS_BBOX_REGRESSION=0.3961, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2589 MiB
[RTN] tracker > rodada 13 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2589 MiB, RAM pico=5631 MiB, energia GPU=1403 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.9394 (classification=0.5224, bbox_regression=0.4170), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.8620 (classification=0.4391, bbox_regression=0.4229), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9772, LOSS_CLASSIFICATION=0.5744, LOSS_BBOX_REGRESSION=0.4028, BOXES=5803.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2637 MiB
[RTN] tracker > rodada 13 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2637 MiB, RAM pico=5647 MiB, energia GPU=2453 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=0.5957 (classification=0.3238, bbox_regression=0.2719), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.6556 (classification=0.3290, bbox_regression=0.3266), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7597, LOSS_CLASSIFICATION=0.4132, LOSS_BBOX_REGRESSION=0.3465, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2525 MiB
[RTN] tracker > rodada 13 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2525 MiB, RAM pico=5627 MiB, energia GPU=2237 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.7622 (classification=0.3745, bbox_regression=0.3878), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.6736 (classification=0.3073, bbox_regression=0.3664), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8320, LOSS_CLASSIFICATION=0.4559, LOSS_BBOX_REGRESSION=0.3761, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2643 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2643 MiB, RAM pico=5624 MiB, energia GPU=2178 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.04s, RAM pico=5235 MiB (+4; modelos em memoria=972 MiB), comunicacao acumulada=18.93 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 13: PRECISION=0.7657, RECALL=0.8758, F1=0.8171, AP_TESE=0.7936, AP_VOC=0.8641, AP50=0.6239, F1_IOU50=0.6921, THRESHOLD=0.5000, PREDICTIONS=350.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8270
[RTN] fl/ckpt > sem melhora: AP atual=0.8641, melhor=0.8756 (rodada 11)
[RTN] fl/srv > rodada 13/30 concluida em 47s; loss_treino=0.8549, F1_val=0.8171, AP_VOC_val=0.8641
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.6824 (classification=0.3201, bbox_regression=0.3623), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7398, LOSS_CLASSIFICATION=0.3625, LOSS_BBOX_REGRESSION=0.3773, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2552 MiB
[RTN] tracker > rodada 14 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2552 MiB, RAM pico=5701 MiB, energia GPU=1489 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=0.8094 (classification=0.4396, bbox_regression=0.3699), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9146, LOSS_CLASSIFICATION=0.5258, LOSS_BBOX_REGRESSION=0.3888, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2597 MiB
[RTN] tracker > rodada 14 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2597 MiB, RAM pico=5674 MiB, energia GPU=1343 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.8966 (classification=0.4937, bbox_regression=0.4029), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=0.9435 (classification=0.5230, bbox_regression=0.4205), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9084, LOSS_CLASSIFICATION=0.5083, LOSS_BBOX_REGRESSION=0.4001, BOXES=5791.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 14 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2638 MiB, RAM pico=5583 MiB, energia GPU=2365 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=0.8423 (classification=0.5832, bbox_regression=0.2591), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.6031 (classification=0.3738, bbox_regression=0.2293), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8169, LOSS_CLASSIFICATION=0.4883, LOSS_BBOX_REGRESSION=0.3285, BOXES=852.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 14 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2522 MiB, RAM pico=5597 MiB, energia GPU=2168 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.7727 (classification=0.3955, bbox_regression=0.3771), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.6991 (classification=0.3520, bbox_regression=0.3471), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7390, LOSS_CLASSIFICATION=0.3747, LOSS_BBOX_REGRESSION=0.3643, BOXES=3221.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2651 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.3s (9.2s/epoca), VRAM pico=2651 MiB, RAM pico=5661 MiB, energia GPU=2055 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.04s, RAM pico=5236 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=20.39 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 14: PRECISION=0.7714, RECALL=0.8824, F1=0.8232, AP_TESE=0.8091, AP_VOC=0.8695, AP50=0.6391, F1_IOU50=0.6982, THRESHOLD=0.5000, PREDICTIONS=350.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8314
[RTN] fl/ckpt > sem melhora: AP atual=0.8695, melhor=0.8756 (rodada 11)
[RTN] fl/srv > rodada 14/30 concluida em 45s; loss_treino=0.8243, F1_val=0.8232, AP_VOC_val=0.8695
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.7178 (classification=0.3443, bbox_regression=0.3734), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7363, LOSS_CLASSIFICATION=0.3609, LOSS_BBOX_REGRESSION=0.3754, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2547 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5655 MiB, energia GPU=1515 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.7852 (classification=0.4191, bbox_regression=0.3661), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8977, LOSS_CLASSIFICATION=0.5112, LOSS_BBOX_REGRESSION=0.3865, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2593 MiB
[RTN] tracker > rodada 15 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5619 MiB, energia GPU=1368 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=0.9775 (classification=0.5538, bbox_regression=0.4237), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=0.8649 (classification=0.4714, bbox_regression=0.3935), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8781, LOSS_CLASSIFICATION=0.4811, LOSS_BBOX_REGRESSION=0.3970, BOXES=5773.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 15 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2638 MiB, RAM pico=5661 MiB, energia GPU=2444 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=2.1949 (classification=1.9491, bbox_regression=0.2458), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.7102 (classification=0.3248, bbox_regression=0.3855), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7461, LOSS_CLASSIFICATION=0.4111, LOSS_BBOX_REGRESSION=0.3350, BOXES=829.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2526 MiB
[RTN] tracker > rodada 15 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2526 MiB, RAM pico=5613 MiB, energia GPU=2224 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.8320 (classification=0.4340, bbox_regression=0.3979), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.7674 (classification=0.3816, bbox_regression=0.3858), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7849, LOSS_CLASSIFICATION=0.4258, LOSS_BBOX_REGRESSION=0.3590, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2642 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2642 MiB, RAM pico=5566 MiB, energia GPU=2010 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.04s, RAM pico=5250 MiB (+14; modelos em memoria=972 MiB), comunicacao acumulada=21.84 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 15: PRECISION=0.7827, RECALL=0.8595, F1=0.8193, AP_TESE=0.7910, AP_VOC=0.8730, AP50=0.6682, F1_IOU50=0.7103, THRESHOLD=0.5000, PREDICTIONS=336.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8320
[RTN] fl/ckpt > sem melhora: AP atual=0.8730, melhor=0.8756 (rodada 11)
[RTN] fl/srv > rodada 15/30 concluida em 45s; loss_treino=0.8072, F1_val=0.8193, AP_VOC_val=0.8730
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.7804 (classification=0.4189, bbox_regression=0.3615), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7440, LOSS_CLASSIFICATION=0.3699, LOSS_BBOX_REGRESSION=0.3740, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2551 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.6s (6.5s/epoca), VRAM pico=2551 MiB, RAM pico=5707 MiB, energia GPU=1456 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.8328 (classification=0.4697, bbox_regression=0.3631), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8839, LOSS_CLASSIFICATION=0.5024, LOSS_BBOX_REGRESSION=0.3815, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 16 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5664 MiB, energia GPU=1380 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=0.9079 (classification=0.4916, bbox_regression=0.4163), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8283 (classification=0.4579, bbox_regression=0.3704), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8608, LOSS_CLASSIFICATION=0.4720, LOSS_BBOX_REGRESSION=0.3888, BOXES=5801.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 16 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2642 MiB, RAM pico=5645 MiB, energia GPU=2424 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=0.5295 (classification=0.2698, bbox_regression=0.2596), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.7605 (classification=0.4138, bbox_regression=0.3467), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.6537, LOSS_CLASSIFICATION=0.3265, LOSS_BBOX_REGRESSION=0.3272, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2527 MiB
[RTN] tracker > rodada 16 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2527 MiB, RAM pico=5679 MiB, energia GPU=2210 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.7173 (classification=0.3678, bbox_regression=0.3495), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.6786 (classification=0.3341, bbox_regression=0.3445), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7185, LOSS_CLASSIFICATION=0.3626, LOSS_BBOX_REGRESSION=0.3559, BOXES=3195.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2649 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2649 MiB, RAM pico=5656 MiB, energia GPU=2075 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.04s, RAM pico=5252 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=23.30 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 16: PRECISION=0.7683, RECALL=0.8562, F1=0.8099, AP_TESE=0.7890, AP_VOC=0.8702, AP50=0.5985, F1_IOU50=0.6739, THRESHOLD=0.5000, PREDICTIONS=341.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8291
[RTN] fl/ckpt > sem melhora: AP atual=0.8702, melhor=0.8756 (rodada 11)
[RTN] fl/srv > rodada 16/30 concluida em 46s; loss_treino=0.7654, F1_val=0.8099, AP_VOC_val=0.8702
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.7037 (classification=0.3391, bbox_regression=0.3647), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7261, LOSS_CLASSIFICATION=0.3547, LOSS_BBOX_REGRESSION=0.3714, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 17 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5667 MiB, energia GPU=1461 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=0.8284 (classification=0.4736, bbox_regression=0.3548), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8751, LOSS_CLASSIFICATION=0.4993, LOSS_BBOX_REGRESSION=0.3758, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2589 MiB
[RTN] tracker > rodada 17 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5661 MiB, energia GPU=1408 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.8115 (classification=0.4347, bbox_regression=0.3768), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=0.7879 (classification=0.4135, bbox_regression=0.3743), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8586, LOSS_CLASSIFICATION=0.4671, LOSS_BBOX_REGRESSION=0.3915, BOXES=5782.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 17 cliente 2: treino=10.8s (10.7s/epoca), VRAM pico=2634 MiB, RAM pico=5666 MiB, energia GPU=2407 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.7324 (classification=0.3806, bbox_regression=0.3517), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=1.0359 (classification=0.6938, bbox_regression=0.3420), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.6581, LOSS_CLASSIFICATION=0.3232, LOSS_BBOX_REGRESSION=0.3348, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2531 MiB
[RTN] tracker > rodada 17 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2531 MiB, RAM pico=5661 MiB, energia GPU=2282 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.7263 (classification=0.3268, bbox_regression=0.3996), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.5923 (classification=0.2572, bbox_regression=0.3350), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7146, LOSS_CLASSIFICATION=0.3531, LOSS_BBOX_REGRESSION=0.3615, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 17 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2640 MiB, RAM pico=5599 MiB, energia GPU=2036 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.04s, RAM pico=5252 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=24.76 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 17: PRECISION=0.7755, RECALL=0.8693, F1=0.8197, AP_TESE=0.8040, AP_VOC=0.8781, AP50=0.6440, F1_IOU50=0.6810, THRESHOLD=0.5000, PREDICTIONS=343.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8243
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8756 -> 0.8781 na rodada 17; limiar escolhido=0.55
[RTN] fl/srv > rodada 17/30 concluida em 46s; loss_treino=0.7611, F1_val=0.8197, AP_VOC_val=0.8781
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.7146 (classification=0.3440, bbox_regression=0.3706), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7300, LOSS_CLASSIFICATION=0.3590, LOSS_BBOX_REGRESSION=0.3710, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 18 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5684 MiB, energia GPU=1503 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=0.8601 (classification=0.4965, bbox_regression=0.3635), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8685, LOSS_CLASSIFICATION=0.4938, LOSS_BBOX_REGRESSION=0.3747, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 18 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2588 MiB, RAM pico=5656 MiB, energia GPU=1428 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.7821 (classification=0.4150, bbox_regression=0.3670), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.7688 (classification=0.3941, bbox_regression=0.3747), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8446, LOSS_CLASSIFICATION=0.4590, LOSS_BBOX_REGRESSION=0.3856, BOXES=5781.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 18 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2638 MiB, RAM pico=5602 MiB, energia GPU=2466 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.9007 (classification=0.5329, bbox_regression=0.3678), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.5975 (classification=0.2523, bbox_regression=0.3452), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.6920, LOSS_CLASSIFICATION=0.3605, LOSS_BBOX_REGRESSION=0.3315, BOXES=896.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 18 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2525 MiB, RAM pico=5599 MiB, energia GPU=2212 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=0.7240 (classification=0.3494, bbox_regression=0.3746), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.6934 (classification=0.3251, bbox_regression=0.3683), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7808, LOSS_CLASSIFICATION=0.4287, LOSS_BBOX_REGRESSION=0.3520, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2655 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.8s (9.7s/epoca), VRAM pico=2655 MiB, RAM pico=5609 MiB, energia GPU=2152 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.04s, RAM pico=5250 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=26.21 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=41, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 18: PRECISION=0.7294, RECALL=0.8987, F1=0.8053, AP_TESE=0.8156, AP_VOC=0.8728, AP50=0.6857, F1_IOU50=0.6999, THRESHOLD=0.5000, PREDICTIONS=377.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8202
[RTN] fl/ckpt > sem melhora: AP atual=0.8728, melhor=0.8781 (rodada 17)
[RTN] fl/srv > rodada 18/30 concluida em 47s; loss_treino=0.7801, F1_val=0.8053, AP_VOC_val=0.8728
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.7235 (classification=0.3628, bbox_regression=0.3607), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7176, LOSS_CLASSIFICATION=0.3497, LOSS_BBOX_REGRESSION=0.3679, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5650 MiB, energia GPU=1483 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=0.7420 (classification=0.3800, bbox_regression=0.3621), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8651, LOSS_CLASSIFICATION=0.4908, LOSS_BBOX_REGRESSION=0.3743, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2591 MiB
[RTN] tracker > rodada 19 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2591 MiB, RAM pico=5652 MiB, energia GPU=1400 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=0.9155 (classification=0.5301, bbox_regression=0.3853), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.6193 (classification=0.2761, bbox_regression=0.3432), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8309, LOSS_CLASSIFICATION=0.4473, LOSS_BBOX_REGRESSION=0.3837, BOXES=5769.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 19 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2639 MiB, RAM pico=5670 MiB, energia GPU=2411 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=0.3627 (classification=0.1599, bbox_regression=0.2028), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.6625 (classification=0.3350, bbox_regression=0.3274), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7826, LOSS_CLASSIFICATION=0.4541, LOSS_BBOX_REGRESSION=0.3285, BOXES=871.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2522 MiB
[RTN] tracker > rodada 19 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2522 MiB, RAM pico=5646 MiB, energia GPU=2258 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.7037 (classification=0.3459, bbox_regression=0.3577), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.6296 (classification=0.3023, bbox_regression=0.3274), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7907, LOSS_CLASSIFICATION=0.4397, LOSS_BBOX_REGRESSION=0.3510, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2653 MiB
[RTN] tracker > rodada 19 cliente 4: treino=10.0s (10.0s/epoca), VRAM pico=2653 MiB, RAM pico=5584 MiB, energia GPU=2155 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.05s, RAM pico=5250 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=27.67 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 19: PRECISION=0.7486, RECALL=0.8856, F1=0.8114, AP_TESE=0.8101, AP_VOC=0.8760, AP50=0.6695, F1_IOU50=0.6916, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8285
[RTN] fl/ckpt > sem melhora: AP atual=0.8760, melhor=0.8781 (rodada 17)
[RTN] fl/srv > rodada 19/30 concluida em 47s; loss_treino=0.7980, F1_val=0.8114, AP_VOC_val=0.8760
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.6665 (classification=0.2957, bbox_regression=0.3708), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7210, LOSS_CLASSIFICATION=0.3531, LOSS_BBOX_REGRESSION=0.3679, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2553 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2553 MiB, RAM pico=5695 MiB, energia GPU=1451 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.9395 (classification=0.5545, bbox_regression=0.3850), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8638, LOSS_CLASSIFICATION=0.4922, LOSS_BBOX_REGRESSION=0.3716, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2588 MiB, RAM pico=5681 MiB, energia GPU=1328 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.9595 (classification=0.5495, bbox_regression=0.4100), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.7564 (classification=0.3927, bbox_regression=0.3637), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8545, LOSS_CLASSIFICATION=0.4761, LOSS_BBOX_REGRESSION=0.3784, BOXES=5740.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2640 MiB
[RTN] tracker > rodada 20 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2640 MiB, RAM pico=5706 MiB, energia GPU=2386 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.6639 (classification=0.3237, bbox_regression=0.3403), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.4536 (classification=0.1657, bbox_regression=0.2879), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.6762, LOSS_CLASSIFICATION=0.3526, LOSS_BBOX_REGRESSION=0.3236, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2528 MiB
[RTN] tracker > rodada 20 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2528 MiB, RAM pico=5588 MiB, energia GPU=2260 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.5934 (classification=0.2538, bbox_regression=0.3395), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.8150 (classification=0.4243, bbox_regression=0.3907), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8065, LOSS_CLASSIFICATION=0.4560, LOSS_BBOX_REGRESSION=0.3505, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2656 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2656 MiB, RAM pico=5623 MiB, energia GPU=2166 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.05s, RAM pico=5242 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=29.12 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 20: PRECISION=0.7535, RECALL=0.8889, F1=0.8156, AP_TESE=0.8156, AP_VOC=0.8789, AP50=0.6692, F1_IOU50=0.6987, THRESHOLD=0.5000, PREDICTIONS=361.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8237
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8781 -> 0.8789 na rodada 20; limiar escolhido=0.60
[RTN] fl/srv > rodada 20/30 concluida em 47s; loss_treino=0.7826, F1_val=0.8156, AP_VOC_val=0.8789
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.7534 (classification=0.3752, bbox_regression=0.3782), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7260, LOSS_CLASSIFICATION=0.3602, LOSS_BBOX_REGRESSION=0.3658, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2547 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2547 MiB, RAM pico=5671 MiB, energia GPU=1463 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=0.9960 (classification=0.6069, bbox_regression=0.3890), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8666, LOSS_CLASSIFICATION=0.4959, LOSS_BBOX_REGRESSION=0.3707, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2590 MiB
[RTN] tracker > rodada 21 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2590 MiB, RAM pico=5669 MiB, energia GPU=1414 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.8019 (classification=0.4247, bbox_regression=0.3772), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=0.7561 (classification=0.3966, bbox_regression=0.3595), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8410, LOSS_CLASSIFICATION=0.4566, LOSS_BBOX_REGRESSION=0.3845, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 21 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5678 MiB, energia GPU=2358 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.6077 (classification=0.2568, bbox_regression=0.3509), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=0.5642 (classification=0.2637, bbox_regression=0.3005), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.6665, LOSS_CLASSIFICATION=0.3349, LOSS_BBOX_REGRESSION=0.3316, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2526 MiB
[RTN] tracker > rodada 21 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2526 MiB, RAM pico=5654 MiB, energia GPU=2143 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.5451 (classification=0.2230, bbox_regression=0.3221), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=0.6104 (classification=0.2662, bbox_regression=0.3441), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.6984, LOSS_CLASSIFICATION=0.3520, LOSS_BBOX_REGRESSION=0.3464, BOXES=3207.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2646 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2646 MiB, RAM pico=5659 MiB, energia GPU=2129 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.05s, RAM pico=5246 MiB (+4; modelos em memoria=972 MiB), comunicacao acumulada=30.58 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 21: PRECISION=0.7736, RECALL=0.8824, F1=0.8244, AP_TESE=0.8111, AP_VOC=0.8798, AP50=0.6569, F1_IOU50=0.6992, THRESHOLD=0.5000, PREDICTIONS=349.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8289
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8789 -> 0.8798 na rodada 21; limiar escolhido=0.60
[RTN] fl/srv > rodada 21/30 concluida em 46s; loss_treino=0.7539, F1_val=0.8244, AP_VOC_val=0.8798
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.7573 (classification=0.3814, bbox_regression=0.3758), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7257, LOSS_CLASSIFICATION=0.3575, LOSS_BBOX_REGRESSION=0.3682, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2553 MiB
[RTN] tracker > rodada 22 cliente 0: treino=7.0s (7.0s/epoca), VRAM pico=2553 MiB, RAM pico=5697 MiB, energia GPU=1515 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.8687 (classification=0.4998, bbox_regression=0.3690), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8665, LOSS_CLASSIFICATION=0.4967, LOSS_BBOX_REGRESSION=0.3699, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 22 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5675 MiB, energia GPU=1348 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.7359 (classification=0.3864, bbox_regression=0.3495), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.6704 (classification=0.3384, bbox_regression=0.3321), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8584, LOSS_CLASSIFICATION=0.4748, LOSS_BBOX_REGRESSION=0.3836, BOXES=5745.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2640 MiB
[RTN] tracker > rodada 22 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2640 MiB, RAM pico=5604 MiB, energia GPU=2536 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.6291 (classification=0.2944, bbox_regression=0.3347), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=0.5106 (classification=0.2057, bbox_regression=0.3049), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6484, LOSS_CLASSIFICATION=0.3371, LOSS_BBOX_REGRESSION=0.3113, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 22 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2523 MiB, RAM pico=5578 MiB, energia GPU=2148 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.6409 (classification=0.2917, bbox_regression=0.3492), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=0.5198 (classification=0.2220, bbox_regression=0.2978), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6959, LOSS_CLASSIFICATION=0.3480, LOSS_BBOX_REGRESSION=0.3479, BOXES=3187.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2650 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2650 MiB, RAM pico=5659 MiB, energia GPU=2092 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.04s, RAM pico=5242 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=32.04 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 22: PRECISION=0.7514, RECALL=0.8791, F1=0.8102, AP_TESE=0.8121, AP_VOC=0.8797, AP50=0.6551, F1_IOU50=0.6807, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8248
[RTN] fl/ckpt > sem melhora: AP atual=0.8797, melhor=0.8798 (rodada 21)
[RTN] fl/srv > rodada 22/30 concluida em 47s; loss_treino=0.7534, F1_val=0.8102, AP_VOC_val=0.8797
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.7181 (classification=0.3519, bbox_regression=0.3662), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7178, LOSS_CLASSIFICATION=0.3513, LOSS_BBOX_REGRESSION=0.3665, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5687 MiB, energia GPU=1448 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.8583 (classification=0.4805, bbox_regression=0.3778), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8747, LOSS_CLASSIFICATION=0.5046, LOSS_BBOX_REGRESSION=0.3702, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2592 MiB
[RTN] tracker > rodada 23 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2592 MiB, RAM pico=5660 MiB, energia GPU=1321 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.7279 (classification=0.3745, bbox_regression=0.3534), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.8395 (classification=0.4627, bbox_regression=0.3769), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8280, LOSS_CLASSIFICATION=0.4513, LOSS_BBOX_REGRESSION=0.3767, BOXES=5762.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2633 MiB
[RTN] tracker > rodada 23 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2633 MiB, RAM pico=5691 MiB, energia GPU=2429 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=2.2040 (classification=1.9800, bbox_regression=0.2240), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.6857 (classification=0.3261, bbox_regression=0.3596), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7238, LOSS_CLASSIFICATION=0.4031, LOSS_BBOX_REGRESSION=0.3207, BOXES=887.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2528 MiB
[RTN] tracker > rodada 23 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2528 MiB, RAM pico=5685 MiB, energia GPU=2259 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.7135 (classification=0.3597, bbox_regression=0.3538), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.5568 (classification=0.2324, bbox_regression=0.3243), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7423, LOSS_CLASSIFICATION=0.3897, LOSS_BBOX_REGRESSION=0.3526, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2647 MiB, RAM pico=5628 MiB, energia GPU=2107 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.04s, RAM pico=5241 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=33.49 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 23: PRECISION=0.7599, RECALL=0.8791, F1=0.8152, AP_TESE=0.8037, AP_VOC=0.8783, AP50=0.6525, F1_IOU50=0.6970, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8297
[RTN] fl/ckpt > sem melhora: AP atual=0.8783, melhor=0.8798 (rodada 21)
[RTN] fl/srv > rodada 23/30 concluida em 46s; loss_treino=0.7739, F1_val=0.8152, AP_VOC_val=0.8783
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.7049 (classification=0.3345, bbox_regression=0.3704), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7230, LOSS_CLASSIFICATION=0.3577, LOSS_BBOX_REGRESSION=0.3653, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2550 MiB, RAM pico=5688 MiB, energia GPU=1412 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=1.0556 (classification=0.6548, bbox_regression=0.4007), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8599, LOSS_CLASSIFICATION=0.4896, LOSS_BBOX_REGRESSION=0.3703, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2592 MiB
[RTN] tracker > rodada 24 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2592 MiB, RAM pico=5676 MiB, energia GPU=1345 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.8725 (classification=0.4873, bbox_regression=0.3852), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.8436 (classification=0.4630, bbox_regression=0.3806), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8376, LOSS_CLASSIFICATION=0.4566, LOSS_BBOX_REGRESSION=0.3810, BOXES=5796.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2639 MiB
[RTN] tracker > rodada 24 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5614 MiB, energia GPU=2389 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=2.3694 (classification=2.0697, bbox_regression=0.2997), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.6041 (classification=0.2545, bbox_regression=0.3496), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6982, LOSS_CLASSIFICATION=0.3764, LOSS_BBOX_REGRESSION=0.3217, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 24 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2521 MiB, RAM pico=5604 MiB, energia GPU=2247 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.6407 (classification=0.2822, bbox_regression=0.3585), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.7800 (classification=0.4151, bbox_regression=0.3649), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6854, LOSS_CLASSIFICATION=0.3365, LOSS_BBOX_REGRESSION=0.3489, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2655 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2655 MiB, RAM pico=5660 MiB, energia GPU=2126 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.04s, RAM pico=5242 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=34.95 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 24: PRECISION=0.7598, RECALL=0.8889, F1=0.8193, AP_TESE=0.8180, AP_VOC=0.8810, AP50=0.6537, F1_IOU50=0.6958, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8282
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8798 -> 0.8810 na rodada 24; limiar escolhido=0.60
[RTN] fl/srv > rodada 24/30 concluida em 45s; loss_treino=0.7563, F1_val=0.8193, AP_VOC_val=0.8810
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.8035 (classification=0.4399, bbox_regression=0.3636), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7234, LOSS_CLASSIFICATION=0.3589, LOSS_BBOX_REGRESSION=0.3645, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5662 MiB, energia GPU=1425 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7416 (classification=0.4083, bbox_regression=0.3334), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8480, LOSS_CLASSIFICATION=0.4772, LOSS_BBOX_REGRESSION=0.3709, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2593 MiB
[RTN] tracker > rodada 25 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2593 MiB, RAM pico=5625 MiB, energia GPU=1285 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.7827 (classification=0.4043, bbox_regression=0.3784), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.7637 (classification=0.4027, bbox_regression=0.3610), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8416, LOSS_CLASSIFICATION=0.4624, LOSS_BBOX_REGRESSION=0.3792, BOXES=5723.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 25 cliente 2: treino=10.1s (10.1s/epoca), VRAM pico=2636 MiB, RAM pico=5638 MiB, energia GPU=2283 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.7029 (classification=0.3272, bbox_regression=0.3757), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.7516 (classification=0.3842, bbox_regression=0.3674), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6940, LOSS_CLASSIFICATION=0.3761, LOSS_BBOX_REGRESSION=0.3178, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2520 MiB
[RTN] tracker > rodada 25 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2520 MiB, RAM pico=5628 MiB, energia GPU=2158 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.5527 (classification=0.2344, bbox_regression=0.3183), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.6888 (classification=0.3195, bbox_regression=0.3694), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7232, LOSS_CLASSIFICATION=0.3806, LOSS_BBOX_REGRESSION=0.3426, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2652 MiB, RAM pico=5610 MiB, energia GPU=2035 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.04s, RAM pico=5227 MiB (+24; modelos em memoria=972 MiB), comunicacao acumulada=36.41 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 25: PRECISION=0.7791, RECALL=0.8758, F1=0.8246, AP_TESE=0.8089, AP_VOC=0.8824, AP50=0.6506, F1_IOU50=0.6985, THRESHOLD=0.5000, PREDICTIONS=344.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8349
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8810 -> 0.8824 na rodada 25; limiar escolhido=0.55
[RTN] fl/srv > rodada 25/30 concluida em 44s; loss_treino=0.7632, F1_val=0.8246, AP_VOC_val=0.8824
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.6954 (classification=0.3336, bbox_regression=0.3618), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7231, LOSS_CLASSIFICATION=0.3577, LOSS_BBOX_REGRESSION=0.3654, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2547 MiB
[RTN] tracker > rodada 26 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5652 MiB, energia GPU=1471 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.8069 (classification=0.4407, bbox_regression=0.3662), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8643, LOSS_CLASSIFICATION=0.4921, LOSS_BBOX_REGRESSION=0.3722, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2597 MiB
[RTN] tracker > rodada 26 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2597 MiB, RAM pico=5660 MiB, energia GPU=1438 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=1.0089 (classification=0.5961, bbox_regression=0.4128), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.7831 (classification=0.4318, bbox_regression=0.3513), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8554, LOSS_CLASSIFICATION=0.4822, LOSS_BBOX_REGRESSION=0.3733, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2639 MiB
[RTN] tracker > rodada 26 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2639 MiB, RAM pico=5611 MiB, energia GPU=2335 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.5374 (classification=0.2494, bbox_regression=0.2880), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.5308 (classification=0.2172, bbox_regression=0.3136), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6710, LOSS_CLASSIFICATION=0.3543, LOSS_BBOX_REGRESSION=0.3167, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2523 MiB
[RTN] tracker > rodada 26 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2523 MiB, RAM pico=5567 MiB, energia GPU=2104 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.5498 (classification=0.2236, bbox_regression=0.3262), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.5802 (classification=0.2725, bbox_regression=0.3078), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6997, LOSS_CLASSIFICATION=0.3475, LOSS_BBOX_REGRESSION=0.3522, BOXES=3224.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2643 MiB
[RTN] tracker > rodada 26 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2643 MiB, RAM pico=5632 MiB, energia GPU=2038 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.04s, RAM pico=5228 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=37.86 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 26: PRECISION=0.7664, RECALL=0.8791, F1=0.8189, AP_TESE=0.8099, AP_VOC=0.8821, AP50=0.6735, F1_IOU50=0.7093, THRESHOLD=0.5000, PREDICTIONS=351.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8270
[RTN] fl/ckpt > sem melhora: AP atual=0.8821, melhor=0.8824 (rodada 25)
[RTN] fl/srv > rodada 26/30 concluida em 45s; loss_treino=0.7581, F1_val=0.8189, AP_VOC_val=0.8821
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.7202 (classification=0.3519, bbox_regression=0.3684), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7240, LOSS_CLASSIFICATION=0.3599, LOSS_BBOX_REGRESSION=0.3641, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2551 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2551 MiB, RAM pico=5703 MiB, energia GPU=1422 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.9145 (classification=0.5281, bbox_regression=0.3864), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8748, LOSS_CLASSIFICATION=0.5013, LOSS_BBOX_REGRESSION=0.3735, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2591 MiB
[RTN] tracker > rodada 27 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2591 MiB, RAM pico=5641 MiB, energia GPU=1329 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.8023 (classification=0.4201, bbox_regression=0.3822), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=0.8621 (classification=0.4614, bbox_regression=0.4007), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8281, LOSS_CLASSIFICATION=0.4508, LOSS_BBOX_REGRESSION=0.3773, BOXES=5747.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2635 MiB
[RTN] tracker > rodada 27 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2635 MiB, RAM pico=5656 MiB, energia GPU=2396 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.7221 (classification=0.3824, bbox_regression=0.3397), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.5960 (classification=0.2510, bbox_regression=0.3451), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7421, LOSS_CLASSIFICATION=0.4172, LOSS_BBOX_REGRESSION=0.3249, BOXES=841.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 27 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2522 MiB, RAM pico=5624 MiB, energia GPU=2238 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.6827 (classification=0.3353, bbox_regression=0.3473), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.7211 (classification=0.3556, bbox_regression=0.3654), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7095, LOSS_CLASSIFICATION=0.3604, LOSS_BBOX_REGRESSION=0.3491, BOXES=3200.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2647 MiB
[RTN] tracker > rodada 27 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2647 MiB, RAM pico=5589 MiB, energia GPU=1956 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.04s, RAM pico=5245 MiB (+14; modelos em memoria=972 MiB), comunicacao acumulada=39.32 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 27: PRECISION=0.7657, RECALL=0.8758, F1=0.8171, AP_TESE=0.8086, AP_VOC=0.8832, AP50=0.6509, F1_IOU50=0.6982, THRESHOLD=0.5000, PREDICTIONS=350.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8289
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8824 -> 0.8832 na rodada 27; limiar escolhido=0.55
[RTN] fl/srv > rodada 27/30 concluida em 45s; loss_treino=0.7719, F1_val=0.8171, AP_VOC_val=0.8832
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7839 (classification=0.3886, bbox_regression=0.3952), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7274, LOSS_CLASSIFICATION=0.3632, LOSS_BBOX_REGRESSION=0.3642, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2551 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2551 MiB, RAM pico=5677 MiB, energia GPU=1343 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.8870 (classification=0.4941, bbox_regression=0.3930), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8645, LOSS_CLASSIFICATION=0.4926, LOSS_BBOX_REGRESSION=0.3719, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2597 MiB
[RTN] tracker > rodada 28 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2597 MiB, RAM pico=5656 MiB, energia GPU=1249 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.7952 (classification=0.4017, bbox_regression=0.3935), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.8306 (classification=0.4459, bbox_regression=0.3846), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8522, LOSS_CLASSIFICATION=0.4765, LOSS_BBOX_REGRESSION=0.3758, BOXES=5765.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 28 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5652 MiB, energia GPU=2219 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.5173 (classification=0.2020, bbox_regression=0.3153), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.5484 (classification=0.2173, bbox_regression=0.3311), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7325, LOSS_CLASSIFICATION=0.4064, LOSS_BBOX_REGRESSION=0.3261, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2525 MiB
[RTN] tracker > rodada 28 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2525 MiB, RAM pico=5578 MiB, energia GPU=2011 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=0.9428 (classification=0.5171, bbox_regression=0.4257), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.7874 (classification=0.4243, bbox_regression=0.3631), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7253, LOSS_CLASSIFICATION=0.3765, LOSS_BBOX_REGRESSION=0.3487, BOXES=3248.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2651 MiB, RAM pico=5649 MiB, energia GPU=1851 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.04s, RAM pico=5246 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=40.77 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 28: PRECISION=0.7723, RECALL=0.8758, F1=0.8208, AP_TESE=0.8065, AP_VOC=0.8822, AP50=0.6528, F1_IOU50=0.6983, THRESHOLD=0.5000, PREDICTIONS=347.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8246
[RTN] fl/ckpt > sem melhora: AP atual=0.8822, melhor=0.8832 (rodada 27)
[RTN] fl/srv > rodada 28/30 concluida em 44s; loss_treino=0.7783, F1_val=0.8208, AP_VOC_val=0.8822
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.6620 (classification=0.3130, bbox_regression=0.3490), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7269, LOSS_CLASSIFICATION=0.3620, LOSS_BBOX_REGRESSION=0.3649, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 29 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2550 MiB, RAM pico=5677 MiB, energia GPU=1342 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=0.8221 (classification=0.4470, bbox_regression=0.3751), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8631, LOSS_CLASSIFICATION=0.4908, LOSS_BBOX_REGRESSION=0.3723, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 29 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2589 MiB, RAM pico=5661 MiB, energia GPU=1247 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=1.0331 (classification=0.6669, bbox_regression=0.3662), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.8882 (classification=0.5138, bbox_regression=0.3744), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8427, LOSS_CLASSIFICATION=0.4648, LOSS_BBOX_REGRESSION=0.3779, BOXES=5775.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 29 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2638 MiB, RAM pico=5680 MiB, energia GPU=2146 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=0.8129 (classification=0.4404, bbox_regression=0.3724), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.4903 (classification=0.2342, bbox_regression=0.2561), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6722, LOSS_CLASSIFICATION=0.3685, LOSS_BBOX_REGRESSION=0.3037, BOXES=752.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 29 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2524 MiB, RAM pico=5652 MiB, energia GPU=2004 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.6026 (classification=0.2581, bbox_regression=0.3445), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.7261 (classification=0.3663, bbox_regression=0.3597), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6945, LOSS_CLASSIFICATION=0.3531, LOSS_BBOX_REGRESSION=0.3414, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2647 MiB
[RTN] tracker > rodada 29 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2647 MiB, RAM pico=5687 MiB, energia GPU=1865 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.04s, RAM pico=5245 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=42.23 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 29: PRECISION=0.7591, RECALL=0.8856, F1=0.8175, AP_TESE=0.8130, AP_VOC=0.8847, AP50=0.6583, F1_IOU50=0.6968, THRESHOLD=0.5000, PREDICTIONS=357.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8245
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8832 -> 0.8847 na rodada 29; limiar escolhido=0.60
[RTN] fl/srv > rodada 29/30 concluida em 44s; loss_treino=0.7544, F1_val=0.8175, AP_VOC_val=0.8847
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.7963 (classification=0.4162, bbox_regression=0.3801), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7299, LOSS_CLASSIFICATION=0.3663, LOSS_BBOX_REGRESSION=0.3636, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 30 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5666 MiB, energia GPU=1352 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9327 (classification=0.5213, bbox_regression=0.4113), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8736, LOSS_CLASSIFICATION=0.5005, LOSS_BBOX_REGRESSION=0.3732, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 30 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2588 MiB, RAM pico=5666 MiB, energia GPU=1198 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.6999 (classification=0.3384, bbox_regression=0.3614), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.9667 (classification=0.5718, bbox_regression=0.3949), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8162, LOSS_CLASSIFICATION=0.4419, LOSS_BBOX_REGRESSION=0.3743, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 30 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2637 MiB, RAM pico=5712 MiB, energia GPU=2236 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.5266 (classification=0.2259, bbox_regression=0.3007), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.5572 (classification=0.2510, bbox_regression=0.3061), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7165, LOSS_CLASSIFICATION=0.3953, LOSS_BBOX_REGRESSION=0.3212, BOXES=806.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2521 MiB
[RTN] tracker > rodada 30 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2521 MiB, RAM pico=5602 MiB, energia GPU=2004 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.8010 (classification=0.4281, bbox_regression=0.3729), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.6424 (classification=0.3067, bbox_regression=0.3358), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7031, LOSS_CLASSIFICATION=0.3583, LOSS_BBOX_REGRESSION=0.3447, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2644 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.0s (9.0s/epoca), VRAM pico=2644 MiB, RAM pico=5631 MiB, energia GPU=1844 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.04s, RAM pico=5250 MiB (+4; modelos em memoria=972 MiB), comunicacao acumulada=43.69 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 30: PRECISION=0.7768, RECALL=0.8758, F1=0.8233, AP_TESE=0.8044, AP_VOC=0.8795, AP50=0.6594, F1_IOU50=0.7066, THRESHOLD=0.5000, PREDICTIONS=345.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8235
[RTN] fl/ckpt > sem melhora: AP atual=0.8795, melhor=0.8847 (rodada 29)
[RTN] fl/srv > rodada 30/30 concluida em 44s; loss_treino=0.7621, F1_val=0.8233, AP_VOC_val=0.8795
[RTN] OK: treino federado (fedavg) | 1377.8s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 29 com limiar 0.60
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=45, acertos(IoU 0.1)=33
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=21, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=50, acertos(IoU 0.1)=37
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=16, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=24, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=56, acertos(IoU 0.1)=39
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 18/40: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=20, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste 19/40: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 20/40: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 21/40: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste 22/40: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 23/40: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste 24/40: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 25/40: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 26/40: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 27/40: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=14, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=29, acertos(IoU 0.1)=24
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=24, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=24, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8392, RECALL=0.9007, F1=0.8688, AP_TESE=0.8603, AP_VOC=0.9228, AP50=0.6975, F1_IOU50=0.7384, THRESHOLD=0.5000, PREDICTIONS=659.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.60 (escolhido na validacao): PRECISION=0.9032, RECALL=0.8208, F1=0.8601, AP_TESE=0.7921, AP_VOC=0.9228, AP50=0.6975, F1_IOU50=0.7389, THRESHOLD=0.6000, PREDICTIONS=558.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.028s +- 0.003s, RAM +0 MiB (modelos em memoria=972 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.059s +- 0.001s, RAM +130 MiB (modelos em memoria=1667 MiB)
[RTN] OK: escalabilidade da agregacao | 0.9s
[codecarbon WARNING @ 09:22:54] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.69 GB (download 21.84 + upload 21.84) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.5 s |
[RTN] tracker > | tempo medio por epoca local | 8.5 s |
[RTN] tracker > | pico de VRAM num cliente | 2656 MiB |
[RTN] tracker > | pico de RAM (processo) | 5712 MiB |
[RTN] tracker > | energia da GPU nos clientes | 78.4 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.04 s |
[RTN] tracker > | pico de RAM na agregacao | +136 MiB medidos; 972 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.028, 10: 0.059 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 43: ok em 0.39 h
[RTN] sementes > ===== semente 44 (3/5) =====
[RTN] rtn/run > experimento federado: retinanet-fedavg
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fedavg-3/input codigo=/nfs/tmp/bernardozschaber/fedavg-3/input output=/output/seed_44
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fedavg', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_44', 'RETINA_SEED': '44', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=44, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 59 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/Annotation.csv (113694 bytes)
[RTN] rtn/dados > csv interpretado: 3145 linhas; colunas=['filename', 'xmin', 'ymin', 'xmax', 'ymax', 'label']
[RTN] rtn/dados > rotulos presentes: {'bacillus': 2941, 'cluster': 204}; o detector e de uma classe, entao todos contam como objeto positivo
[RTN] rtn/dados > anotacoes validas: 3145 caixas em 200 imagens; duplicatas removidas=0
[RTN] rtn/dados > tamanho das caixas (px originais, sqrt(area)): p10=51.4, mediana=72.3, p90=116.5; largura mediana=71.0, altura mediana=78.0
[RTN] rtn/dados > escala das imagens: 0.5533 (automatica (bacilo mediano -> 40 px)); bacilo mediano passa a ter ~40.0 px
[RTN] OK: ler o Annotation.csv | 0.0s
[RTN] INICIO: validar e carregar as imagens anotadas
[RTN] rtn/dados > imagem excluida por configuracao: S4F18.jpg
[RTN] rtn/dados > conferindo a leitura de 199 imagens anotadas
[RTN] rtn/dados > tamanho original das imagens: largura 794-2560, altura 797-2557
[RTN] rtn/dados > validacao das imagens concluida: legiveis=199, ignoradas=0; cache em RAM=589 MiB (199 imagens)
[RTN] OK: validar e carregar as imagens anotadas | 7.8s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.1s
[RTN] OK: construcao do Dataset | 8.0s
[RTN] INICIO: montar servidor e clientes
[RTN] rtn/modelo > iniciando a construcao do retinanet R50-FPN v2
[RTN] rtn/modelo > backbone pre-treinado COCO: True
[RTN] INICIO: carregar o detector e o backbone ResNet-50
[RTN] OK: carregar o detector e o backbone ResNet-50 | 0.4s
[RTN] INICIO: ajustar ancoras e cabeca de classificacao
[RTN] OK: ajustar ancoras e cabeca de classificacao | 0.0s
[RTN] rtn/modelo > ancoras: ((16, 20, 25), (32, 40, 51), (64, 81, 102), (128, 161, 203), (256, 323, 406)); classes=2 (inclui o fundo); camadas treinaveis do backbone=5
[RTN] rtn/modelo > entrada fixa em 640x640; score_thresh=0.05, nms_thresh=0.3, detections_per_img=300
[RTN] rtn/modelo > parametros: total=36,352,630, treinaveis=36,352,630
[RTN] rtn/modelo > construcao concluida
[RTN] rtn/exp > experimento centralizado criado
[RTN] rtn/exp > dispositivo selecionado: cuda
[RTN] rtn/exp > gpu: NVIDIA H200 MIG 1g.18gb; CUDA=12.6
[RTN] rtn/exp > treinamento: epochs=30, lr=0.0019415041246955004, momentum=0.9481744067950815, weight_decay=0.0003462732784236152, warmup=300 passos + cosseno, grad_clip=5.0
[RTN] rtn/exp > avaliacao (protocolo da tese): IoU=0.1, limiar de score=0.5, NMS entre ladrilhos=0.25
[RTN] rtn/exp > checkpoint: /output/seed_44/retinanet_bacilos.pt
[RTN] fl/srv > estrategia=fedavg; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.6 MB (362/362 tensores; BatchNorm: 265 tensores, agregados)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.6s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 09:23:09] offline tracker init
[codecarbon WARNING @ 09:23:09] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fedavg-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_44/tracker
[RTN] OK: montar servidor e clientes | 3.0s
[RTN] INICIO: treino federado (fedavg)
[RTN] fl/srv > INICIO: fedavg, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[15, 14, 7, 10]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fedavg-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.1924 (classification=1.5869, bbox_regression=0.6056), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.4876, LOSS_CLASSIFICATION=1.8750, LOSS_BBOX_REGRESSION=0.6126, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 1 cliente 0: treino=7.2s (7.2s/epoca), VRAM pico=2548 MiB, RAM pico=3473 MiB, energia GPU=1500 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[34, 20, 13, 34]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=3.5147 (classification=2.9037, bbox_regression=0.6110), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.6909, LOSS_CLASSIFICATION=2.0944, LOSS_BBOX_REGRESSION=0.5965, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2584 MiB
[RTN] tracker > rodada 1 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2584 MiB, RAM pico=3422 MiB, energia GPU=1204 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[3, 48, 8, 48]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.4946 (classification=1.8888, bbox_regression=0.6059), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=1.9765 (classification=1.3954, bbox_regression=0.5811), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.8558, LOSS_CLASSIFICATION=2.2706, LOSS_BBOX_REGRESSION=0.5851, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2639 MiB
[RTN] tracker > rodada 1 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2639 MiB, RAM pico=3511 MiB, energia GPU=2145 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[5, 4, 2, 3]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=2.6956 (classification=2.0360, bbox_regression=0.6595), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.4394 (classification=1.8482, bbox_regression=0.5912), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=3.1212, LOSS_CLASSIFICATION=2.5300, LOSS_BBOX_REGRESSION=0.5912, BOXES=856.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2520 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2520 MiB, RAM pico=3689 MiB, energia GPU=2034 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[52, 3, 4, 16]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=2.1802 (classification=1.5788, bbox_regression=0.6014), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=1.9771 (classification=1.3839, bbox_regression=0.5932), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.7087, LOSS_CLASSIFICATION=2.1034, LOSS_BBOX_REGRESSION=0.6052, BOXES=3179.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 1 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2652 MiB, RAM pico=3829 MiB, energia GPU=1998 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.05s, RAM pico=3889 MiB (+135; modelos em memoria=972 MiB), comunicacao acumulada=1.46 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=5, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=5, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=3, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] fl/valid > rodada 1: PRECISION=0.4521, RECALL=0.1078, F1=0.1741, AP_TESE=0.0551, AP_VOC=0.2570, AP50=0.0509, F1_IOU50=0.0844, THRESHOLD=0.5000, PREDICTIONS=73.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.3000, F1_BEST_THRESHOLD=0.3348
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.2570 na rodada 1; limiar escolhido=0.30
[RTN] fl/srv > rodada 1/30 concluida em 47s; loss_treino=2.8078, F1_val=0.1741, AP_VOC_val=0.2570
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.4978 (classification=0.8757, bbox_regression=0.6220), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.4823, LOSS_CLASSIFICATION=0.8843, LOSS_BBOX_REGRESSION=0.5980, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=4643 MiB, energia GPU=1377 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.5845 (classification=0.9953, bbox_regression=0.5892), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.6136, LOSS_CLASSIFICATION=1.0278, LOSS_BBOX_REGRESSION=0.5858, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 2 cliente 1: treino=5.7s (5.7s/epoca), VRAM pico=2586 MiB, RAM pico=4523 MiB, energia GPU=1176 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.7252 (classification=1.1323, bbox_regression=0.5928), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=1.4389 (classification=0.8605, bbox_regression=0.5784), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.8020, LOSS_CLASSIFICATION=1.2305, LOSS_BBOX_REGRESSION=0.5715, BOXES=5812.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2638 MiB, RAM pico=4731 MiB, energia GPU=2144 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
/nfs/tmp/bernardozschaber/fedavg-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=2.2671 (classification=1.6570, bbox_regression=0.6101), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=5.9914 (classification=5.5242, bbox_regression=0.4673), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.5720, LOSS_CLASSIFICATION=2.0097, LOSS_BBOX_REGRESSION=0.5623, BOXES=811.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 2 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=4910 MiB, energia GPU=2084 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=1.9451 (classification=1.3363, bbox_regression=0.6088), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=1.6640 (classification=1.0805, bbox_regression=0.5835), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.8878, LOSS_CLASSIFICATION=1.2967, LOSS_BBOX_REGRESSION=0.5911, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2638 MiB
[RTN] tracker > rodada 2 cliente 4: treino=9.7s (9.6s/epoca), VRAM pico=2638 MiB, RAM pico=4978 MiB, energia GPU=2045 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.04s, RAM pico=5042 MiB (+138; modelos em memoria=972 MiB), comunicacao acumulada=2.91 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=16, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=31, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=12, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=35, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=12, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=23, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=21, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=37, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=20, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=53, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] fl/valid > rodada 2: PRECISION=0.4886, RECALL=0.5621, F1=0.5228, AP_TESE=0.4108, AP_VOC=0.5438, AP50=0.1700, F1_IOU50=0.2736, THRESHOLD=0.5000, PREDICTIONS=352.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.5458
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.2570 -> 0.5438 na rodada 2; limiar escolhido=0.60
[RTN] fl/srv > rodada 2/30 concluida em 46s; loss_treino=1.9299, F1_val=0.5228, AP_VOC_val=0.5438
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.2415 (classification=0.6546, bbox_regression=0.5869), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1877, LOSS_CLASSIFICATION=0.6193, LOSS_BBOX_REGRESSION=0.5685, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2550 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5443 MiB, energia GPU=1411 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.5960 (classification=1.0146, bbox_regression=0.5814), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.6162, LOSS_CLASSIFICATION=1.0475, LOSS_BBOX_REGRESSION=0.5687, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 3 cliente 1: treino=6.1s (6.0s/epoca), VRAM pico=2586 MiB, RAM pico=5404 MiB, energia GPU=1239 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=2.2012 (classification=1.6294, bbox_regression=0.5718), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.2846 (classification=0.7470, bbox_regression=0.5376), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.6550, LOSS_CLASSIFICATION=1.1053, LOSS_BBOX_REGRESSION=0.5497, BOXES=5803.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2634 MiB, RAM pico=5436 MiB, energia GPU=2178 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=3.8068 (classification=3.3661, bbox_regression=0.4406), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=1.0648 (classification=0.5339, bbox_regression=0.5310), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4779, LOSS_CLASSIFICATION=0.9275, LOSS_BBOX_REGRESSION=0.5504, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 3 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2524 MiB, RAM pico=5427 MiB, energia GPU=2010 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.1485 (classification=0.5819, bbox_regression=0.5665), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.4589 (classification=0.9101, bbox_regression=0.5488), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.6213, LOSS_CLASSIFICATION=1.0610, LOSS_BBOX_REGRESSION=0.5603, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 3 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2643 MiB, RAM pico=5401 MiB, energia GPU=2038 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.04s, RAM pico=5262 MiB (+116; modelos em memoria=972 MiB), comunicacao acumulada=4.37 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=16, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=30, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=12, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=39, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=7, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=17, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=22, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=38, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=14, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=53, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] fl/valid > rodada 3: PRECISION=0.5571, RECALL=0.6536, F1=0.6015, AP_TESE=0.5104, AP_VOC=0.6572, AP50=0.2125, F1_IOU50=0.3338, THRESHOLD=0.5000, PREDICTIONS=359.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.6243
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.5438 -> 0.6572 na rodada 3; limiar escolhido=0.60
[RTN] fl/srv > rodada 3/30 concluida em 46s; loss_treino=1.5295, F1_val=0.6015, AP_VOC_val=0.6572
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=0.9617 (classification=0.4495, bbox_regression=0.5122), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0146, LOSS_CLASSIFICATION=0.4802, LOSS_BBOX_REGRESSION=0.5344, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5695 MiB, energia GPU=1375 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.1378 (classification=0.5836, bbox_regression=0.5542), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2999, LOSS_CLASSIFICATION=0.7533, LOSS_BBOX_REGRESSION=0.5467, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2592 MiB
[RTN] tracker > rodada 4 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2592 MiB, RAM pico=5608 MiB, energia GPU=1288 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.4983 (classification=0.9643, bbox_regression=0.5340), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.2300 (classification=0.7068, bbox_regression=0.5232), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.3329, LOSS_CLASSIFICATION=0.8069, LOSS_BBOX_REGRESSION=0.5261, BOXES=5791.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 4 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2638 MiB, RAM pico=5614 MiB, energia GPU=2236 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=1.3507 (classification=0.9457, bbox_regression=0.4050), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=2.1584 (classification=1.7793, bbox_regression=0.3791), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.5023, LOSS_CLASSIFICATION=1.0013, LOSS_BBOX_REGRESSION=0.5010, BOXES=852.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 4 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2521 MiB, RAM pico=5617 MiB, energia GPU=1989 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.2013 (classification=0.6464, bbox_regression=0.5548), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=1.0712 (classification=0.5579, bbox_regression=0.5134), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2361, LOSS_CLASSIFICATION=0.7118, LOSS_BBOX_REGRESSION=0.5242, BOXES=3221.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2647 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2647 MiB, RAM pico=5688 MiB, energia GPU=1972 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.04s, RAM pico=5262 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=5.82 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=13, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=27, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=26, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=10, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=30, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=40, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=18, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=17, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=28, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=13, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=48, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=22
[RTN] fl/valid > rodada 4: PRECISION=0.6227, RECALL=0.7876, F1=0.6955, AP_TESE=0.6790, AP_VOC=0.7797, AP50=0.3216, F1_IOU50=0.4185, THRESHOLD=0.5000, PREDICTIONS=387.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.7297
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6572 -> 0.7797 na rodada 4; limiar escolhido=0.60
[RTN] fl/srv > rodada 4/30 concluida em 46s; loss_treino=1.2989, F1_val=0.6955, AP_VOC_val=0.7797
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=0.9872 (classification=0.4847, bbox_regression=0.5025), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9875, LOSS_CLASSIFICATION=0.4815, LOSS_BBOX_REGRESSION=0.5060, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2547 MiB
[RTN] tracker > rodada 5 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2547 MiB, RAM pico=5625 MiB, energia GPU=1389 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=1.0204 (classification=0.5039, bbox_regression=0.5165), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1728, LOSS_CLASSIFICATION=0.6498, LOSS_BBOX_REGRESSION=0.5230, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 5 cliente 1: treino=6.1s (6.0s/epoca), VRAM pico=2590 MiB, RAM pico=5582 MiB, energia GPU=1295 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.2840 (classification=0.7738, bbox_regression=0.5102), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.0772 (classification=0.5691, bbox_regression=0.5081), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.2409, LOSS_CLASSIFICATION=0.7312, LOSS_BBOX_REGRESSION=0.5097, BOXES=5773.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 5 cliente 2: treino=10.7s (10.6s/epoca), VRAM pico=2638 MiB, RAM pico=5615 MiB, energia GPU=2179 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=2.6545 (classification=2.2697, bbox_regression=0.3847), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=0.9274 (classification=0.4094, bbox_regression=0.5180), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.2063, LOSS_CLASSIFICATION=0.7242, LOSS_BBOX_REGRESSION=0.4821, BOXES=829.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 5 cliente 3: treino=10.3s (10.3s/epoca), VRAM pico=2520 MiB, RAM pico=5551 MiB, energia GPU=2109 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=1.0720 (classification=0.5488, bbox_regression=0.5232), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=1.0267 (classification=0.5049, bbox_regression=0.5218), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1155, LOSS_CLASSIFICATION=0.6149, LOSS_BBOX_REGRESSION=0.5007, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2641 MiB
[RTN] tracker > rodada 5 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2641 MiB, RAM pico=5530 MiB, energia GPU=1953 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.04s, RAM pico=5219 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=7.28 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=22, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=29, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=39, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=29, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=23, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=24
[RTN] fl/valid > rodada 5: PRECISION=0.7099, RECALL=0.8235, F1=0.7625, AP_TESE=0.7440, AP_VOC=0.8299, AP50=0.3503, F1_IOU50=0.4871, THRESHOLD=0.5000, PREDICTIONS=355.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.7778
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7797 -> 0.8299 na rodada 5; limiar escolhido=0.60
[RTN] fl/srv > rodada 5/30 concluida em 46s; loss_treino=1.1571, F1_val=0.7625, AP_VOC_val=0.8299
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=0.9326 (classification=0.4598, bbox_regression=0.4728), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9503, LOSS_CLASSIFICATION=0.4676, LOSS_BBOX_REGRESSION=0.4827, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 6 cliente 0: treino=6.8s (6.7s/epoca), VRAM pico=2548 MiB, RAM pico=5595 MiB, energia GPU=1375 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=1.0783 (classification=0.5830, bbox_regression=0.4953), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1338, LOSS_CLASSIFICATION=0.6305, LOSS_BBOX_REGRESSION=0.5033, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 6 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2593 MiB, RAM pico=5600 MiB, energia GPU=1322 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=1.0365 (classification=0.5323, bbox_regression=0.5042), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.0144 (classification=0.5393, bbox_regression=0.4750), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1049, LOSS_CLASSIFICATION=0.6184, LOSS_BBOX_REGRESSION=0.4865, BOXES=5801.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2637 MiB, RAM pico=5592 MiB, energia GPU=2183 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=0.9041 (classification=0.5547, bbox_regression=0.3494), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=0.9328 (classification=0.4640, bbox_regression=0.4688), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9766, LOSS_CLASSIFICATION=0.5275, LOSS_BBOX_REGRESSION=0.4491, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2527 MiB
[RTN] tracker > rodada 6 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2527 MiB, RAM pico=5591 MiB, energia GPU=2090 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=0.9584 (classification=0.4720, bbox_regression=0.4864), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=1.5240 (classification=1.0459, bbox_regression=0.4781), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0572, LOSS_CLASSIFICATION=0.5797, LOSS_BBOX_REGRESSION=0.4775, BOXES=3195.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2645 MiB, RAM pico=5560 MiB, energia GPU=2011 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.04s, RAM pico=5216 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=8.74 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=24, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=54, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 6: PRECISION=0.6886, RECALL=0.8889, F1=0.7760, AP_TESE=0.8013, AP_VOC=0.8582, AP50=0.4255, F1_IOU50=0.5107, THRESHOLD=0.5000, PREDICTIONS=395.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8032
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8299 -> 0.8582 na rodada 6; limiar escolhido=0.60
[RTN] fl/srv > rodada 6/30 concluida em 46s; loss_treino=1.0444, F1_val=0.7760, AP_VOC_val=0.8582
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.8098 (classification=0.3620, bbox_regression=0.4478), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8559, LOSS_CLASSIFICATION=0.3989, LOSS_BBOX_REGRESSION=0.4570, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5625 MiB, energia GPU=1398 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=0.9977 (classification=0.5203, bbox_regression=0.4774), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0792, LOSS_CLASSIFICATION=0.5984, LOSS_BBOX_REGRESSION=0.4807, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 7 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2588 MiB, RAM pico=5618 MiB, energia GPU=1257 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=1.0051 (classification=0.5344, bbox_regression=0.4707), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=0.9400 (classification=0.4874, bbox_regression=0.4526), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0356, LOSS_CLASSIFICATION=0.5640, LOSS_BBOX_REGRESSION=0.4716, BOXES=5782.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 7 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2636 MiB, RAM pico=5614 MiB, energia GPU=2267 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=0.9592 (classification=0.5017, bbox_regression=0.4575), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=1.2795 (classification=0.8711, bbox_regression=0.4083), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9026, LOSS_CLASSIFICATION=0.4759, LOSS_BBOX_REGRESSION=0.4266, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2526 MiB
[RTN] tracker > rodada 7 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2526 MiB, RAM pico=5515 MiB, energia GPU=2143 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=0.9158 (classification=0.4310, bbox_regression=0.4849), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=0.9089 (classification=0.4985, bbox_regression=0.4103), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9204, LOSS_CLASSIFICATION=0.4695, LOSS_BBOX_REGRESSION=0.4509, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.9s (9.9s/epoca), VRAM pico=2640 MiB, RAM pico=5532 MiB, energia GPU=2098 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.05s, RAM pico=5213 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=10.19 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=33, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 7: PRECISION=0.7758, RECALL=0.8366, F1=0.8050, AP_TESE=0.7718, AP_VOC=0.8610, AP50=0.4610, F1_IOU50=0.5566, THRESHOLD=0.5000, PREDICTIONS=330.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8220
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8582 -> 0.8610 na rodada 7; limiar escolhido=0.55
[RTN] fl/srv > rodada 7/30 concluida em 47s; loss_treino=0.9571, F1_val=0.8050, AP_VOC_val=0.8610
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.8347 (classification=0.4069, bbox_regression=0.4278), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8191, LOSS_CLASSIFICATION=0.3876, LOSS_BBOX_REGRESSION=0.4316, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 8 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5675 MiB, energia GPU=1416 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=1.0246 (classification=0.5676, bbox_regression=0.4570), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0580, LOSS_CLASSIFICATION=0.5988, LOSS_BBOX_REGRESSION=0.4592, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 8 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5616 MiB, energia GPU=1255 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=0.9662 (classification=0.5092, bbox_regression=0.4571), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=0.9605 (classification=0.5100, bbox_regression=0.4505), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0306, LOSS_CLASSIFICATION=0.5787, LOSS_BBOX_REGRESSION=0.4519, BOXES=5781.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 8 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2634 MiB, RAM pico=5555 MiB, energia GPU=2202 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=1.0140 (classification=0.5716, bbox_regression=0.4425), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.7405 (classification=0.3494, bbox_regression=0.3911), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9342, LOSS_CLASSIFICATION=0.5385, LOSS_BBOX_REGRESSION=0.3957, BOXES=896.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 8 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2525 MiB, RAM pico=5598 MiB, energia GPU=2067 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=0.9400 (classification=0.5080, bbox_regression=0.4320), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=0.8452 (classification=0.4203, bbox_regression=0.4249), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9034, LOSS_CLASSIFICATION=0.4796, LOSS_BBOX_REGRESSION=0.4239, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2650 MiB
[RTN] tracker > rodada 8 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2650 MiB, RAM pico=5536 MiB, energia GPU=1987 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.04s, RAM pico=5210 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=11.65 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=17, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 8: PRECISION=0.7397, RECALL=0.8824, F1=0.8048, AP_TESE=0.7985, AP_VOC=0.8570, AP50=0.4882, F1_IOU50=0.5812, THRESHOLD=0.5000, PREDICTIONS=365.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8114
[RTN] fl/ckpt > sem melhora: AP atual=0.8570, melhor=0.8610 (rodada 7)
[RTN] fl/srv > rodada 8/30 concluida em 46s; loss_treino=0.9512, F1_val=0.8048, AP_VOC_val=0.8570
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.8212 (classification=0.4075, bbox_regression=0.4138), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8024, LOSS_CLASSIFICATION=0.3880, LOSS_BBOX_REGRESSION=0.4144, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5648 MiB, energia GPU=1330 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=0.8490 (classification=0.4174, bbox_regression=0.4317), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9791, LOSS_CLASSIFICATION=0.5384, LOSS_BBOX_REGRESSION=0.4407, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2587 MiB
[RTN] tracker > rodada 9 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2587 MiB, RAM pico=5600 MiB, energia GPU=1238 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=1.0440 (classification=0.6055, bbox_regression=0.4384), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=0.7442 (classification=0.3379, bbox_regression=0.4063), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9472, LOSS_CLASSIFICATION=0.5074, LOSS_BBOX_REGRESSION=0.4398, BOXES=5769.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 9 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5745 MiB, energia GPU=2202 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=0.6044 (classification=0.3320, bbox_regression=0.2723), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=0.7777 (classification=0.4124, bbox_regression=0.3653), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9269, LOSS_CLASSIFICATION=0.5483, LOSS_BBOX_REGRESSION=0.3787, BOXES=871.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2517 MiB
[RTN] tracker > rodada 9 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2517 MiB, RAM pico=5559 MiB, energia GPU=2063 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=0.8188 (classification=0.4017, bbox_regression=0.4171), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=0.7704 (classification=0.3875, bbox_regression=0.3829), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9288, LOSS_CLASSIFICATION=0.5235, LOSS_BBOX_REGRESSION=0.4053, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2653 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2653 MiB, RAM pico=5588 MiB, energia GPU=1976 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.05s, RAM pico=5240 MiB (+32; modelos em memoria=972 MiB), comunicacao acumulada=13.11 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 9: PRECISION=0.7811, RECALL=0.8627, F1=0.8199, AP_TESE=0.7841, AP_VOC=0.8577, AP50=0.5146, F1_IOU50=0.6180, THRESHOLD=0.5000, PREDICTIONS=338.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8287
[RTN] fl/ckpt > sem melhora: AP atual=0.8577, melhor=0.8610 (rodada 7)
[RTN] fl/srv > rodada 9/30 concluida em 45s; loss_treino=0.9208, F1_val=0.8199, AP_VOC_val=0.8577
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.7583 (classification=0.3411, bbox_regression=0.4172), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7811, LOSS_CLASSIFICATION=0.3773, LOSS_BBOX_REGRESSION=0.4038, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5703 MiB, energia GPU=1325 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=1.0645 (classification=0.6308, bbox_regression=0.4337), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9762, LOSS_CLASSIFICATION=0.5515, LOSS_BBOX_REGRESSION=0.4247, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 10 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2588 MiB, RAM pico=5671 MiB, energia GPU=1295 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=1.0499 (classification=0.5873, bbox_regression=0.4626), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=0.8788 (classification=0.4720, bbox_regression=0.4068), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9655, LOSS_CLASSIFICATION=0.5426, LOSS_BBOX_REGRESSION=0.4229, BOXES=5740.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 10 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2639 MiB, RAM pico=5663 MiB, energia GPU=2278 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.8418 (classification=0.4726, bbox_regression=0.3692), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.7217 (classification=0.4233, bbox_regression=0.2983), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8329, LOSS_CLASSIFICATION=0.4736, LOSS_BBOX_REGRESSION=0.3593, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2529 MiB
[RTN] tracker > rodada 10 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2529 MiB, RAM pico=5609 MiB, energia GPU=2124 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=0.6679 (classification=0.2873, bbox_regression=0.3807), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.8188 (classification=0.4075, bbox_regression=0.4113), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9309, LOSS_CLASSIFICATION=0.5373, LOSS_BBOX_REGRESSION=0.3936, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2651 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2651 MiB, RAM pico=5623 MiB, energia GPU=2041 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.05s, RAM pico=5241 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=14.56 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=34, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 10: PRECISION=0.7745, RECALL=0.8529, F1=0.8118, AP_TESE=0.7864, AP_VOC=0.8690, AP50=0.5438, F1_IOU50=0.6283, THRESHOLD=0.5000, PREDICTIONS=337.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8265
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8610 -> 0.8690 na rodada 10; limiar escolhido=0.60
[RTN] fl/srv > rodada 10/30 concluida em 47s; loss_treino=0.8999, F1_val=0.8118, AP_VOC_val=0.8690
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.7728 (classification=0.3694, bbox_regression=0.4035), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7635, LOSS_CLASSIFICATION=0.3708, LOSS_BBOX_REGRESSION=0.3927, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2548 MiB, RAM pico=5667 MiB, energia GPU=1290 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=1.2611 (classification=0.8358, bbox_regression=0.4253), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9500, LOSS_CLASSIFICATION=0.5386, LOSS_BBOX_REGRESSION=0.4114, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 11 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5646 MiB, energia GPU=1027 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.8452 (classification=0.4369, bbox_regression=0.4083), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=0.8355 (classification=0.4287, bbox_regression=0.4068), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9203, LOSS_CLASSIFICATION=0.5002, LOSS_BBOX_REGRESSION=0.4201, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 11 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2639 MiB, RAM pico=5664 MiB, energia GPU=1886 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.9740 (classification=0.5689, bbox_regression=0.4051), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=0.7575 (classification=0.4252, bbox_regression=0.3323), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7806, LOSS_CLASSIFICATION=0.4181, LOSS_BBOX_REGRESSION=0.3624, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 11 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2521 MiB, RAM pico=5628 MiB, energia GPU=2143 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=0.6264 (classification=0.2590, bbox_regression=0.3674), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=0.6935 (classification=0.3005, bbox_regression=0.3930), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9026, LOSS_CLASSIFICATION=0.5185, LOSS_BBOX_REGRESSION=0.3841, BOXES=3207.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2647 MiB, RAM pico=5583 MiB, energia GPU=2030 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.06s, RAM pico=5243 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=16.02 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=41, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 11: PRECISION=0.7312, RECALL=0.8889, F1=0.8024, AP_TESE=0.8163, AP_VOC=0.8808, AP50=0.6170, F1_IOU50=0.6578, THRESHOLD=0.5000, PREDICTIONS=372.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8253
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8690 -> 0.8808 na rodada 11; limiar escolhido=0.60
[RTN] fl/srv > rodada 11/30 concluida em 47s; loss_treino=0.8636, F1_val=0.8024, AP_VOC_val=0.8808
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.8056 (classification=0.4064, bbox_regression=0.3992), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7628, LOSS_CLASSIFICATION=0.3738, LOSS_BBOX_REGRESSION=0.3890, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 12 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5661 MiB, energia GPU=1438 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.8645 (classification=0.4588, bbox_regression=0.4057), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9294, LOSS_CLASSIFICATION=0.5255, LOSS_BBOX_REGRESSION=0.4040, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 12 cliente 1: treino=6.4s (6.3s/epoca), VRAM pico=2588 MiB, RAM pico=5670 MiB, energia GPU=1300 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=0.9333 (classification=0.5507, bbox_regression=0.3826), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=0.8092 (classification=0.4444, bbox_regression=0.3647), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9343, LOSS_CLASSIFICATION=0.5203, LOSS_BBOX_REGRESSION=0.4140, BOXES=5745.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 12 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2635 MiB, RAM pico=5610 MiB, energia GPU=2205 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.8441 (classification=0.4781, bbox_regression=0.3661), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=0.5596 (classification=0.2446, bbox_regression=0.3151), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7410, LOSS_CLASSIFICATION=0.4048, LOSS_BBOX_REGRESSION=0.3362, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 12 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5630 MiB, energia GPU=2069 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.6901 (classification=0.3086, bbox_regression=0.3815), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=0.5968 (classification=0.2670, bbox_regression=0.3298), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7875, LOSS_CLASSIFICATION=0.4096, LOSS_BBOX_REGRESSION=0.3778, BOXES=3187.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.9s (9.9s/epoca), VRAM pico=2645 MiB, RAM pico=5604 MiB, energia GPU=2048 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.04s, RAM pico=5244 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=17.47 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 12: PRECISION=0.7404, RECALL=0.8856, F1=0.8065, AP_TESE=0.8131, AP_VOC=0.8776, AP50=0.6018, F1_IOU50=0.6577, THRESHOLD=0.5000, PREDICTIONS=366.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8416
[RTN] fl/ckpt > sem melhora: AP atual=0.8776, melhor=0.8808 (rodada 11)
[RTN] fl/srv > rodada 12/30 concluida em 46s; loss_treino=0.8291, F1_val=0.8065, AP_VOC_val=0.8776
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.7466 (classification=0.3615, bbox_regression=0.3851), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7479, LOSS_CLASSIFICATION=0.3653, LOSS_BBOX_REGRESSION=0.3825, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 13 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5662 MiB, energia GPU=1384 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=0.9268 (classification=0.5254, bbox_regression=0.4014), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9431, LOSS_CLASSIFICATION=0.5463, LOSS_BBOX_REGRESSION=0.3968, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 13 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5667 MiB, energia GPU=1256 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.7879 (classification=0.3931, bbox_regression=0.3948), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.9290 (classification=0.5240, bbox_regression=0.4051), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8867, LOSS_CLASSIFICATION=0.4854, LOSS_BBOX_REGRESSION=0.4013, BOXES=5762.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 13 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2634 MiB, RAM pico=5671 MiB, energia GPU=2216 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=2.6371 (classification=2.3840, bbox_regression=0.2531), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.7315 (classification=0.3400, bbox_regression=0.3915), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9007, LOSS_CLASSIFICATION=0.5572, LOSS_BBOX_REGRESSION=0.3435, BOXES=887.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2527 MiB
[RTN] tracker > rodada 13 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2527 MiB, RAM pico=5648 MiB, energia GPU=2029 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.8492 (classification=0.4819, bbox_regression=0.3673), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.6206 (classification=0.2848, bbox_regression=0.3358), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7925, LOSS_CLASSIFICATION=0.4176, LOSS_BBOX_REGRESSION=0.3749, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2646 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2646 MiB, RAM pico=5617 MiB, energia GPU=2028 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.04s, RAM pico=5247 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=18.93 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=46, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=52, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=41, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 13: PRECISION=0.7258, RECALL=0.9085, F1=0.8070, AP_TESE=0.8210, AP_VOC=0.8805, AP50=0.5990, F1_IOU50=0.6531, THRESHOLD=0.5000, PREDICTIONS=383.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8317
[RTN] fl/ckpt > sem melhora: AP atual=0.8805, melhor=0.8808 (rodada 11)
[RTN] fl/srv > rodada 13/30 concluida em 46s; loss_treino=0.8558, F1_val=0.8070, AP_VOC_val=0.8805
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.7142 (classification=0.3365, bbox_regression=0.3777), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7465, LOSS_CLASSIFICATION=0.3679, LOSS_BBOX_REGRESSION=0.3786, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 14 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5700 MiB, energia GPU=1375 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=1.2797 (classification=0.8692, bbox_regression=0.4105), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9079, LOSS_CLASSIFICATION=0.5190, LOSS_BBOX_REGRESSION=0.3890, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2592 MiB
[RTN] tracker > rodada 14 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2592 MiB, RAM pico=5685 MiB, energia GPU=1248 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.8938 (classification=0.4883, bbox_regression=0.4054), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=0.9128 (classification=0.5190, bbox_regression=0.3938), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8926, LOSS_CLASSIFICATION=0.4924, LOSS_BBOX_REGRESSION=0.4002, BOXES=5796.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 14 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2639 MiB, RAM pico=5591 MiB, energia GPU=2211 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=2.5658 (classification=2.2588, bbox_regression=0.3071), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.6034 (classification=0.2512, bbox_regression=0.3523), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7422, LOSS_CLASSIFICATION=0.4064, LOSS_BBOX_REGRESSION=0.3359, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 14 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2520 MiB, RAM pico=5621 MiB, energia GPU=2022 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.7140 (classification=0.3204, bbox_regression=0.3936), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.8201 (classification=0.4549, bbox_regression=0.3652), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7446, LOSS_CLASSIFICATION=0.3766, LOSS_BBOX_REGRESSION=0.3680, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2651 MiB, RAM pico=5627 MiB, energia GPU=2027 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.05s, RAM pico=5245 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=20.39 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 14: PRECISION=0.7904, RECALL=0.8627, F1=0.8250, AP_TESE=0.7869, AP_VOC=0.8813, AP50=0.6377, F1_IOU50=0.6875, THRESHOLD=0.5000, PREDICTIONS=334.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8300
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8808 -> 0.8813 na rodada 14; limiar escolhido=0.55
[RTN] fl/srv > rodada 14/30 concluida em 46s; loss_treino=0.8039, F1_val=0.8250, AP_VOC_val=0.8813
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.7853 (classification=0.4153, bbox_regression=0.3700), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7443, LOSS_CLASSIFICATION=0.3685, LOSS_BBOX_REGRESSION=0.3758, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2548 MiB, RAM pico=5681 MiB, energia GPU=1429 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.8337 (classification=0.4781, bbox_regression=0.3557), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8862, LOSS_CLASSIFICATION=0.5012, LOSS_BBOX_REGRESSION=0.3850, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 15 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5671 MiB, energia GPU=1266 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=0.7929 (classification=0.4052, bbox_regression=0.3877), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=0.8067 (classification=0.4283, bbox_regression=0.3784), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8805, LOSS_CLASSIFICATION=0.4851, LOSS_BBOX_REGRESSION=0.3953, BOXES=5723.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 15 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2635 MiB, RAM pico=5675 MiB, energia GPU=2178 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=0.8338 (classification=0.4476, bbox_regression=0.3862), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.7640 (classification=0.3961, bbox_regression=0.3678), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7734, LOSS_CLASSIFICATION=0.4421, LOSS_BBOX_REGRESSION=0.3313, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2523 MiB
[RTN] tracker > rodada 15 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2523 MiB, RAM pico=5626 MiB, energia GPU=2059 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.6298 (classification=0.2774, bbox_regression=0.3524), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.7376 (classification=0.3448, bbox_regression=0.3929), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7563, LOSS_CLASSIFICATION=0.3967, LOSS_BBOX_REGRESSION=0.3596, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2640 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2640 MiB, RAM pico=5570 MiB, energia GPU=1994 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.04s, RAM pico=5243 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=21.84 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 15: PRECISION=0.7473, RECALL=0.8889, F1=0.8119, AP_TESE=0.7986, AP_VOC=0.8738, AP50=0.6455, F1_IOU50=0.6866, THRESHOLD=0.5000, PREDICTIONS=364.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8264
[RTN] fl/ckpt > sem melhora: AP atual=0.8738, melhor=0.8813 (rodada 14)
[RTN] fl/srv > rodada 15/30 concluida em 46s; loss_treino=0.8076, F1_val=0.8119, AP_VOC_val=0.8738
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.7501 (classification=0.3734, bbox_regression=0.3768), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7429, LOSS_CLASSIFICATION=0.3699, LOSS_BBOX_REGRESSION=0.3731, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2550 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2550 MiB, RAM pico=5698 MiB, energia GPU=1380 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.8399 (classification=0.4568, bbox_regression=0.3831), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8997, LOSS_CLASSIFICATION=0.5164, LOSS_BBOX_REGRESSION=0.3833, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2591 MiB
[RTN] tracker > rodada 16 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2591 MiB, RAM pico=5675 MiB, energia GPU=1307 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=1.0787 (classification=0.6616, bbox_regression=0.4172), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8203 (classification=0.4569, bbox_regression=0.3635), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.9518, LOSS_CLASSIFICATION=0.5645, LOSS_BBOX_REGRESSION=0.3873, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2637 MiB
[RTN] tracker > rodada 16 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2637 MiB, RAM pico=5570 MiB, energia GPU=2216 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=0.6241 (classification=0.3070, bbox_regression=0.3171), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.6068 (classification=0.2767, bbox_regression=0.3301), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.6965, LOSS_CLASSIFICATION=0.3681, LOSS_BBOX_REGRESSION=0.3284, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 16 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5595 MiB, energia GPU=2064 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.6027 (classification=0.2662, bbox_regression=0.3366), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.6008 (classification=0.2873, bbox_regression=0.3135), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7324, LOSS_CLASSIFICATION=0.3685, LOSS_BBOX_REGRESSION=0.3640, BOXES=3224.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2643 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2643 MiB, RAM pico=5634 MiB, energia GPU=2022 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.04s, RAM pico=5244 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=23.30 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=45, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 16: PRECISION=0.7473, RECALL=0.8987, F1=0.8160, AP_TESE=0.8260, AP_VOC=0.8876, AP50=0.6597, F1_IOU50=0.6855, THRESHOLD=0.5000, PREDICTIONS=368.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8358
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8813 -> 0.8876 na rodada 16; limiar escolhido=0.60
[RTN] fl/srv > rodada 16/30 concluida em 46s; loss_treino=0.8036, F1_val=0.8160, AP_VOC_val=0.8876
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.7173 (classification=0.3424, bbox_regression=0.3748), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7290, LOSS_CLASSIFICATION=0.3582, LOSS_BBOX_REGRESSION=0.3709, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 17 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2547 MiB, RAM pico=5665 MiB, energia GPU=1403 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=1.0390 (classification=0.6506, bbox_regression=0.3884), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8930, LOSS_CLASSIFICATION=0.5121, LOSS_BBOX_REGRESSION=0.3809, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2589 MiB
[RTN] tracker > rodada 17 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5642 MiB, energia GPU=1301 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.8165 (classification=0.4203, bbox_regression=0.3962), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=0.8811 (classification=0.4697, bbox_regression=0.4114), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8592, LOSS_CLASSIFICATION=0.4716, LOSS_BBOX_REGRESSION=0.3875, BOXES=5747.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2635 MiB
[RTN] tracker > rodada 17 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2635 MiB, RAM pico=5655 MiB, energia GPU=2131 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.7984 (classification=0.4479, bbox_regression=0.3505), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=0.6136 (classification=0.2619, bbox_regression=0.3517), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7799, LOSS_CLASSIFICATION=0.4472, LOSS_BBOX_REGRESSION=0.3327, BOXES=841.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2520 MiB
[RTN] tracker > rodada 17 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2520 MiB, RAM pico=5604 MiB, energia GPU=2065 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.7278 (classification=0.3683, bbox_regression=0.3595), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.7184 (classification=0.3442, bbox_regression=0.3742), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7346, LOSS_CLASSIFICATION=0.3742, LOSS_BBOX_REGRESSION=0.3604, BOXES=3200.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2649 MiB
[RTN] tracker > rodada 17 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2649 MiB, RAM pico=5578 MiB, energia GPU=1953 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.04s, RAM pico=5243 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=24.76 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=45, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 17: PRECISION=0.7520, RECALL=0.9020, F1=0.8202, AP_TESE=0.8254, AP_VOC=0.8860, AP50=0.6622, F1_IOU50=0.6984, THRESHOLD=0.5000, PREDICTIONS=367.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8319
[RTN] fl/ckpt > sem melhora: AP atual=0.8860, melhor=0.8876 (rodada 16)
[RTN] fl/srv > rodada 17/30 concluida em 46s; loss_treino=0.7975, F1_val=0.8202, AP_VOC_val=0.8860
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.7890 (classification=0.3864, bbox_regression=0.4026), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7253, LOSS_CLASSIFICATION=0.3568, LOSS_BBOX_REGRESSION=0.3685, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2549 MiB
[RTN] tracker > rodada 18 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5697 MiB, energia GPU=1350 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=0.8691 (classification=0.4851, bbox_regression=0.3841), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8691, LOSS_CLASSIFICATION=0.4939, LOSS_BBOX_REGRESSION=0.3752, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2594 MiB
[RTN] tracker > rodada 18 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2594 MiB, RAM pico=5682 MiB, energia GPU=1248 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.8320 (classification=0.4262, bbox_regression=0.4057), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.8422 (classification=0.4504, bbox_regression=0.3918), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8647, LOSS_CLASSIFICATION=0.4806, LOSS_BBOX_REGRESSION=0.3841, BOXES=5765.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 18 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2639 MiB, RAM pico=5591 MiB, energia GPU=2129 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.5294 (classification=0.2048, bbox_regression=0.3247), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.6778 (classification=0.3360, bbox_regression=0.3418), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7161, LOSS_CLASSIFICATION=0.3825, LOSS_BBOX_REGRESSION=0.3336, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 18 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5606 MiB, energia GPU=2074 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=1.0085 (classification=0.5659, bbox_regression=0.4425), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.8039 (classification=0.4302, bbox_regression=0.3737), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7539, LOSS_CLASSIFICATION=0.3958, LOSS_BBOX_REGRESSION=0.3580, BOXES=3248.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2650 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2650 MiB, RAM pico=5641 MiB, energia GPU=1969 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.04s, RAM pico=5240 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=26.21 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 18: PRECISION=0.7541, RECALL=0.9020, F1=0.8214, AP_TESE=0.8227, AP_VOC=0.8911, AP50=0.6491, F1_IOU50=0.6875, THRESHOLD=0.5000, PREDICTIONS=366.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8313
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8876 -> 0.8911 na rodada 18; limiar escolhido=0.65
[RTN] fl/srv > rodada 18/30 concluida em 45s; loss_treino=0.7842, F1_val=0.8214, AP_VOC_val=0.8911
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.6535 (classification=0.2970, bbox_regression=0.3565), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7227, LOSS_CLASSIFICATION=0.3544, LOSS_BBOX_REGRESSION=0.3683, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2549 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5692 MiB, energia GPU=1382 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=0.7732 (classification=0.4055, bbox_regression=0.3677), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8721, LOSS_CLASSIFICATION=0.4991, LOSS_BBOX_REGRESSION=0.3730, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2588 MiB
[RTN] tracker > rodada 19 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2588 MiB, RAM pico=5666 MiB, energia GPU=1345 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=0.9952 (classification=0.6251, bbox_regression=0.3701), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.9068 (classification=0.5271, bbox_regression=0.3797), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8618, LOSS_CLASSIFICATION=0.4773, LOSS_BBOX_REGRESSION=0.3845, BOXES=5775.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2640 MiB
[RTN] tracker > rodada 19 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2640 MiB, RAM pico=5695 MiB, energia GPU=2238 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=0.7850 (classification=0.4069, bbox_regression=0.3781), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.5053 (classification=0.2451, bbox_regression=0.2602), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.6907, LOSS_CLASSIFICATION=0.3818, LOSS_BBOX_REGRESSION=0.3090, BOXES=752.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2523 MiB
[RTN] tracker > rodada 19 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2523 MiB, RAM pico=5593 MiB, energia GPU=2083 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.6333 (classification=0.2799, bbox_regression=0.3534), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.6508 (classification=0.2958, bbox_regression=0.3550), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7286, LOSS_CLASSIFICATION=0.3811, LOSS_BBOX_REGRESSION=0.3474, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2648 MiB
[RTN] tracker > rodada 19 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2648 MiB, RAM pico=5565 MiB, energia GPU=2053 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.04s, RAM pico=5243 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=27.67 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=42, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 19: PRECISION=0.7406, RECALL=0.9052, F1=0.8147, AP_TESE=0.8300, AP_VOC=0.8902, AP50=0.6534, F1_IOU50=0.6824, THRESHOLD=0.5000, PREDICTIONS=374.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8351
[RTN] fl/ckpt > sem melhora: AP atual=0.8902, melhor=0.8911 (rodada 18)
[RTN] fl/srv > rodada 19/30 concluida em 47s; loss_treino=0.7719, F1_val=0.8147, AP_VOC_val=0.8902
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.7627 (classification=0.3762, bbox_regression=0.3866), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7195, LOSS_CLASSIFICATION=0.3536, LOSS_BBOX_REGRESSION=0.3659, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2548 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5708 MiB, energia GPU=1353 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.9740 (classification=0.5676, bbox_regression=0.4064), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8594, LOSS_CLASSIFICATION=0.4877, LOSS_BBOX_REGRESSION=0.3717, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2591 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2591 MiB, RAM pico=5693 MiB, energia GPU=1257 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.7160 (classification=0.3461, bbox_regression=0.3699), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.9435 (classification=0.5461, bbox_regression=0.3974), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8278, LOSS_CLASSIFICATION=0.4487, LOSS_BBOX_REGRESSION=0.3791, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2636 MiB
[RTN] tracker > rodada 20 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2636 MiB, RAM pico=5698 MiB, energia GPU=2184 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.6100 (classification=0.2973, bbox_regression=0.3126), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.5866 (classification=0.2913, bbox_regression=0.2953), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7274, LOSS_CLASSIFICATION=0.4008, LOSS_BBOX_REGRESSION=0.3266, BOXES=806.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 20 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2522 MiB, RAM pico=5577 MiB, energia GPU=2065 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.8673 (classification=0.4937, bbox_regression=0.3736), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.6207 (classification=0.2851, bbox_regression=0.3356), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7562, LOSS_CLASSIFICATION=0.4076, LOSS_BBOX_REGRESSION=0.3486, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2644 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2644 MiB, RAM pico=5629 MiB, energia GPU=1989 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.04s, RAM pico=5245 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=29.12 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 20: PRECISION=0.7675, RECALL=0.8954, F1=0.8265, AP_TESE=0.8283, AP_VOC=0.8986, AP50=0.6741, F1_IOU50=0.6968, THRESHOLD=0.5000, PREDICTIONS=357.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8298
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8911 -> 0.8986 na rodada 20; limiar escolhido=0.60
[RTN] fl/srv > rodada 20/30 concluida em 46s; loss_treino=0.7760, F1_val=0.8265, AP_VOC_val=0.8986
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.6634 (classification=0.3186, bbox_regression=0.3447), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7174, LOSS_CLASSIFICATION=0.3510, LOSS_BBOX_REGRESSION=0.3665, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2550 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2550 MiB, RAM pico=5681 MiB, energia GPU=1389 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=0.7963 (classification=0.4426, bbox_regression=0.3537), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8440, LOSS_CLASSIFICATION=0.4736, LOSS_BBOX_REGRESSION=0.3704, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2589 MiB
[RTN] tracker > rodada 21 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2589 MiB, RAM pico=5664 MiB, energia GPU=1273 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.8403 (classification=0.4495, bbox_regression=0.3908), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=1.0795 (classification=0.6735, bbox_regression=0.4059), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8752, LOSS_CLASSIFICATION=0.5011, LOSS_BBOX_REGRESSION=0.3741, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2637 MiB
[RTN] tracker > rodada 21 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2637 MiB, RAM pico=5660 MiB, energia GPU=2253 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.5305 (classification=0.1754, bbox_regression=0.3550), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=0.4669 (classification=0.1487, bbox_regression=0.3182), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7562, LOSS_CLASSIFICATION=0.4361, LOSS_BBOX_REGRESSION=0.3200, BOXES=853.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2520 MiB
[RTN] tracker > rodada 21 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2520 MiB, RAM pico=5607 MiB, energia GPU=2091 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.6922 (classification=0.3474, bbox_regression=0.3448), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=0.7018 (classification=0.3325, bbox_regression=0.3693), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7727, LOSS_CLASSIFICATION=0.4216, LOSS_BBOX_REGRESSION=0.3511, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2647 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2647 MiB, RAM pico=5631 MiB, energia GPU=1957 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.04s, RAM pico=5246 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=30.58 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 21: PRECISION=0.7480, RECALL=0.9020, F1=0.8178, AP_TESE=0.8309, AP_VOC=0.8946, AP50=0.6586, F1_IOU50=0.6844, THRESHOLD=0.5000, PREDICTIONS=369.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8373
[RTN] fl/ckpt > sem melhora: AP atual=0.8946, melhor=0.8986 (rodada 20)
[RTN] fl/srv > rodada 21/30 concluida em 46s; loss_treino=0.7960, F1_val=0.8178, AP_VOC_val=0.8946
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.6925 (classification=0.3511, bbox_regression=0.3414), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7174, LOSS_CLASSIFICATION=0.3520, LOSS_BBOX_REGRESSION=0.3654, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2547 MiB
[RTN] tracker > rodada 22 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2547 MiB, RAM pico=5700 MiB, energia GPU=1397 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.8311 (classification=0.4765, bbox_regression=0.3546), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8553, LOSS_CLASSIFICATION=0.4854, LOSS_BBOX_REGRESSION=0.3699, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2594 MiB
[RTN] tracker > rodada 22 cliente 1: treino=6.4s (6.3s/epoca), VRAM pico=2594 MiB, RAM pico=5691 MiB, energia GPU=1280 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.8752 (classification=0.4744, bbox_regression=0.4008), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.7814 (classification=0.3932, bbox_regression=0.3881), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8287, LOSS_CLASSIFICATION=0.4484, LOSS_BBOX_REGRESSION=0.3803, BOXES=5778.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 22 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2639 MiB, RAM pico=5711 MiB, energia GPU=2302 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.5534 (classification=0.2193, bbox_regression=0.3341), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=0.4990 (classification=0.2184, bbox_regression=0.2805), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6437, LOSS_CLASSIFICATION=0.3368, LOSS_BBOX_REGRESSION=0.3069, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2518 MiB
[RTN] tracker > rodada 22 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2518 MiB, RAM pico=5630 MiB, energia GPU=2154 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.6673 (classification=0.3481, bbox_regression=0.3192), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=0.6251 (classification=0.3082, bbox_regression=0.3169), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7497, LOSS_CLASSIFICATION=0.4032, LOSS_BBOX_REGRESSION=0.3465, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2641 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2641 MiB, RAM pico=5593 MiB, energia GPU=2044 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.04s, RAM pico=5245 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=32.04 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=49, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=41, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 22: PRECISION=0.7270, RECALL=0.9052, F1=0.8064, AP_TESE=0.8321, AP_VOC=0.8938, AP50=0.6499, F1_IOU50=0.6725, THRESHOLD=0.5000, PREDICTIONS=381.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8315
[RTN] fl/ckpt > sem melhora: AP atual=0.8938, melhor=0.8986 (rodada 20)
[RTN] fl/srv > rodada 22/30 concluida em 47s; loss_treino=0.7540, F1_val=0.8064, AP_VOC_val=0.8938
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.7566 (classification=0.3744, bbox_regression=0.3822), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7255, LOSS_CLASSIFICATION=0.3588, LOSS_BBOX_REGRESSION=0.3667, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2549 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5689 MiB, energia GPU=1448 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.7530 (classification=0.4020, bbox_regression=0.3510), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8597, LOSS_CLASSIFICATION=0.4882, LOSS_BBOX_REGRESSION=0.3715, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2587 MiB
[RTN] tracker > rodada 23 cliente 1: treino=6.5s (6.5s/epoca), VRAM pico=2587 MiB, RAM pico=5628 MiB, energia GPU=1287 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.8721 (classification=0.4980, bbox_regression=0.3741), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.8820 (classification=0.4936, bbox_regression=0.3883), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8976, LOSS_CLASSIFICATION=0.5212, LOSS_BBOX_REGRESSION=0.3764, BOXES=5847.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 23 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2641 MiB, RAM pico=5670 MiB, energia GPU=2274 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.6731 (classification=0.3031, bbox_regression=0.3700), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.8788 (classification=0.5319, bbox_regression=0.3469), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6565, LOSS_CLASSIFICATION=0.3339, LOSS_BBOX_REGRESSION=0.3226, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 23 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2524 MiB, RAM pico=5570 MiB, energia GPU=2131 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.5745 (classification=0.2453, bbox_regression=0.3293), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.7194 (classification=0.3644, bbox_regression=0.3550), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6936, LOSS_CLASSIFICATION=0.3442, LOSS_BBOX_REGRESSION=0.3494, BOXES=3233.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2647 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2647 MiB, RAM pico=5626 MiB, energia GPU=2020 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.04s, RAM pico=5248 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=33.49 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=48, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=53, acertos(IoU 0.1)=35
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=44, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 23: PRECISION=0.7242, RECALL=0.9183, F1=0.8098, AP_TESE=0.8406, AP_VOC=0.8976, AP50=0.6519, F1_IOU50=0.6715, THRESHOLD=0.5000, PREDICTIONS=388.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8319
[RTN] fl/ckpt > sem melhora: AP atual=0.8976, melhor=0.8986 (rodada 20)
[RTN] fl/srv > rodada 23/30 concluida em 47s; loss_treino=0.7637, F1_val=0.8098, AP_VOC_val=0.8976
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.7120 (classification=0.3611, bbox_regression=0.3510), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7176, LOSS_CLASSIFICATION=0.3524, LOSS_BBOX_REGRESSION=0.3652, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2548 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5715 MiB, energia GPU=1342 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.7310 (classification=0.3706, bbox_regression=0.3604), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8768, LOSS_CLASSIFICATION=0.5054, LOSS_BBOX_REGRESSION=0.3714, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2593 MiB
[RTN] tracker > rodada 24 cliente 1: treino=6.0s (5.9s/epoca), VRAM pico=2593 MiB, RAM pico=5687 MiB, energia GPU=1243 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.9417 (classification=0.5389, bbox_regression=0.4028), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.7280 (classification=0.3515, bbox_regression=0.3765), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8474, LOSS_CLASSIFICATION=0.4681, LOSS_BBOX_REGRESSION=0.3793, BOXES=5739.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 24 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2638 MiB, RAM pico=5668 MiB, energia GPU=2197 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=0.5445 (classification=0.2271, bbox_regression=0.3174), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.6526 (classification=0.3173, bbox_regression=0.3353), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6795, LOSS_CLASSIFICATION=0.3544, LOSS_BBOX_REGRESSION=0.3251, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 24 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2522 MiB, RAM pico=5559 MiB, energia GPU=2055 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.7082 (classification=0.3359, bbox_regression=0.3723), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.7138 (classification=0.3164, bbox_regression=0.3974), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7397, LOSS_CLASSIFICATION=0.3903, LOSS_BBOX_REGRESSION=0.3494, BOXES=3240.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2642 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2642 MiB, RAM pico=5639 MiB, energia GPU=2000 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.04s, RAM pico=5247 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=34.95 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 24: PRECISION=0.7697, RECALL=0.8954, F1=0.8278, AP_TESE=0.8269, AP_VOC=0.8952, AP50=0.6510, F1_IOU50=0.6918, THRESHOLD=0.5000, PREDICTIONS=356.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8278
[RTN] fl/ckpt > sem melhora: AP atual=0.8952, melhor=0.8986 (rodada 20)
[RTN] fl/srv > rodada 24/30 concluida em 45s; loss_treino=0.7679, F1_val=0.8278, AP_VOC_val=0.8952
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.7637 (classification=0.3892, bbox_regression=0.3745), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7210, LOSS_CLASSIFICATION=0.3572, LOSS_BBOX_REGRESSION=0.3638, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2552 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2552 MiB, RAM pico=5700 MiB, energia GPU=1355 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7621 (classification=0.4005, bbox_regression=0.3616), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8582, LOSS_CLASSIFICATION=0.4875, LOSS_BBOX_REGRESSION=0.3708, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2588 MiB
[RTN] tracker > rodada 25 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2588 MiB, RAM pico=5655 MiB, energia GPU=1316 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.9573 (classification=0.5614, bbox_regression=0.3959), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8404 (classification=0.4398, bbox_regression=0.4005), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8620, LOSS_CLASSIFICATION=0.4828, LOSS_BBOX_REGRESSION=0.3791, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2634 MiB
[RTN] tracker > rodada 25 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2634 MiB, RAM pico=5667 MiB, energia GPU=2237 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.5143 (classification=0.1856, bbox_regression=0.3286), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.6395 (classification=0.2777, bbox_regression=0.3618), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6469, LOSS_CLASSIFICATION=0.3234, LOSS_BBOX_REGRESSION=0.3236, BOXES=857.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2525 MiB
[RTN] tracker > rodada 25 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2525 MiB, RAM pico=5629 MiB, energia GPU=2047 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.6903 (classification=0.3474, bbox_regression=0.3429), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.6251 (classification=0.2864, bbox_regression=0.3387), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7194, LOSS_CLASSIFICATION=0.3767, LOSS_BBOX_REGRESSION=0.3427, BOXES=3218.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2649 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2649 MiB, RAM pico=5650 MiB, energia GPU=2022 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.05s, RAM pico=5246 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=36.41 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 25: PRECISION=0.7394, RECALL=0.9085, F1=0.8152, AP_TESE=0.8368, AP_VOC=0.8972, AP50=0.6730, F1_IOU50=0.6950, THRESHOLD=0.5000, PREDICTIONS=376.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8331
[RTN] fl/ckpt > sem melhora: AP atual=0.8972, melhor=0.8986 (rodada 20)
[RTN] fl/srv > rodada 25/30 concluida em 47s; loss_treino=0.7573, F1_val=0.8152, AP_VOC_val=0.8972
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.6609 (classification=0.3235, bbox_regression=0.3374), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7221, LOSS_CLASSIFICATION=0.3573, LOSS_BBOX_REGRESSION=0.3648, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2547 MiB
[RTN] tracker > rodada 26 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5701 MiB, energia GPU=1337 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.7885 (classification=0.4252, bbox_regression=0.3633), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8537, LOSS_CLASSIFICATION=0.4826, LOSS_BBOX_REGRESSION=0.3711, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2590 MiB
[RTN] tracker > rodada 26 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2590 MiB, RAM pico=5683 MiB, energia GPU=1289 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.7573 (classification=0.4034, bbox_regression=0.3539), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.7818 (classification=0.4140, bbox_regression=0.3678), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8341, LOSS_CLASSIFICATION=0.4558, LOSS_BBOX_REGRESSION=0.3783, BOXES=5754.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 26 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2638 MiB, RAM pico=5670 MiB, energia GPU=2281 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.5560 (classification=0.2236, bbox_regression=0.3324), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.5776 (classification=0.2471, bbox_regression=0.3305), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6008, LOSS_CLASSIFICATION=0.2869, LOSS_BBOX_REGRESSION=0.3138, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2525 MiB
[RTN] tracker > rodada 26 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2525 MiB, RAM pico=5592 MiB, energia GPU=2119 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.8865 (classification=0.5074, bbox_regression=0.3791), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.5721 (classification=0.2345, bbox_regression=0.3376), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7004, LOSS_CLASSIFICATION=0.3491, LOSS_BBOX_REGRESSION=0.3513, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2645 MiB
[RTN] tracker > rodada 26 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2645 MiB, RAM pico=5636 MiB, energia GPU=2014 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.04s, RAM pico=5244 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=37.86 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 26: PRECISION=0.7597, RECALL=0.8987, F1=0.8234, AP_TESE=0.8291, AP_VOC=0.8928, AP50=0.6727, F1_IOU50=0.7036, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8295
[RTN] fl/ckpt > sem melhora: AP atual=0.8928, melhor=0.8986 (rodada 20)
[RTN] fl/srv > rodada 26/30 concluida em 47s; loss_treino=0.7346, F1_val=0.8234, AP_VOC_val=0.8928
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6434 (classification=0.2977, bbox_regression=0.3457), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7145, LOSS_CLASSIFICATION=0.3507, LOSS_BBOX_REGRESSION=0.3638, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2549 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5652 MiB, energia GPU=1354 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.9153 (classification=0.5378, bbox_regression=0.3775), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8603, LOSS_CLASSIFICATION=0.4879, LOSS_BBOX_REGRESSION=0.3724, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2589 MiB
[RTN] tracker > rodada 27 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5651 MiB, energia GPU=1241 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.8247 (classification=0.4569, bbox_regression=0.3678), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=0.6895 (classification=0.3589, bbox_regression=0.3306), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8324, LOSS_CLASSIFICATION=0.4542, LOSS_BBOX_REGRESSION=0.3782, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2639 MiB
[RTN] tracker > rodada 27 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2639 MiB, RAM pico=5653 MiB, energia GPU=2311 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.4673 (classification=0.2060, bbox_regression=0.2613), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.6843 (classification=0.3358, bbox_regression=0.3485), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6605, LOSS_CLASSIFICATION=0.3416, LOSS_BBOX_REGRESSION=0.3189, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2522 MiB
[RTN] tracker > rodada 27 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5627 MiB, energia GPU=2086 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.5959 (classification=0.2678, bbox_regression=0.3281), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.7461 (classification=0.3899, bbox_regression=0.3562), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7400, LOSS_CLASSIFICATION=0.3915, LOSS_BBOX_REGRESSION=0.3484, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2651 MiB
[RTN] tracker > rodada 27 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2651 MiB, RAM pico=5590 MiB, energia GPU=1985 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.04s, RAM pico=5243 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=39.32 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 27: PRECISION=0.7541, RECALL=0.9020, F1=0.8214, AP_TESE=0.8336, AP_VOC=0.8980, AP50=0.6620, F1_IOU50=0.6964, THRESHOLD=0.5000, PREDICTIONS=366.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8346
[RTN] fl/ckpt > sem melhora: AP atual=0.8980, melhor=0.8986 (rodada 20)
[RTN] fl/srv > rodada 27/30 concluida em 47s; loss_treino=0.7570, F1_val=0.8214, AP_VOC_val=0.8980
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7490 (classification=0.3566, bbox_regression=0.3923), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7256, LOSS_CLASSIFICATION=0.3608, LOSS_BBOX_REGRESSION=0.3648, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2547 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2547 MiB, RAM pico=5720 MiB, energia GPU=1311 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.8789 (classification=0.5068, bbox_regression=0.3721), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8806, LOSS_CLASSIFICATION=0.5083, LOSS_BBOX_REGRESSION=0.3723, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2594 MiB
[RTN] tracker > rodada 28 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2594 MiB, RAM pico=5688 MiB, energia GPU=1258 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.8052 (classification=0.4228, bbox_regression=0.3824), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.7159 (classification=0.3150, bbox_regression=0.4009), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8288, LOSS_CLASSIFICATION=0.4468, LOSS_BBOX_REGRESSION=0.3820, BOXES=5826.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2634 MiB
[RTN] tracker > rodada 28 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2634 MiB, RAM pico=5683 MiB, energia GPU=2325 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.6375 (classification=0.3133, bbox_regression=0.3243), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.6540 (classification=0.3382, bbox_regression=0.3158), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6508, LOSS_CLASSIFICATION=0.3246, LOSS_BBOX_REGRESSION=0.3262, BOXES=875.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2525 MiB
[RTN] tracker > rodada 28 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2525 MiB, RAM pico=5607 MiB, energia GPU=2114 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=4.1779 (classification=3.9205, bbox_regression=0.2575), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.6070 (classification=0.2806, bbox_regression=0.3264), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7202, LOSS_CLASSIFICATION=0.3740, LOSS_BBOX_REGRESSION=0.3463, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2647 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2647 MiB, RAM pico=5578 MiB, energia GPU=2043 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.04s, RAM pico=5241 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=40.77 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 28: PRECISION=0.7611, RECALL=0.8954, F1=0.8228, AP_TESE=0.8277, AP_VOC=0.8939, AP50=0.6683, F1_IOU50=0.6937, THRESHOLD=0.5000, PREDICTIONS=360.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8361
[RTN] fl/ckpt > sem melhora: AP atual=0.8939, melhor=0.8986 (rodada 20)
[RTN] fl/srv > rodada 28/30 concluida em 47s; loss_treino=0.7538, F1_val=0.8228, AP_VOC_val=0.8939
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.6630 (classification=0.3172, bbox_regression=0.3457), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7271, LOSS_CLASSIFICATION=0.3619, LOSS_BBOX_REGRESSION=0.3652, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2550 MiB
[RTN] tracker > rodada 29 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5668 MiB, energia GPU=1368 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=1.0871 (classification=0.6616, bbox_regression=0.4255), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8628, LOSS_CLASSIFICATION=0.4882, LOSS_BBOX_REGRESSION=0.3747, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2592 MiB
[RTN] tracker > rodada 29 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2592 MiB, RAM pico=5648 MiB, energia GPU=1309 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.6854 (classification=0.3248, bbox_regression=0.3605), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.9187 (classification=0.5266, bbox_regression=0.3921), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8304, LOSS_CLASSIFICATION=0.4524, LOSS_BBOX_REGRESSION=0.3779, BOXES=5770.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2638 MiB
[RTN] tracker > rodada 29 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2638 MiB, RAM pico=5692 MiB, energia GPU=2248 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=1.0031 (classification=0.6102, bbox_regression=0.3929), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.7915 (classification=0.3911, bbox_regression=0.4003), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6707, LOSS_CLASSIFICATION=0.3535, LOSS_BBOX_REGRESSION=0.3171, BOXES=846.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2522 MiB
[RTN] tracker > rodada 29 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2522 MiB, RAM pico=5627 MiB, energia GPU=2098 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.5964 (classification=0.2544, bbox_regression=0.3420), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.8273 (classification=0.4728, bbox_regression=0.3546), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7067, LOSS_CLASSIFICATION=0.3611, LOSS_BBOX_REGRESSION=0.3456, BOXES=3197.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2644 MiB
[RTN] tracker > rodada 29 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2644 MiB, RAM pico=5672 MiB, energia GPU=2031 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.04s, RAM pico=5241 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=42.23 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 29: PRECISION=0.7555, RECALL=0.8987, F1=0.8209, AP_TESE=0.8283, AP_VOC=0.8934, AP50=0.6720, F1_IOU50=0.6985, THRESHOLD=0.5000, PREDICTIONS=364.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8255
[RTN] fl/ckpt > sem melhora: AP atual=0.8934, melhor=0.8986 (rodada 20)
[RTN] fl/srv > rodada 29/30 concluida em 47s; loss_treino=0.7537, F1_val=0.8209, AP_VOC_val=0.8934
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.7279 (classification=0.3802, bbox_regression=0.3477), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7301, LOSS_CLASSIFICATION=0.3642, LOSS_BBOX_REGRESSION=0.3659, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2547 MiB
[RTN] tracker > rodada 30 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2547 MiB, RAM pico=5701 MiB, energia GPU=1405 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9533 (classification=0.5686, bbox_regression=0.3847), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8839, LOSS_CLASSIFICATION=0.5107, LOSS_BBOX_REGRESSION=0.3733, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2590 MiB
[RTN] tracker > rodada 30 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2590 MiB, RAM pico=5692 MiB, energia GPU=1285 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.7866 (classification=0.4117, bbox_regression=0.3749), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.7880 (classification=0.4472, bbox_regression=0.3408), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8947, LOSS_CLASSIFICATION=0.5216, LOSS_BBOX_REGRESSION=0.3731, BOXES=5760.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2635 MiB
[RTN] tracker > rodada 30 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2635 MiB, RAM pico=5656 MiB, energia GPU=2281 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.6028 (classification=0.2787, bbox_regression=0.3242), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.6524 (classification=0.3110, bbox_regression=0.3414), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6818, LOSS_CLASSIFICATION=0.3629, LOSS_BBOX_REGRESSION=0.3189, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 30 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2522 MiB, RAM pico=5588 MiB, energia GPU=2136 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.6747 (classification=0.3130, bbox_regression=0.3617), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.7148 (classification=0.3624, bbox_regression=0.3524), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6705, LOSS_CLASSIFICATION=0.3257, LOSS_BBOX_REGRESSION=0.3447, BOXES=3236.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2651 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2651 MiB, RAM pico=5614 MiB, energia GPU=2006 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.04s, RAM pico=5244 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=43.69 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=17, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 30: PRECISION=0.7432, RECALL=0.8987, F1=0.8136, AP_TESE=0.8253, AP_VOC=0.8938, AP50=0.6599, F1_IOU50=0.6864, THRESHOLD=0.5000, PREDICTIONS=370.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8274
[RTN] fl/ckpt > sem melhora: AP atual=0.8938, melhor=0.8986 (rodada 20)
[RTN] fl/srv > rodada 30/30 concluida em 47s; loss_treino=0.7678, F1_val=0.8136, AP_VOC_val=0.8938
[RTN] OK: treino federado (fedavg) | 1388.8s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 20 com limiar 0.60
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=41, acertos(IoU 0.1)=29
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=22, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=52, acertos(IoU 0.1)=39
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=28
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=17, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=25, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=58, acertos(IoU 0.1)=40
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 18/40: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=19, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste 19/40: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > teste 20/40: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 21/40: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste 22/40: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 23/40: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste 24/40: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 25/40: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 26/40: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 27/40: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=14, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=31, acertos(IoU 0.1)=25
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=26, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=23, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8338, RECALL=0.9072, F1=0.8690, AP_TESE=0.8659, AP_VOC=0.9256, AP50=0.6988, F1_IOU50=0.7410, THRESHOLD=0.5000, PREDICTIONS=668.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.60 (escolhido na validacao): PRECISION=0.8901, RECALL=0.8306, F1=0.8593, AP_TESE=0.8011, AP_VOC=0.9256, AP50=0.6988, F1_IOU50=0.7380, THRESHOLD=0.6000, PREDICTIONS=573.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.030s +- 0.008s, RAM +0 MiB (modelos em memoria=972 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.058s +- 0.001s, RAM +131 MiB (modelos em memoria=1667 MiB)
[RTN] OK: escalabilidade da agregacao | 0.9s
[codecarbon WARNING @ 09:46:25] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.69 GB (download 21.84 + upload 21.84) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.6 s |
[RTN] tracker > | tempo medio por epoca local | 8.6 s |
[RTN] tracker > | pico de VRAM num cliente | 2653 MiB |
[RTN] tracker > | pico de RAM (processo) | 5745 MiB |
[RTN] tracker > | energia da GPU nos clientes | 74.6 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.04 s |
[RTN] tracker > | pico de RAM na agregacao | +138 MiB medidos; 972 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.030, 10: 0.058 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 44: ok em 0.39 h
[RTN] sementes > ===== semente 45 (4/5) =====
[RTN] rtn/run > experimento federado: retinanet-fedavg
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fedavg-3/input codigo=/nfs/tmp/bernardozschaber/fedavg-3/input output=/output/seed_45
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fedavg', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_45', 'RETINA_SEED': '45', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=45, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 59 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/Annotation.csv (113694 bytes)
[RTN] rtn/dados > csv interpretado: 3145 linhas; colunas=['filename', 'xmin', 'ymin', 'xmax', 'ymax', 'label']
[RTN] rtn/dados > rotulos presentes: {'bacillus': 2941, 'cluster': 204}; o detector e de uma classe, entao todos contam como objeto positivo
[RTN] rtn/dados > anotacoes validas: 3145 caixas em 200 imagens; duplicatas removidas=0
[RTN] rtn/dados > tamanho das caixas (px originais, sqrt(area)): p10=51.4, mediana=72.3, p90=116.5; largura mediana=71.0, altura mediana=78.0
[RTN] rtn/dados > escala das imagens: 0.5533 (automatica (bacilo mediano -> 40 px)); bacilo mediano passa a ter ~40.0 px
[RTN] OK: ler o Annotation.csv | 0.0s
[RTN] INICIO: validar e carregar as imagens anotadas
[RTN] rtn/dados > imagem excluida por configuracao: S4F18.jpg
[RTN] rtn/dados > conferindo a leitura de 199 imagens anotadas
[RTN] rtn/dados > tamanho original das imagens: largura 794-2560, altura 797-2557
[RTN] rtn/dados > validacao das imagens concluida: legiveis=199, ignoradas=0; cache em RAM=589 MiB (199 imagens)
[RTN] OK: validar e carregar as imagens anotadas | 6.2s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.1s
[RTN] OK: construcao do Dataset | 6.3s
[RTN] INICIO: montar servidor e clientes
[RTN] rtn/modelo > iniciando a construcao do retinanet R50-FPN v2
[RTN] rtn/modelo > backbone pre-treinado COCO: True
[RTN] INICIO: carregar o detector e o backbone ResNet-50
[RTN] OK: carregar o detector e o backbone ResNet-50 | 0.4s
[RTN] INICIO: ajustar ancoras e cabeca de classificacao
[RTN] OK: ajustar ancoras e cabeca de classificacao | 0.0s
[RTN] rtn/modelo > ancoras: ((16, 20, 25), (32, 40, 51), (64, 81, 102), (128, 161, 203), (256, 323, 406)); classes=2 (inclui o fundo); camadas treinaveis do backbone=5
[RTN] rtn/modelo > entrada fixa em 640x640; score_thresh=0.05, nms_thresh=0.3, detections_per_img=300
[RTN] rtn/modelo > parametros: total=36,352,630, treinaveis=36,352,630
[RTN] rtn/modelo > construcao concluida
[RTN] rtn/exp > experimento centralizado criado
[RTN] rtn/exp > dispositivo selecionado: cuda
[RTN] rtn/exp > gpu: NVIDIA H200 MIG 1g.18gb; CUDA=12.6
[RTN] rtn/exp > treinamento: epochs=30, lr=0.0019415041246955004, momentum=0.9481744067950815, weight_decay=0.0003462732784236152, warmup=300 passos + cosseno, grad_clip=5.0
[RTN] rtn/exp > avaliacao (protocolo da tese): IoU=0.1, limiar de score=0.5, NMS entre ladrilhos=0.25
[RTN] rtn/exp > checkpoint: /output/seed_45/retinanet_bacilos.pt
[RTN] fl/srv > estrategia=fedavg; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.6 MB (362/362 tensores; BatchNorm: 265 tensores, agregados)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.4s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 09:46:38] offline tracker init
[codecarbon WARNING @ 09:46:38] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fedavg-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_45/tracker
[RTN] OK: montar servidor e clientes | 2.9s
[RTN] INICIO: treino federado (fedavg)
[RTN] fl/srv > INICIO: fedavg, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[17, 10, 6, 16]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fedavg-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.3423 (classification=1.7417, bbox_regression=0.6006), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.4752, LOSS_CLASSIFICATION=1.8617, LOSS_BBOX_REGRESSION=0.6135, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2551 MiB
[RTN] tracker > rodada 1 cliente 0: treino=7.7s (7.7s/epoca), VRAM pico=2551 MiB, RAM pico=3455 MiB, energia GPU=1562 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[34, 15, 11, 12]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=2.9952 (classification=2.3863, bbox_regression=0.6089), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.7223, LOSS_CLASSIFICATION=2.1248, LOSS_BBOX_REGRESSION=0.5975, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2590 MiB
[RTN] tracker > rodada 1 cliente 1: treino=5.6s (5.6s/epoca), VRAM pico=2590 MiB, RAM pico=3402 MiB, energia GPU=1191 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[2, 48, 8, 6]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.3811 (classification=1.7799, bbox_regression=0.6012), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=2.1605 (classification=1.5724, bbox_regression=0.5881), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.5945, LOSS_CLASSIFICATION=1.9994, LOSS_BBOX_REGRESSION=0.5951, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2636 MiB
[RTN] tracker > rodada 1 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2636 MiB, RAM pico=3503 MiB, energia GPU=2194 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[1, 13, 2, 6]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=2.7536 (classification=2.1126, bbox_regression=0.6410), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.5033 (classification=1.9130, bbox_regression=0.5903), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.9561, LOSS_CLASSIFICATION=2.3570, LOSS_BBOX_REGRESSION=0.5991, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2519 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2519 MiB, RAM pico=3628 MiB, energia GPU=2017 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[10, 1, 4, 7]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=2.5647 (classification=1.9521, bbox_regression=0.6127), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=1.9330 (classification=1.3255, bbox_regression=0.6074), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.8150, LOSS_CLASSIFICATION=2.2064, LOSS_BBOX_REGRESSION=0.6086, BOXES=3207.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2645 MiB
[RTN] tracker > rodada 1 cliente 4: treino=9.5s (9.4s/epoca), VRAM pico=2645 MiB, RAM pico=3818 MiB, energia GPU=2027 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.05s, RAM pico=3893 MiB (+136; modelos em memoria=972 MiB), comunicacao acumulada=1.46 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=8, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=2, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=3, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=5, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=7, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] fl/valid > rodada 1: PRECISION=0.3235, RECALL=0.0719, F1=0.1176, AP_TESE=0.0262, AP_VOC=0.2027, AP50=0.0223, F1_IOU50=0.0374, THRESHOLD=0.5000, PREDICTIONS=68.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.3500, F1_BEST_THRESHOLD=0.2948
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.2027 na rodada 1; limiar escolhido=0.35
[RTN] fl/srv > rodada 1/30 concluida em 47s; loss_treino=2.7290, F1_val=0.1176, AP_VOC_val=0.2027
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.3949 (classification=0.8037, bbox_regression=0.5912), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.3555, LOSS_CLASSIFICATION=0.7603, LOSS_BBOX_REGRESSION=0.5952, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=4652 MiB, energia GPU=1393 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.3878 (classification=0.8018, bbox_regression=0.5860), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.6673, LOSS_CLASSIFICATION=1.0830, LOSS_BBOX_REGRESSION=0.5843, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2587 MiB
[RTN] tracker > rodada 2 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2587 MiB, RAM pico=4594 MiB, energia GPU=1229 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.7789 (classification=1.2247, bbox_regression=0.5541), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=1.5203 (classification=0.9287, bbox_regression=0.5916), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.8591, LOSS_CLASSIFICATION=1.2894, LOSS_BBOX_REGRESSION=0.5697, BOXES=5745.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2635 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2635 MiB, RAM pico=4722 MiB, energia GPU=2215 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
/nfs/tmp/bernardozschaber/fedavg-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=2.2202 (classification=1.6428, bbox_regression=0.5773), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=1.6053 (classification=1.0264, bbox_regression=0.5790), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=3.0625, LOSS_CLASSIFICATION=2.5059, LOSS_BBOX_REGRESSION=0.5567, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 2 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2523 MiB, RAM pico=4873 MiB, energia GPU=1994 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=1.6549 (classification=1.0578, bbox_regression=0.5971), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=1.5660 (classification=0.9909, bbox_regression=0.5750), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.0529, LOSS_CLASSIFICATION=1.4636, LOSS_BBOX_REGRESSION=0.5893, BOXES=3187.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2646 MiB
[RTN] tracker > rodada 2 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2646 MiB, RAM pico=4946 MiB, energia GPU=1985 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.06s, RAM pico=5048 MiB (+138; modelos em memoria=972 MiB), comunicacao acumulada=2.91 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=31, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=26, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=48, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=12, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=23, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=55, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=23, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=34, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=34, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=54, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=35, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=23, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=81, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=15, acertos(IoU 0.1)=11
[RTN] fl/valid > rodada 2: PRECISION=0.3392, RECALL=0.6275, F1=0.4404, AP_TESE=0.3879, AP_VOC=0.5065, AP50=0.1607, F1_IOU50=0.2431, THRESHOLD=0.5000, PREDICTIONS=566.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.7500, F1_BEST_THRESHOLD=0.4909
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.2027 -> 0.5065 na rodada 2; limiar escolhido=0.75
[RTN] fl/srv > rodada 2/30 concluida em 46s; loss_treino=2.0857, F1_val=0.4404, AP_VOC_val=0.5065
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.1166 (classification=0.5669, bbox_regression=0.5498), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1217, LOSS_CLASSIFICATION=0.5550, LOSS_BBOX_REGRESSION=0.5667, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2550 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2550 MiB, RAM pico=5429 MiB, energia GPU=1395 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.3082 (classification=0.7498, bbox_regression=0.5584), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4490, LOSS_CLASSIFICATION=0.8832, LOSS_BBOX_REGRESSION=0.5658, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 3 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5421 MiB, energia GPU=1302 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=1.4124 (classification=0.8553, bbox_regression=0.5571), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.3670 (classification=0.8195, bbox_regression=0.5475), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.5147, LOSS_CLASSIFICATION=0.9658, LOSS_BBOX_REGRESSION=0.5490, BOXES=5762.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2634 MiB, RAM pico=5444 MiB, energia GPU=2219 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=5.1259 (classification=4.6947, bbox_regression=0.4313), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=1.4424 (classification=0.8593, bbox_regression=0.5831), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.5854, LOSS_CLASSIFICATION=1.0372, LOSS_BBOX_REGRESSION=0.5483, BOXES=887.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2529 MiB
[RTN] tracker > rodada 3 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2529 MiB, RAM pico=5421 MiB, energia GPU=2088 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.4001 (classification=0.8245, bbox_regression=0.5756), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.1028 (classification=0.5502, bbox_regression=0.5525), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.5326, LOSS_CLASSIFICATION=0.9721, LOSS_BBOX_REGRESSION=0.5605, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 3 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2648 MiB, RAM pico=5364 MiB, energia GPU=2002 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.04s, RAM pico=5279 MiB (+110; modelos em memoria=972 MiB), comunicacao acumulada=4.37 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=25, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=18, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=32, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=20, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=12, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=23, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=48, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=11, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=25, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=27, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=42, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=19, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=58, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=20, acertos(IoU 0.1)=16
[RTN] fl/valid > rodada 3: PRECISION=0.4891, RECALL=0.7320, F1=0.5864, AP_TESE=0.5715, AP_VOC=0.6813, AP50=0.2538, F1_IOU50=0.3220, THRESHOLD=0.5000, PREDICTIONS=458.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.7000, F1_BEST_THRESHOLD=0.6294
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.5065 -> 0.6813 na rodada 3; limiar escolhido=0.70
[RTN] fl/srv > rodada 3/30 concluida em 47s; loss_treino=1.4671, F1_val=0.5864, AP_VOC_val=0.6813
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=1.0099 (classification=0.4800, bbox_regression=0.5299), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0266, LOSS_CLASSIFICATION=0.4914, LOSS_BBOX_REGRESSION=0.5352, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5670 MiB, energia GPU=1364 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.2133 (classification=0.6788, bbox_regression=0.5345), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2690, LOSS_CLASSIFICATION=0.7235, LOSS_BBOX_REGRESSION=0.5455, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 4 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2593 MiB, RAM pico=5628 MiB, energia GPU=1273 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.2855 (classification=0.7482, bbox_regression=0.5373), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.2019 (classification=0.6795, bbox_regression=0.5224), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2996, LOSS_CLASSIFICATION=0.7705, LOSS_BBOX_REGRESSION=0.5290, BOXES=5796.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 4 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2640 MiB, RAM pico=5677 MiB, energia GPU=2188 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=2.3132 (classification=1.9037, bbox_regression=0.4094), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=0.9482 (classification=0.4260, bbox_regression=0.5222), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2371, LOSS_CLASSIFICATION=0.7319, LOSS_BBOX_REGRESSION=0.5052, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 4 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2522 MiB, RAM pico=5615 MiB, energia GPU=2073 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.0569 (classification=0.5053, bbox_regression=0.5516), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=1.2686 (classification=0.7581, bbox_regression=0.5105), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2625, LOSS_CLASSIFICATION=0.7320, LOSS_BBOX_REGRESSION=0.5305, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2650 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2650 MiB, RAM pico=5676 MiB, energia GPU=1996 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.06s, RAM pico=5280 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=5.82 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=22, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=25, acertos(IoU 0.1)=16
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=33, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=36, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=17, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=18, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=32, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=41, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=22
[RTN] fl/valid > rodada 4: PRECISION=0.6380, RECALL=0.8007, F1=0.7101, AP_TESE=0.6869, AP_VOC=0.7920, AP50=0.3050, F1_IOU50=0.4348, THRESHOLD=0.5000, PREDICTIONS=384.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.7232
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6813 -> 0.7920 na rodada 4; limiar escolhido=0.55
[RTN] fl/srv > rodada 4/30 concluida em 47s; loss_treino=1.2311, F1_val=0.7101, AP_VOC_val=0.7920
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=0.9753 (classification=0.4729, bbox_regression=0.5024), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9529, LOSS_CLASSIFICATION=0.4455, LOSS_BBOX_REGRESSION=0.5074, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2552 MiB
[RTN] tracker > rodada 5 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2552 MiB, RAM pico=5710 MiB, energia GPU=1420 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=1.0732 (classification=0.5598, bbox_regression=0.5134), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1399, LOSS_CLASSIFICATION=0.6159, LOSS_BBOX_REGRESSION=0.5240, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2590 MiB
[RTN] tracker > rodada 5 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5678 MiB, energia GPU=1302 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.1256 (classification=0.6115, bbox_regression=0.5141), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.0654 (classification=0.5594, bbox_regression=0.5060), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1755, LOSS_CLASSIFICATION=0.6680, LOSS_BBOX_REGRESSION=0.5076, BOXES=5723.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2637 MiB
[RTN] tracker > rodada 5 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2637 MiB, RAM pico=5708 MiB, energia GPU=2245 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=1.5110 (classification=0.9973, bbox_regression=0.5136), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=1.2195 (classification=0.7164, bbox_regression=0.5032), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.4480, LOSS_CLASSIFICATION=0.9757, LOSS_BBOX_REGRESSION=0.4723, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 5 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2522 MiB, RAM pico=5649 MiB, energia GPU=2125 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=1.1062 (classification=0.5951, bbox_regression=0.5111), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=0.9994 (classification=0.4759, bbox_regression=0.5235), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.3845, LOSS_CLASSIFICATION=0.8854, LOSS_BBOX_REGRESSION=0.4991, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 5 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2642 MiB, RAM pico=5574 MiB, energia GPU=2020 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.04s, RAM pico=5280 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=7.28 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=24, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=32, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=38, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=31, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=26, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=44, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=25
[RTN] fl/valid > rodada 5: PRECISION=0.6846, RECALL=0.8301, F1=0.7504, AP_TESE=0.7383, AP_VOC=0.8239, AP50=0.3310, F1_IOU50=0.4756, THRESHOLD=0.5000, PREDICTIONS=371.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.7861
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7920 -> 0.8239 na rodada 5; limiar escolhido=0.60
[RTN] fl/srv > rodada 5/30 concluida em 47s; loss_treino=1.2483, F1_val=0.7504, AP_VOC_val=0.8239
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=0.8990 (classification=0.4069, bbox_regression=0.4921), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9142, LOSS_CLASSIFICATION=0.4310, LOSS_BBOX_REGRESSION=0.4832, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 6 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2547 MiB, RAM pico=5679 MiB, energia GPU=1421 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=1.0413 (classification=0.5313, bbox_regression=0.5100), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1319, LOSS_CLASSIFICATION=0.6260, LOSS_BBOX_REGRESSION=0.5059, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2590 MiB
[RTN] tracker > rodada 6 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5675 MiB, energia GPU=1214 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=1.3830 (classification=0.8827, bbox_regression=0.5004), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.2188 (classification=0.7402, bbox_regression=0.4786), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.5846, LOSS_CLASSIFICATION=1.1007, LOSS_BBOX_REGRESSION=0.4839, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2636 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2636 MiB, RAM pico=5666 MiB, energia GPU=2243 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=0.8606 (classification=0.3829, bbox_regression=0.4777), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=0.7836 (classification=0.3445, bbox_regression=0.4391), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0375, LOSS_CLASSIFICATION=0.5926, LOSS_BBOX_REGRESSION=0.4449, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 6 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5668 MiB, energia GPU=2086 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=0.9556 (classification=0.4855, bbox_regression=0.4700), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=0.8384 (classification=0.4009, bbox_regression=0.4374), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0078, LOSS_CLASSIFICATION=0.5271, LOSS_BBOX_REGRESSION=0.4807, BOXES=3224.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2645 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2645 MiB, RAM pico=5625 MiB, energia GPU=2021 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.04s, RAM pico=5280 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=8.74 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=22, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=24, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=41, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 6: PRECISION=0.7112, RECALL=0.8693, F1=0.7824, AP_TESE=0.7826, AP_VOC=0.8448, AP50=0.4271, F1_IOU50=0.5500, THRESHOLD=0.5000, PREDICTIONS=374.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.7974
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8239 -> 0.8448 na rodada 6; limiar escolhido=0.60
[RTN] fl/srv > rodada 6/30 concluida em 47s; loss_treino=1.1629, F1_val=0.7824, AP_VOC_val=0.8448
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.8540 (classification=0.3846, bbox_regression=0.4694), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8723, LOSS_CLASSIFICATION=0.4144, LOSS_BBOX_REGRESSION=0.4580, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5669 MiB, energia GPU=1444 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=1.1779 (classification=0.6887, bbox_regression=0.4891), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0724, LOSS_CLASSIFICATION=0.5857, LOSS_BBOX_REGRESSION=0.4867, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2587 MiB
[RTN] tracker > rodada 7 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2587 MiB, RAM pico=5653 MiB, energia GPU=1238 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=1.0080 (classification=0.5251, bbox_regression=0.4829), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=1.0255 (classification=0.5370, bbox_regression=0.4885), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0645, LOSS_CLASSIFICATION=0.5933, LOSS_BBOX_REGRESSION=0.4713, BOXES=5747.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2637 MiB
[RTN] tracker > rodada 7 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2637 MiB, RAM pico=5685 MiB, energia GPU=2231 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=1.0246 (classification=0.5617, bbox_regression=0.4629), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=0.8112 (classification=0.3891, bbox_regression=0.4221), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0339, LOSS_CLASSIFICATION=0.6042, LOSS_BBOX_REGRESSION=0.4297, BOXES=841.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2523 MiB
[RTN] tracker > rodada 7 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2523 MiB, RAM pico=5670 MiB, energia GPU=2098 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=0.9174 (classification=0.4419, bbox_regression=0.4755), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=0.8576 (classification=0.4107, bbox_regression=0.4469), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9422, LOSS_CLASSIFICATION=0.4877, LOSS_BBOX_REGRESSION=0.4545, BOXES=3200.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2646 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2646 MiB, RAM pico=5581 MiB, energia GPU=2018 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.04s, RAM pico=5280 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=10.19 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 7: PRECISION=0.7402, RECALL=0.8660, F1=0.7982, AP_TESE=0.7910, AP_VOC=0.8637, AP50=0.4710, F1_IOU50=0.5723, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8205
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8448 -> 0.8637 na rodada 7; limiar escolhido=0.55
[RTN] fl/srv > rodada 7/30 concluida em 47s; loss_treino=1.0020, F1_val=0.7982, AP_VOC_val=0.8637
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.8834 (classification=0.4299, bbox_regression=0.4535), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8263, LOSS_CLASSIFICATION=0.3922, LOSS_BBOX_REGRESSION=0.4341, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2550 MiB
[RTN] tracker > rodada 8 cliente 0: treino=7.0s (7.0s/epoca), VRAM pico=2550 MiB, RAM pico=5686 MiB, energia GPU=1428 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=1.0052 (classification=0.5383, bbox_regression=0.4669), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0265, LOSS_CLASSIFICATION=0.5651, LOSS_BBOX_REGRESSION=0.4615, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2594 MiB
[RTN] tracker > rodada 8 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2594 MiB, RAM pico=5661 MiB, energia GPU=1219 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=1.0079 (classification=0.5314, bbox_regression=0.4765), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=0.9773 (classification=0.5072, bbox_regression=0.4701), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0528, LOSS_CLASSIFICATION=0.6016, LOSS_BBOX_REGRESSION=0.4511, BOXES=5765.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 8 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2640 MiB, RAM pico=5674 MiB, energia GPU=2216 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=0.7309 (classification=0.3164, bbox_regression=0.4145), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.7310 (classification=0.3329, bbox_regression=0.3981), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9233, LOSS_CLASSIFICATION=0.5250, LOSS_BBOX_REGRESSION=0.3983, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 8 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2522 MiB, RAM pico=5621 MiB, energia GPU=2113 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=1.0631 (classification=0.5679, bbox_regression=0.4952), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=0.9286 (classification=0.4989, bbox_regression=0.4297), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0059, LOSS_CLASSIFICATION=0.5746, LOSS_BBOX_REGRESSION=0.4313, BOXES=3248.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 8 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2652 MiB, RAM pico=5640 MiB, energia GPU=2008 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.04s, RAM pico=5277 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=11.65 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=35, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 8: PRECISION=0.7848, RECALL=0.8464, F1=0.8145, AP_TESE=0.7773, AP_VOC=0.8680, AP50=0.5174, F1_IOU50=0.6101, THRESHOLD=0.5000, PREDICTIONS=330.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8233
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8637 -> 0.8680 na rodada 8; limiar escolhido=0.55
[RTN] fl/srv > rodada 8/30 concluida em 47s; loss_treino=0.9738, F1_val=0.8145, AP_VOC_val=0.8680
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.7618 (classification=0.3569, bbox_regression=0.4049), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8027, LOSS_CLASSIFICATION=0.3868, LOSS_BBOX_REGRESSION=0.4158, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2548 MiB, RAM pico=5592 MiB, energia GPU=1398 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=0.9085 (classification=0.4704, bbox_regression=0.4380), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9721, LOSS_CLASSIFICATION=0.5319, LOSS_BBOX_REGRESSION=0.4403, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 9 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5676 MiB, energia GPU=1272 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=1.0303 (classification=0.6210, bbox_regression=0.4093), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=0.9929 (classification=0.5634, bbox_regression=0.4295), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9992, LOSS_CLASSIFICATION=0.5587, LOSS_BBOX_REGRESSION=0.4405, BOXES=5775.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 9 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5592 MiB, energia GPU=2202 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=1.0902 (classification=0.6772, bbox_regression=0.4130), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=0.6849 (classification=0.3873, bbox_regression=0.2976), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8598, LOSS_CLASSIFICATION=0.5021, LOSS_BBOX_REGRESSION=0.3577, BOXES=752.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 9 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2524 MiB, RAM pico=5565 MiB, energia GPU=2083 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=0.7796 (classification=0.3655, bbox_regression=0.4141), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=0.9058 (classification=0.4874, bbox_regression=0.4184), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9978, LOSS_CLASSIFICATION=0.5929, LOSS_BBOX_REGRESSION=0.4049, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2648 MiB, RAM pico=5571 MiB, energia GPU=2042 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.05s, RAM pico=5226 MiB (+30; modelos em memoria=972 MiB), comunicacao acumulada=13.11 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 9: PRECISION=0.7528, RECALL=0.8758, F1=0.8097, AP_TESE=0.8164, AP_VOC=0.8854, AP50=0.5334, F1_IOU50=0.6254, THRESHOLD=0.5000, PREDICTIONS=356.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8426
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8680 -> 0.8854 na rodada 9; limiar escolhido=0.60
[RTN] fl/srv > rodada 9/30 concluida em 47s; loss_treino=0.9324, F1_val=0.8097, AP_VOC_val=0.8854
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.8917 (classification=0.4669, bbox_regression=0.4248), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7886, LOSS_CLASSIFICATION=0.3858, LOSS_BBOX_REGRESSION=0.4028, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5678 MiB, energia GPU=1363 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=1.0876 (classification=0.6349, bbox_regression=0.4527), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9816, LOSS_CLASSIFICATION=0.5553, LOSS_BBOX_REGRESSION=0.4263, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 10 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2589 MiB, RAM pico=5626 MiB, energia GPU=1103 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=0.8267 (classification=0.3937, bbox_regression=0.4330), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=1.0322 (classification=0.5904, bbox_regression=0.4418), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9369, LOSS_CLASSIFICATION=0.5123, LOSS_BBOX_REGRESSION=0.4245, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 10 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2638 MiB, RAM pico=5684 MiB, energia GPU=1797 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.6663 (classification=0.3143, bbox_regression=0.3520), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.7334 (classification=0.3954, bbox_regression=0.3380), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=1.0021, LOSS_CLASSIFICATION=0.6362, LOSS_BBOX_REGRESSION=0.3659, BOXES=806.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 10 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2520 MiB, RAM pico=5663 MiB, energia GPU=2091 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=1.0598 (classification=0.6388, bbox_regression=0.4209), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.6561 (classification=0.2797, bbox_regression=0.3764), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8509, LOSS_CLASSIFICATION=0.4540, LOSS_BBOX_REGRESSION=0.3968, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2645 MiB, RAM pico=5613 MiB, energia GPU=2044 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.04s, RAM pico=5224 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=14.56 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=28, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=30, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 10: PRECISION=0.8433, RECALL=0.8268, F1=0.8350, AP_TESE=0.7725, AP_VOC=0.8723, AP50=0.5284, F1_IOU50=0.6403, THRESHOLD=0.5000, PREDICTIONS=300.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8350
[RTN] fl/ckpt > sem melhora: AP atual=0.8723, melhor=0.8854 (rodada 9)
[RTN] fl/srv > rodada 10/30 concluida em 47s; loss_treino=0.9169, F1_val=0.8350, AP_VOC_val=0.8723
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.6910 (classification=0.3112, bbox_regression=0.3797), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7793, LOSS_CLASSIFICATION=0.3845, LOSS_BBOX_REGRESSION=0.3948, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5640 MiB, energia GPU=1391 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=0.8485 (classification=0.4522, bbox_regression=0.3963), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9507, LOSS_CLASSIFICATION=0.5369, LOSS_BBOX_REGRESSION=0.4138, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 11 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2590 MiB, RAM pico=5616 MiB, energia GPU=1251 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.9293 (classification=0.4999, bbox_regression=0.4294), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=1.3653 (classification=0.9227, bbox_regression=0.4426), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=1.0345, LOSS_CLASSIFICATION=0.6212, LOSS_BBOX_REGRESSION=0.4133, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 11 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2636 MiB, RAM pico=5618 MiB, energia GPU=2143 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.5965 (classification=0.2179, bbox_regression=0.3786), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=0.6449 (classification=0.2904, bbox_regression=0.3546), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8029, LOSS_CLASSIFICATION=0.4522, LOSS_BBOX_REGRESSION=0.3506, BOXES=853.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 11 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2522 MiB, RAM pico=5598 MiB, energia GPU=2037 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=0.9068 (classification=0.5500, bbox_regression=0.3568), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=0.8957 (classification=0.4848, bbox_regression=0.4109), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8753, LOSS_CLASSIFICATION=0.4870, LOSS_BBOX_REGRESSION=0.3883, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2647 MiB, RAM pico=5587 MiB, energia GPU=1982 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.05s, RAM pico=5240 MiB (+18; modelos em memoria=972 MiB), comunicacao acumulada=16.02 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 11: PRECISION=0.7606, RECALL=0.8824, F1=0.8169, AP_TESE=0.8254, AP_VOC=0.8881, AP50=0.5847, F1_IOU50=0.6475, THRESHOLD=0.5000, PREDICTIONS=355.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8373
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8854 -> 0.8881 na rodada 11; limiar escolhido=0.55
[RTN] fl/srv > rodada 11/30 concluida em 45s; loss_treino=0.8940, F1_val=0.8169, AP_VOC_val=0.8881
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.7259 (classification=0.3683, bbox_regression=0.3576), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7557, LOSS_CLASSIFICATION=0.3674, LOSS_BBOX_REGRESSION=0.3882, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 12 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5693 MiB, energia GPU=1395 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.9677 (classification=0.5745, bbox_regression=0.3931), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9601, LOSS_CLASSIFICATION=0.5566, LOSS_BBOX_REGRESSION=0.4035, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 12 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2593 MiB, RAM pico=5640 MiB, energia GPU=1243 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=0.9420 (classification=0.5199, bbox_regression=0.4221), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=0.8218 (classification=0.4042, bbox_regression=0.4176), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9086, LOSS_CLASSIFICATION=0.4968, LOSS_BBOX_REGRESSION=0.4118, BOXES=5778.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 12 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2640 MiB, RAM pico=5617 MiB, energia GPU=2234 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.5872 (classification=0.2307, bbox_regression=0.3565), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=0.7001 (classification=0.4236, bbox_regression=0.2765), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7634, LOSS_CLASSIFICATION=0.4320, LOSS_BBOX_REGRESSION=0.3314, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2519 MiB
[RTN] tracker > rodada 12 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2519 MiB, RAM pico=5582 MiB, energia GPU=2088 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.8595 (classification=0.5157, bbox_regression=0.3439), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=0.6778 (classification=0.3425, bbox_regression=0.3353), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.8373, LOSS_CLASSIFICATION=0.4610, LOSS_BBOX_REGRESSION=0.3763, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2642 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2642 MiB, RAM pico=5585 MiB, energia GPU=2030 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.04s, RAM pico=5239 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=17.47 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 12: PRECISION=0.7583, RECALL=0.8922, F1=0.8198, AP_TESE=0.8288, AP_VOC=0.8922, AP50=0.6300, F1_IOU50=0.6787, THRESHOLD=0.5000, PREDICTIONS=360.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8358
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8881 -> 0.8922 na rodada 12; limiar escolhido=0.60
[RTN] fl/srv > rodada 12/30 concluida em 46s; loss_treino=0.8422, F1_val=0.8198, AP_VOC_val=0.8922
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.8137 (classification=0.4129, bbox_regression=0.4008), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7622, LOSS_CLASSIFICATION=0.3774, LOSS_BBOX_REGRESSION=0.3848, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 13 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5676 MiB, energia GPU=1406 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=0.7855 (classification=0.4046, bbox_regression=0.3809), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9208, LOSS_CLASSIFICATION=0.5234, LOSS_BBOX_REGRESSION=0.3975, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 13 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5641 MiB, energia GPU=1262 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.9789 (classification=0.5723, bbox_regression=0.4065), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.9400 (classification=0.5269, bbox_regression=0.4131), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=1.0420, LOSS_CLASSIFICATION=0.6399, LOSS_BBOX_REGRESSION=0.4021, BOXES=5847.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 13 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2640 MiB, RAM pico=5650 MiB, energia GPU=2232 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=0.7664 (classification=0.3735, bbox_regression=0.3929), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.9816 (classification=0.6166, bbox_regression=0.3650), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7238, LOSS_CLASSIFICATION=0.3798, LOSS_BBOX_REGRESSION=0.3440, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 13 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2525 MiB, RAM pico=5651 MiB, energia GPU=2110 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.6319 (classification=0.2682, bbox_regression=0.3637), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.7708 (classification=0.3879, bbox_regression=0.3829), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7527, LOSS_CLASSIFICATION=0.3780, LOSS_BBOX_REGRESSION=0.3746, BOXES=3233.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2647 MiB, RAM pico=5623 MiB, energia GPU=2005 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.04s, RAM pico=5241 MiB (+4; modelos em memoria=972 MiB), comunicacao acumulada=18.93 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 13: PRECISION=0.7669, RECALL=0.8922, F1=0.8248, AP_TESE=0.8308, AP_VOC=0.8837, AP50=0.6139, F1_IOU50=0.6647, THRESHOLD=0.5000, PREDICTIONS=356.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8428
[RTN] fl/ckpt > sem melhora: AP atual=0.8837, melhor=0.8922 (rodada 12)
[RTN] fl/srv > rodada 13/30 concluida em 46s; loss_treino=0.8431, F1_val=0.8248, AP_VOC_val=0.8837
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.7256 (classification=0.3644, bbox_regression=0.3612), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7448, LOSS_CLASSIFICATION=0.3647, LOSS_BBOX_REGRESSION=0.3800, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 14 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5674 MiB, energia GPU=1374 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=0.8213 (classification=0.4341, bbox_regression=0.3872), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9236, LOSS_CLASSIFICATION=0.5313, LOSS_BBOX_REGRESSION=0.3923, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2592 MiB
[RTN] tracker > rodada 14 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2592 MiB, RAM pico=5638 MiB, energia GPU=1257 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.9684 (classification=0.5498, bbox_regression=0.4186), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=0.7702 (classification=0.3717, bbox_regression=0.3984), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9018, LOSS_CLASSIFICATION=0.5006, LOSS_BBOX_REGRESSION=0.4013, BOXES=5739.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 14 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2640 MiB, RAM pico=5576 MiB, energia GPU=2175 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=0.6100 (classification=0.2838, bbox_regression=0.3261), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.8740 (classification=0.5158, bbox_regression=0.3582), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7653, LOSS_CLASSIFICATION=0.4233, LOSS_BBOX_REGRESSION=0.3420, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 14 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5630 MiB, energia GPU=2045 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.7711 (classification=0.3684, bbox_regression=0.4027), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.8385 (classification=0.4284, bbox_regression=0.4102), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8635, LOSS_CLASSIFICATION=0.4925, LOSS_BBOX_REGRESSION=0.3710, BOXES=3240.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2643 MiB, RAM pico=5610 MiB, energia GPU=1946 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.04s, RAM pico=5241 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=20.39 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 14: PRECISION=0.7527, RECALL=0.8954, F1=0.8179, AP_TESE=0.8271, AP_VOC=0.8925, AP50=0.6853, F1_IOU50=0.7045, THRESHOLD=0.5000, PREDICTIONS=364.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8363
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8922 -> 0.8925 na rodada 14; limiar escolhido=0.60
[RTN] fl/srv > rodada 14/30 concluida em 46s; loss_treino=0.8401, F1_val=0.8179, AP_VOC_val=0.8925
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.7586 (classification=0.3825, bbox_regression=0.3762), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7388, LOSS_CLASSIFICATION=0.3635, LOSS_BBOX_REGRESSION=0.3753, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5662 MiB, energia GPU=1365 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.7363 (classification=0.3734, bbox_regression=0.3629), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8845, LOSS_CLASSIFICATION=0.4983, LOSS_BBOX_REGRESSION=0.3862, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 15 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2589 MiB, RAM pico=5670 MiB, energia GPU=1251 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=1.0260 (classification=0.6095, bbox_regression=0.4165), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=0.8918 (classification=0.4770, bbox_regression=0.4148), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.9109, LOSS_CLASSIFICATION=0.5151, LOSS_BBOX_REGRESSION=0.3958, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 15 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2635 MiB, RAM pico=5653 MiB, energia GPU=2135 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=0.5863 (classification=0.2474, bbox_regression=0.3389), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.7825 (classification=0.4108, bbox_regression=0.3717), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.6857, LOSS_CLASSIFICATION=0.3487, LOSS_BBOX_REGRESSION=0.3369, BOXES=857.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 15 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2524 MiB, RAM pico=5630 MiB, energia GPU=2001 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.8536 (classification=0.4796, bbox_regression=0.3740), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.6867 (classification=0.3302, bbox_regression=0.3565), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7703, LOSS_CLASSIFICATION=0.4102, LOSS_BBOX_REGRESSION=0.3601, BOXES=3218.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2649 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2649 MiB, RAM pico=5670 MiB, energia GPU=1996 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.05s, RAM pico=5243 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=21.84 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 15: PRECISION=0.7730, RECALL=0.8791, F1=0.8226, AP_TESE=0.8182, AP_VOC=0.8869, AP50=0.6469, F1_IOU50=0.7034, THRESHOLD=0.5000, PREDICTIONS=348.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8361
[RTN] fl/ckpt > sem melhora: AP atual=0.8869, melhor=0.8925 (rodada 14)
[RTN] fl/srv > rodada 15/30 concluida em 45s; loss_treino=0.7965, F1_val=0.8226, AP_VOC_val=0.8869
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.6462 (classification=0.3093, bbox_regression=0.3369), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7323, LOSS_CLASSIFICATION=0.3584, LOSS_BBOX_REGRESSION=0.3739, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5637 MiB, energia GPU=1361 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.7832 (classification=0.4071, bbox_regression=0.3761), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.9080, LOSS_CLASSIFICATION=0.5260, LOSS_BBOX_REGRESSION=0.3820, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 16 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5645 MiB, energia GPU=1245 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=0.8457 (classification=0.4744, bbox_regression=0.3713), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8998 (classification=0.5148, bbox_regression=0.3851), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8835, LOSS_CLASSIFICATION=0.4905, LOSS_BBOX_REGRESSION=0.3930, BOXES=5754.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 16 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2639 MiB, RAM pico=5598 MiB, energia GPU=2207 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=0.6034 (classification=0.2692, bbox_regression=0.3341), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.6264 (classification=0.2721, bbox_regression=0.3543), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.6674, LOSS_CLASSIFICATION=0.3428, LOSS_BBOX_REGRESSION=0.3246, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 16 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2524 MiB, RAM pico=5643 MiB, energia GPU=1993 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.9715 (classification=0.5783, bbox_regression=0.3932), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.6606 (classification=0.3190, bbox_regression=0.3416), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7413, LOSS_CLASSIFICATION=0.3769, LOSS_BBOX_REGRESSION=0.3643, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2646 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2646 MiB, RAM pico=5651 MiB, energia GPU=2066 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.04s, RAM pico=5243 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=23.30 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 16: PRECISION=0.7762, RECALL=0.8725, F1=0.8215, AP_TESE=0.8192, AP_VOC=0.8920, AP50=0.6487, F1_IOU50=0.6862, THRESHOLD=0.5000, PREDICTIONS=344.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8387
[RTN] fl/ckpt > sem melhora: AP atual=0.8920, melhor=0.8925 (rodada 14)
[RTN] fl/srv > rodada 16/30 concluida em 46s; loss_treino=0.7810, F1_val=0.8215, AP_VOC_val=0.8920
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.6600 (classification=0.3092, bbox_regression=0.3509), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7328, LOSS_CLASSIFICATION=0.3616, LOSS_BBOX_REGRESSION=0.3712, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 17 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5669 MiB, energia GPU=1417 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=0.9218 (classification=0.5334, bbox_regression=0.3884), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8971, LOSS_CLASSIFICATION=0.5181, LOSS_BBOX_REGRESSION=0.3790, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 17 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5668 MiB, energia GPU=1273 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.8517 (classification=0.4775, bbox_regression=0.3742), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=0.7214 (classification=0.3764, bbox_regression=0.3450), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8696, LOSS_CLASSIFICATION=0.4802, LOSS_BBOX_REGRESSION=0.3894, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 17 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5652 MiB, energia GPU=2155 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.4583 (classification=0.1855, bbox_regression=0.2728), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=0.7788 (classification=0.4298, bbox_regression=0.3490), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.6964, LOSS_CLASSIFICATION=0.3685, LOSS_BBOX_REGRESSION=0.3279, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 17 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5630 MiB, energia GPU=2074 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.6327 (classification=0.2996, bbox_regression=0.3331), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.7550 (classification=0.3925, bbox_regression=0.3624), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8276, LOSS_CLASSIFICATION=0.4691, LOSS_BBOX_REGRESSION=0.3585, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 17 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2651 MiB, RAM pico=5666 MiB, energia GPU=2031 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.04s, RAM pico=5243 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=24.76 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 17: PRECISION=0.7982, RECALL=0.8660, F1=0.8307, AP_TESE=0.8094, AP_VOC=0.8894, AP50=0.6446, F1_IOU50=0.6959, THRESHOLD=0.5000, PREDICTIONS=332.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8412
[RTN] fl/ckpt > sem melhora: AP atual=0.8894, melhor=0.8925 (rodada 14)
[RTN] fl/srv > rodada 17/30 concluida em 46s; loss_treino=0.8022, F1_val=0.8307, AP_VOC_val=0.8894
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.7807 (classification=0.3824, bbox_regression=0.3983), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7328, LOSS_CLASSIFICATION=0.3617, LOSS_BBOX_REGRESSION=0.3710, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 18 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5673 MiB, energia GPU=1414 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=0.8658 (classification=0.4975, bbox_regression=0.3683), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8841, LOSS_CLASSIFICATION=0.5082, LOSS_BBOX_REGRESSION=0.3759, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 18 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2593 MiB, RAM pico=5656 MiB, energia GPU=1263 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.8323 (classification=0.4384, bbox_regression=0.3939), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.8104 (classification=0.3991, bbox_regression=0.4113), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8674, LOSS_CLASSIFICATION=0.4759, LOSS_BBOX_REGRESSION=0.3916, BOXES=5826.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 18 cliente 2: treino=11.2s (11.2s/epoca), VRAM pico=2635 MiB, RAM pico=5659 MiB, energia GPU=2262 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.6615 (classification=0.3380, bbox_regression=0.3235), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.6417 (classification=0.3104, bbox_regression=0.3313), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.6833, LOSS_CLASSIFICATION=0.3504, LOSS_BBOX_REGRESSION=0.3329, BOXES=875.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 18 cliente 3: treino=10.3s (10.3s/epoca), VRAM pico=2524 MiB, RAM pico=5631 MiB, energia GPU=2090 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=6.3022 (classification=6.0387, bbox_regression=0.2635), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.6216 (classification=0.2874, bbox_regression=0.3342), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7857, LOSS_CLASSIFICATION=0.4303, LOSS_BBOX_REGRESSION=0.3553, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2648 MiB, RAM pico=5628 MiB, energia GPU=2006 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.05s, RAM pico=5246 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=26.21 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 18: PRECISION=0.7727, RECALL=0.8889, F1=0.8267, AP_TESE=0.8301, AP_VOC=0.8930, AP50=0.6486, F1_IOU50=0.6869, THRESHOLD=0.5000, PREDICTIONS=352.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8412
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8925 -> 0.8930 na rodada 18; limiar escolhido=0.60
[RTN] fl/srv > rodada 18/30 concluida em 47s; loss_treino=0.7874, F1_val=0.8267, AP_VOC_val=0.8930
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.6740 (classification=0.3198, bbox_regression=0.3542), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7281, LOSS_CLASSIFICATION=0.3590, LOSS_BBOX_REGRESSION=0.3690, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5684 MiB, energia GPU=1414 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=1.0865 (classification=0.6634, bbox_regression=0.4230), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8576, LOSS_CLASSIFICATION=0.4839, LOSS_BBOX_REGRESSION=0.3737, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2594 MiB
[RTN] tracker > rodada 19 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2594 MiB, RAM pico=5650 MiB, energia GPU=1316 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=0.7048 (classification=0.3320, bbox_regression=0.3728), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.9256 (classification=0.5252, bbox_regression=0.4005), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8561, LOSS_CLASSIFICATION=0.4713, LOSS_BBOX_REGRESSION=0.3848, BOXES=5770.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 19 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2639 MiB, RAM pico=5655 MiB, energia GPU=2155 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=1.0631 (classification=0.6685, bbox_regression=0.3946), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.7799 (classification=0.3686, bbox_regression=0.4113), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7040, LOSS_CLASSIFICATION=0.3806, LOSS_BBOX_REGRESSION=0.3234, BOXES=846.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 19 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5633 MiB, energia GPU=2046 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.6148 (classification=0.2619, bbox_regression=0.3529), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.8382 (classification=0.4745, bbox_regression=0.3636), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7256, LOSS_CLASSIFICATION=0.3730, LOSS_BBOX_REGRESSION=0.3526, BOXES=3197.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 19 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2645 MiB, RAM pico=5619 MiB, energia GPU=2030 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.05s, RAM pico=5246 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=27.67 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=46, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=52, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 19: PRECISION=0.7439, RECALL=0.9020, F1=0.8154, AP_TESE=0.8329, AP_VOC=0.8932, AP50=0.6645, F1_IOU50=0.6883, THRESHOLD=0.5000, PREDICTIONS=371.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8303
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8930 -> 0.8932 na rodada 19; limiar escolhido=0.65
[RTN] fl/srv > rodada 19/30 concluida em 47s; loss_treino=0.7717, F1_val=0.8154, AP_VOC_val=0.8932
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.7373 (classification=0.3780, bbox_regression=0.3593), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7271, LOSS_CLASSIFICATION=0.3581, LOSS_BBOX_REGRESSION=0.3691, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2548 MiB, RAM pico=5663 MiB, energia GPU=1410 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.9176 (classification=0.5346, bbox_regression=0.3830), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8774, LOSS_CLASSIFICATION=0.5058, LOSS_BBOX_REGRESSION=0.3716, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5649 MiB, energia GPU=1309 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.8259 (classification=0.4466, bbox_regression=0.3793), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.8092 (classification=0.4585, bbox_regression=0.3507), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.9168, LOSS_CLASSIFICATION=0.5387, LOSS_BBOX_REGRESSION=0.3782, BOXES=5760.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 20 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2637 MiB, RAM pico=5676 MiB, energia GPU=2148 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.6030 (classification=0.2796, bbox_regression=0.3234), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.6565 (classification=0.3102, bbox_regression=0.3462), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.6806, LOSS_CLASSIFICATION=0.3564, LOSS_BBOX_REGRESSION=0.3241, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 20 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2522 MiB, RAM pico=5588 MiB, energia GPU=2086 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.6797 (classification=0.3133, bbox_regression=0.3664), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.7106 (classification=0.3539, bbox_regression=0.3567), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.6904, LOSS_CLASSIFICATION=0.3414, LOSS_BBOX_REGRESSION=0.3489, BOXES=3236.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2653 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2653 MiB, RAM pico=5616 MiB, energia GPU=1981 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.05s, RAM pico=5246 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=29.12 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=53, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 20: PRECISION=0.7367, RECALL=0.9052, F1=0.8123, AP_TESE=0.8443, AP_VOC=0.8986, AP50=0.6710, F1_IOU50=0.6891, THRESHOLD=0.5000, PREDICTIONS=376.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8360
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8932 -> 0.8986 na rodada 20; limiar escolhido=0.60
[RTN] fl/srv > rodada 20/30 concluida em 46s; loss_treino=0.7762, F1_val=0.8123, AP_VOC_val=0.8986
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.7452 (classification=0.3688, bbox_regression=0.3764), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7204, LOSS_CLASSIFICATION=0.3538, LOSS_BBOX_REGRESSION=0.3666, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5671 MiB, energia GPU=1375 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=0.8858 (classification=0.5170, bbox_regression=0.3688), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8644, LOSS_CLASSIFICATION=0.4930, LOSS_BBOX_REGRESSION=0.3714, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 21 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2588 MiB, RAM pico=5648 MiB, energia GPU=1283 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.7213 (classification=0.3485, bbox_regression=0.3728), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=0.8394 (classification=0.4497, bbox_regression=0.3898), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8304, LOSS_CLASSIFICATION=0.4493, LOSS_BBOX_REGRESSION=0.3811, BOXES=5823.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 21 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2640 MiB, RAM pico=5683 MiB, energia GPU=2160 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.5435 (classification=0.2160, bbox_regression=0.3275), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=0.7635 (classification=0.3959, bbox_regression=0.3676), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8092, LOSS_CLASSIFICATION=0.4943, LOSS_BBOX_REGRESSION=0.3148, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 21 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2521 MiB, RAM pico=5575 MiB, energia GPU=2080 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.6467 (classification=0.2884, bbox_regression=0.3584), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=2.1356 (classification=1.8625, bbox_regression=0.2730), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7536, LOSS_CLASSIFICATION=0.4113, LOSS_BBOX_REGRESSION=0.3423, BOXES=3249.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2641 MiB, RAM pico=5632 MiB, energia GPU=2018 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.04s, RAM pico=5251 MiB (+2; modelos em memoria=972 MiB), comunicacao acumulada=30.58 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 21: PRECISION=0.7597, RECALL=0.8987, F1=0.8234, AP_TESE=0.8385, AP_VOC=0.8998, AP50=0.6590, F1_IOU50=0.6916, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8419
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8986 -> 0.8998 na rodada 21; limiar escolhido=0.60
[RTN] fl/srv > rodada 21/30 concluida em 46s; loss_treino=0.7962, F1_val=0.8234, AP_VOC_val=0.8998
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.7582 (classification=0.3832, bbox_regression=0.3751), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7240, LOSS_CLASSIFICATION=0.3572, LOSS_BBOX_REGRESSION=0.3669, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 22 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5660 MiB, energia GPU=1399 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.8553 (classification=0.4779, bbox_regression=0.3774), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8680, LOSS_CLASSIFICATION=0.4958, LOSS_BBOX_REGRESSION=0.3723, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2594 MiB
[RTN] tracker > rodada 22 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2594 MiB, RAM pico=5659 MiB, energia GPU=1287 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.9020 (classification=0.5098, bbox_regression=0.3922), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.9024 (classification=0.4983, bbox_regression=0.4040), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8418, LOSS_CLASSIFICATION=0.4612, LOSS_BBOX_REGRESSION=0.3806, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2636 MiB
[RTN] tracker > rodada 22 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2636 MiB, RAM pico=5606 MiB, energia GPU=2200 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.6564 (classification=0.3195, bbox_regression=0.3369), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=0.5131 (classification=0.2051, bbox_regression=0.3080), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6691, LOSS_CLASSIFICATION=0.3583, LOSS_BBOX_REGRESSION=0.3107, BOXES=824.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2528 MiB
[RTN] tracker > rodada 22 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2528 MiB, RAM pico=5601 MiB, energia GPU=2060 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.8937 (classification=0.4970, bbox_regression=0.3967), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=1.1966 (classification=0.9385, bbox_regression=0.2581), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7151, LOSS_CLASSIFICATION=0.3628, LOSS_BBOX_REGRESSION=0.3523, BOXES=3191.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2647 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2647 MiB, RAM pico=5613 MiB, energia GPU=1970 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.04s, RAM pico=5250 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=32.04 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 22: PRECISION=0.7705, RECALL=0.8889, F1=0.8255, AP_TESE=0.8305, AP_VOC=0.8985, AP50=0.6705, F1_IOU50=0.6950, THRESHOLD=0.5000, PREDICTIONS=353.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8440
[RTN] fl/ckpt > sem melhora: AP atual=0.8985, melhor=0.8998 (rodada 21)
[RTN] fl/srv > rodada 22/30 concluida em 47s; loss_treino=0.7583, F1_val=0.8255, AP_VOC_val=0.8985
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.9237 (classification=0.5404, bbox_regression=0.3832), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7240, LOSS_CLASSIFICATION=0.3594, LOSS_BBOX_REGRESSION=0.3646, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2549 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5686 MiB, energia GPU=1355 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.7487 (classification=0.3920, bbox_regression=0.3567), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8506, LOSS_CLASSIFICATION=0.4812, LOSS_BBOX_REGRESSION=0.3694, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 23 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5652 MiB, energia GPU=1285 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.7394 (classification=0.3703, bbox_regression=0.3691), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.8052 (classification=0.4175, bbox_regression=0.3877), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8483, LOSS_CLASSIFICATION=0.4708, LOSS_BBOX_REGRESSION=0.3776, BOXES=5777.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 23 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2635 MiB, RAM pico=5680 MiB, energia GPU=2152 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.5475 (classification=0.2557, bbox_regression=0.2918), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.6287 (classification=0.3012, bbox_regression=0.3275), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6536, LOSS_CLASSIFICATION=0.3357, LOSS_BBOX_REGRESSION=0.3179, BOXES=832.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 23 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2522 MiB, RAM pico=5652 MiB, energia GPU=2034 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.7068 (classification=0.3710, bbox_regression=0.3358), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.6277 (classification=0.2988, bbox_regression=0.3289), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7145, LOSS_CLASSIFICATION=0.3623, LOSS_BBOX_REGRESSION=0.3522, BOXES=3212.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2652 MiB, RAM pico=5613 MiB, energia GPU=1944 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.04s, RAM pico=5258 MiB (+10; modelos em memoria=972 MiB), comunicacao acumulada=33.49 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 23: PRECISION=0.7624, RECALL=0.9020, F1=0.8263, AP_TESE=0.8374, AP_VOC=0.8959, AP50=0.6574, F1_IOU50=0.7006, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8418
[RTN] fl/ckpt > sem melhora: AP atual=0.8959, melhor=0.8998 (rodada 21)
[RTN] fl/srv > rodada 23/30 concluida em 45s; loss_treino=0.7538, F1_val=0.8263, AP_VOC_val=0.8959
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.6273 (classification=0.2819, bbox_regression=0.3454), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7209, LOSS_CLASSIFICATION=0.3559, LOSS_BBOX_REGRESSION=0.3649, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.9s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5691 MiB, energia GPU=1412 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.7932 (classification=0.4252, bbox_regression=0.3679), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8645, LOSS_CLASSIFICATION=0.4930, LOSS_BBOX_REGRESSION=0.3716, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 24 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2588 MiB, RAM pico=5679 MiB, energia GPU=1244 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.7714 (classification=0.3977, bbox_regression=0.3737), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=1.2331 (classification=0.8227, bbox_regression=0.4104), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8390, LOSS_CLASSIFICATION=0.4568, LOSS_BBOX_REGRESSION=0.3822, BOXES=5767.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 24 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2636 MiB, RAM pico=5677 MiB, energia GPU=2168 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=0.6655 (classification=0.2975, bbox_regression=0.3680), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.4699 (classification=0.1872, bbox_regression=0.2827), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6779, LOSS_CLASSIFICATION=0.3532, LOSS_BBOX_REGRESSION=0.3247, BOXES=864.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2529 MiB
[RTN] tracker > rodada 24 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2529 MiB, RAM pico=5655 MiB, energia GPU=2096 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.7840 (classification=0.4044, bbox_regression=0.3796), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.8905 (classification=0.4816, bbox_regression=0.4089), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6926, LOSS_CLASSIFICATION=0.3414, LOSS_BBOX_REGRESSION=0.3512, BOXES=3249.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2648 MiB, RAM pico=5628 MiB, energia GPU=1942 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.04s, RAM pico=5257 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=34.95 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=52, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 24: PRECISION=0.7412, RECALL=0.8987, F1=0.8124, AP_TESE=0.8370, AP_VOC=0.8998, AP50=0.6755, F1_IOU50=0.6883, THRESHOLD=0.5000, PREDICTIONS=371.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8403
[RTN] fl/ckpt > sem melhora: AP atual=0.8998, melhor=0.8998 (rodada 21)
[RTN] fl/srv > rodada 24/30 concluida em 45s; loss_treino=0.7537, F1_val=0.8124, AP_VOC_val=0.8998
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.6831 (classification=0.3198, bbox_regression=0.3633), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7230, LOSS_CLASSIFICATION=0.3566, LOSS_BBOX_REGRESSION=0.3664, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2550 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2550 MiB, RAM pico=5710 MiB, energia GPU=1337 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7303 (classification=0.3908, bbox_regression=0.3395), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8815, LOSS_CLASSIFICATION=0.5074, LOSS_BBOX_REGRESSION=0.3741, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2592 MiB
[RTN] tracker > rodada 25 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2592 MiB, RAM pico=5666 MiB, energia GPU=1277 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.6428 (classification=0.3121, bbox_regression=0.3307), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8427 (classification=0.4571, bbox_regression=0.3855), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8333, LOSS_CLASSIFICATION=0.4517, LOSS_BBOX_REGRESSION=0.3817, BOXES=5742.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 25 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2640 MiB, RAM pico=5677 MiB, energia GPU=2150 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.5020 (classification=0.1678, bbox_regression=0.3342), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.6764 (classification=0.3435, bbox_regression=0.3329), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6400, LOSS_CLASSIFICATION=0.3246, LOSS_BBOX_REGRESSION=0.3154, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2529 MiB
[RTN] tracker > rodada 25 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2529 MiB, RAM pico=5638 MiB, energia GPU=2035 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.7350 (classification=0.3821, bbox_regression=0.3529), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.6104 (classification=0.2490, bbox_regression=0.3614), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7747, LOSS_CLASSIFICATION=0.4230, LOSS_BBOX_REGRESSION=0.3517, BOXES=3225.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2652 MiB, RAM pico=5645 MiB, energia GPU=1940 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.04s, RAM pico=5257 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=36.41 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 25: PRECISION=0.7604, RECALL=0.8922, F1=0.8211, AP_TESE=0.8343, AP_VOC=0.9010, AP50=0.6502, F1_IOU50=0.6857, THRESHOLD=0.5000, PREDICTIONS=359.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8404
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8998 -> 0.9010 na rodada 25; limiar escolhido=0.60
[RTN] fl/srv > rodada 25/30 concluida em 44s; loss_treino=0.7643, F1_val=0.8211, AP_VOC_val=0.9010
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.6887 (classification=0.3504, bbox_regression=0.3383), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7241, LOSS_CLASSIFICATION=0.3596, LOSS_BBOX_REGRESSION=0.3645, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2547 MiB
[RTN] tracker > rodada 26 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2547 MiB, RAM pico=5688 MiB, energia GPU=1380 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.7541 (classification=0.4067, bbox_regression=0.3473), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8686, LOSS_CLASSIFICATION=0.4962, LOSS_BBOX_REGRESSION=0.3724, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 26 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2588 MiB, RAM pico=5687 MiB, energia GPU=1296 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.7956 (classification=0.4258, bbox_regression=0.3698), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.8177 (classification=0.4208, bbox_regression=0.3969), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8500, LOSS_CLASSIFICATION=0.4762, LOSS_BBOX_REGRESSION=0.3738, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 26 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2635 MiB, RAM pico=5683 MiB, energia GPU=2150 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.8243 (classification=0.4010, bbox_regression=0.4233), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.5218 (classification=0.2178, bbox_regression=0.3039), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6721, LOSS_CLASSIFICATION=0.3456, LOSS_BBOX_REGRESSION=0.3265, BOXES=869.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 26 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2525 MiB, RAM pico=5659 MiB, energia GPU=2093 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.6724 (classification=0.3372, bbox_regression=0.3352), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.7306 (classification=0.3346, bbox_regression=0.3960), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6670, LOSS_CLASSIFICATION=0.3268, LOSS_BBOX_REGRESSION=0.3402, BOXES=3242.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 26 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2645 MiB, RAM pico=5600 MiB, energia GPU=2026 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.04s, RAM pico=5257 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=37.86 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 26: PRECISION=0.7583, RECALL=0.8922, F1=0.8198, AP_TESE=0.8344, AP_VOC=0.8993, AP50=0.6574, F1_IOU50=0.6877, THRESHOLD=0.5000, PREDICTIONS=360.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8336
[RTN] fl/ckpt > sem melhora: AP atual=0.8993, melhor=0.9010 (rodada 25)
[RTN] fl/srv > rodada 26/30 concluida em 46s; loss_treino=0.7505, F1_val=0.8198, AP_VOC_val=0.8993
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6956 (classification=0.3372, bbox_regression=0.3584), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7263, LOSS_CLASSIFICATION=0.3611, LOSS_BBOX_REGRESSION=0.3652, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5681 MiB, energia GPU=1353 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8105 (classification=0.4505, bbox_regression=0.3600), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8772, LOSS_CLASSIFICATION=0.5055, LOSS_BBOX_REGRESSION=0.3717, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 27 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2590 MiB, RAM pico=5684 MiB, energia GPU=1226 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.8099 (classification=0.4138, bbox_regression=0.3961), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=1.0282 (classification=0.6987, bbox_regression=0.3294), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8290, LOSS_CLASSIFICATION=0.4517, LOSS_BBOX_REGRESSION=0.3773, BOXES=5757.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 27 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2639 MiB, RAM pico=5691 MiB, energia GPU=2143 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.5888 (classification=0.2825, bbox_regression=0.3063), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.6573 (classification=0.3216, bbox_regression=0.3356), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6660, LOSS_CLASSIFICATION=0.3578, LOSS_BBOX_REGRESSION=0.3081, BOXES=828.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2527 MiB
[RTN] tracker > rodada 27 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2527 MiB, RAM pico=5667 MiB, energia GPU=2064 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.6508 (classification=0.3000, bbox_regression=0.3508), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.6600 (classification=0.3065, bbox_regression=0.3535), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7733, LOSS_CLASSIFICATION=0.4264, LOSS_BBOX_REGRESSION=0.3469, BOXES=3235.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 27 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2645 MiB, RAM pico=5603 MiB, energia GPU=2004 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.04s, RAM pico=5254 MiB (+2; modelos em memoria=972 MiB), comunicacao acumulada=39.32 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=17, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 27: PRECISION=0.7590, RECALL=0.8954, F1=0.8216, AP_TESE=0.8325, AP_VOC=0.8967, AP50=0.6723, F1_IOU50=0.6957, THRESHOLD=0.5000, PREDICTIONS=361.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8357
[RTN] fl/ckpt > sem melhora: AP atual=0.8967, melhor=0.9010 (rodada 25)
[RTN] fl/srv > rodada 27/30 concluida em 45s; loss_treino=0.7689, F1_val=0.8216, AP_VOC_val=0.8967
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.6635 (classification=0.3231, bbox_regression=0.3404), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7190, LOSS_CLASSIFICATION=0.3536, LOSS_BBOX_REGRESSION=0.3654, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5707 MiB, energia GPU=1373 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=1.1507 (classification=0.7525, bbox_regression=0.3982), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8799, LOSS_CLASSIFICATION=0.5073, LOSS_BBOX_REGRESSION=0.3726, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 28 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5691 MiB, energia GPU=1223 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.8346 (classification=0.4340, bbox_regression=0.4006), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.7591 (classification=0.3898, bbox_regression=0.3693), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8255, LOSS_CLASSIFICATION=0.4438, LOSS_BBOX_REGRESSION=0.3817, BOXES=5799.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 28 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2639 MiB, RAM pico=5686 MiB, energia GPU=2209 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.5696 (classification=0.2453, bbox_regression=0.3243), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.7011 (classification=0.3406, bbox_regression=0.3605), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7209, LOSS_CLASSIFICATION=0.3983, LOSS_BBOX_REGRESSION=0.3226, BOXES=837.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2527 MiB
[RTN] tracker > rodada 28 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2527 MiB, RAM pico=5645 MiB, energia GPU=2116 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=4.2800 (classification=4.0562, bbox_regression=0.2238), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.6650 (classification=0.3196, bbox_regression=0.3454), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7926, LOSS_CLASSIFICATION=0.4445, LOSS_BBOX_REGRESSION=0.3481, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2645 MiB, RAM pico=5605 MiB, energia GPU=1976 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.04s, RAM pico=5256 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=40.77 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=17, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 28: PRECISION=0.7626, RECALL=0.8922, F1=0.8223, AP_TESE=0.8315, AP_VOC=0.8974, AP50=0.6490, F1_IOU50=0.6837, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8370
[RTN] fl/ckpt > sem melhora: AP atual=0.8974, melhor=0.9010 (rodada 25)
[RTN] fl/srv > rodada 28/30 concluida em 46s; loss_treino=0.7847, F1_val=0.8223, AP_VOC_val=0.8974
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.6368 (classification=0.3054, bbox_regression=0.3314), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7322, LOSS_CLASSIFICATION=0.3666, LOSS_BBOX_REGRESSION=0.3656, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 29 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5702 MiB, energia GPU=1353 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=0.8375 (classification=0.4722, bbox_regression=0.3653), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8897, LOSS_CLASSIFICATION=0.5147, LOSS_BBOX_REGRESSION=0.3750, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2594 MiB
[RTN] tracker > rodada 29 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2594 MiB, RAM pico=5699 MiB, energia GPU=1235 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.6932 (classification=0.3449, bbox_regression=0.3483), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.8623 (classification=0.4679, bbox_regression=0.3944), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8204, LOSS_CLASSIFICATION=0.4445, LOSS_BBOX_REGRESSION=0.3759, BOXES=5777.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 29 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2637 MiB, RAM pico=5685 MiB, energia GPU=2152 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=1.1040 (classification=0.8330, bbox_regression=0.2710), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.4574 (classification=0.2460, bbox_regression=0.2114), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7126, LOSS_CLASSIFICATION=0.3924, LOSS_BBOX_REGRESSION=0.3202, BOXES=830.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 29 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2524 MiB, RAM pico=5647 MiB, energia GPU=2083 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.7269 (classification=0.3480, bbox_regression=0.3788), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.5618 (classification=0.2497, bbox_regression=0.3122), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6814, LOSS_CLASSIFICATION=0.3288, LOSS_BBOX_REGRESSION=0.3527, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2649 MiB
[RTN] tracker > rodada 29 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2649 MiB, RAM pico=5674 MiB, energia GPU=2023 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.04s, RAM pico=5259 MiB (+2; modelos em memoria=972 MiB), comunicacao acumulada=42.23 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 29: PRECISION=0.7655, RECALL=0.8856, F1=0.8212, AP_TESE=0.8290, AP_VOC=0.9001, AP50=0.6488, F1_IOU50=0.6848, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8409
[RTN] fl/ckpt > sem melhora: AP atual=0.9001, melhor=0.9010 (rodada 25)
[RTN] fl/srv > rodada 29/30 concluida em 46s; loss_treino=0.7600, F1_val=0.8212, AP_VOC_val=0.9001
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.7084 (classification=0.3440, bbox_regression=0.3644), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7264, LOSS_CLASSIFICATION=0.3608, LOSS_BBOX_REGRESSION=0.3655, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 30 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2548 MiB, RAM pico=5693 MiB, energia GPU=1408 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=1.0423 (classification=0.6323, bbox_regression=0.4100), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8799, LOSS_CLASSIFICATION=0.5049, LOSS_BBOX_REGRESSION=0.3749, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 30 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5672 MiB, energia GPU=1208 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.7416 (classification=0.3655, bbox_regression=0.3762), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.6203 (classification=0.2830, bbox_regression=0.3373), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8387, LOSS_CLASSIFICATION=0.4572, LOSS_BBOX_REGRESSION=0.3815, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 30 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2636 MiB, RAM pico=5702 MiB, energia GPU=2264 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.5000 (classification=0.2162, bbox_regression=0.2838), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.5850 (classification=0.2698, bbox_regression=0.3151), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6266, LOSS_CLASSIFICATION=0.3056, LOSS_BBOX_REGRESSION=0.3210, BOXES=822.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 30 cliente 3: treino=10.0s (9.9s/epoca), VRAM pico=2522 MiB, RAM pico=5654 MiB, energia GPU=2079 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.7860 (classification=0.4294, bbox_regression=0.3566), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.7806 (classification=0.4039, bbox_regression=0.3768), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6621, LOSS_CLASSIFICATION=0.3143, LOSS_BBOX_REGRESSION=0.3479, BOXES=3242.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2646 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2646 MiB, RAM pico=5627 MiB, energia GPU=1975 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.04s, RAM pico=5258 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=43.69 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 30: PRECISION=0.7632, RECALL=0.8954, F1=0.8241, AP_TESE=0.8341, AP_VOC=0.8992, AP50=0.6724, F1_IOU50=0.6977, THRESHOLD=0.5000, PREDICTIONS=359.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8354
[RTN] fl/ckpt > sem melhora: AP atual=0.8992, melhor=0.9010 (rodada 25)
[RTN] fl/srv > rodada 30/30 concluida em 46s; loss_treino=0.7376, F1_val=0.8241, AP_VOC_val=0.8992
[RTN] OK: treino federado (fedavg) | 1385.0s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 25 com limiar 0.60
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=45, acertos(IoU 0.1)=33
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=23, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=49, acertos(IoU 0.1)=37
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=26, acertos(IoU 0.1)=18
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=28
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=17, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=26, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=56, acertos(IoU 0.1)=40
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=11, acertos(IoU 0.1)=11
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
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=14, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=27, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=25, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=24, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8336, RECALL=0.9055, F1=0.8681, AP_TESE=0.8636, AP_VOC=0.9263, AP50=0.6911, F1_IOU50=0.7385, THRESHOLD=0.5000, PREDICTIONS=667.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.60 (escolhido na validacao): PRECISION=0.8827, RECALL=0.8208, F1=0.8506, AP_TESE=0.7919, AP_VOC=0.9263, AP50=0.6911, F1_IOU50=0.7207, THRESHOLD=0.6000, PREDICTIONS=571.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.029s +- 0.003s, RAM +0 MiB (modelos em memoria=972 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.063s +- 0.005s, RAM +122 MiB (modelos em memoria=1667 MiB)
[RTN] OK: escalabilidade da agregacao | 0.9s
[codecarbon WARNING @ 10:09:49] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.69 GB (download 21.84 + upload 21.84) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.6 s |
[RTN] tracker > | tempo medio por epoca local | 8.6 s |
[RTN] tracker > | pico de VRAM num cliente | 2653 MiB |
[RTN] tracker > | pico de RAM (processo) | 5710 MiB |
[RTN] tracker > | energia da GPU nos clientes | 74.1 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.04 s |
[RTN] tracker > | pico de RAM na agregacao | +138 MiB medidos; 972 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.029, 10: 0.063 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 45: ok em 0.39 h
[RTN] sementes > ===== semente 46 (5/5) =====
[RTN] rtn/run > experimento federado: retinanet-fedavg
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fedavg-3/input codigo=/nfs/tmp/bernardozschaber/fedavg-3/input output=/output/seed_46
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fedavg', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_46', 'RETINA_SEED': '46', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=46, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 59 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fedavg-3/input/Dataset/Annotation.csv (113694 bytes)
[RTN] rtn/dados > csv interpretado: 3145 linhas; colunas=['filename', 'xmin', 'ymin', 'xmax', 'ymax', 'label']
[RTN] rtn/dados > rotulos presentes: {'bacillus': 2941, 'cluster': 204}; o detector e de uma classe, entao todos contam como objeto positivo
[RTN] rtn/dados > anotacoes validas: 3145 caixas em 200 imagens; duplicatas removidas=0
[RTN] rtn/dados > tamanho das caixas (px originais, sqrt(area)): p10=51.4, mediana=72.3, p90=116.5; largura mediana=71.0, altura mediana=78.0
[RTN] rtn/dados > escala das imagens: 0.5533 (automatica (bacilo mediano -> 40 px)); bacilo mediano passa a ter ~40.0 px
[RTN] OK: ler o Annotation.csv | 0.0s
[RTN] INICIO: validar e carregar as imagens anotadas
[RTN] rtn/dados > imagem excluida por configuracao: S4F18.jpg
[RTN] rtn/dados > conferindo a leitura de 199 imagens anotadas
[RTN] rtn/dados > tamanho original das imagens: largura 794-2560, altura 797-2557
[RTN] rtn/dados > validacao das imagens concluida: legiveis=199, ignoradas=0; cache em RAM=589 MiB (199 imagens)
[RTN] OK: validar e carregar as imagens anotadas | 6.0s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.1s
[RTN] OK: construcao do Dataset | 6.1s
[RTN] INICIO: montar servidor e clientes
[RTN] rtn/modelo > iniciando a construcao do retinanet R50-FPN v2
[RTN] rtn/modelo > backbone pre-treinado COCO: True
[RTN] INICIO: carregar o detector e o backbone ResNet-50
[RTN] OK: carregar o detector e o backbone ResNet-50 | 0.4s
[RTN] INICIO: ajustar ancoras e cabeca de classificacao
[RTN] OK: ajustar ancoras e cabeca de classificacao | 0.0s
[RTN] rtn/modelo > ancoras: ((16, 20, 25), (32, 40, 51), (64, 81, 102), (128, 161, 203), (256, 323, 406)); classes=2 (inclui o fundo); camadas treinaveis do backbone=5
[RTN] rtn/modelo > entrada fixa em 640x640; score_thresh=0.05, nms_thresh=0.3, detections_per_img=300
[RTN] rtn/modelo > parametros: total=36,352,630, treinaveis=36,352,630
[RTN] rtn/modelo > construcao concluida
[RTN] rtn/exp > experimento centralizado criado
[RTN] rtn/exp > dispositivo selecionado: cuda
[RTN] rtn/exp > gpu: NVIDIA H200 MIG 1g.18gb; CUDA=12.6
[RTN] rtn/exp > treinamento: epochs=30, lr=0.0019415041246955004, momentum=0.9481744067950815, weight_decay=0.0003462732784236152, warmup=300 passos + cosseno, grad_clip=5.0
[RTN] rtn/exp > avaliacao (protocolo da tese): IoU=0.1, limiar de score=0.5, NMS entre ladrilhos=0.25
[RTN] rtn/exp > checkpoint: /output/seed_46/retinanet_bacilos.pt
[RTN] fl/srv > estrategia=fedavg; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.6 MB (362/362 tensores; BatchNorm: 265 tensores, agregados)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.5s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 10:10:02] offline tracker init
[codecarbon WARNING @ 10:10:02] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fedavg-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_46/tracker
[RTN] OK: montar servidor e clientes | 2.9s
[RTN] INICIO: treino federado (fedavg)
[RTN] fl/srv > INICIO: fedavg, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[13, 7, 6, 14]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fedavg-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.4827 (classification=1.8458, bbox_regression=0.6370), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.6677, LOSS_CLASSIFICATION=2.0559, LOSS_BBOX_REGRESSION=0.6118, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2545 MiB
[RTN] tracker > rodada 1 cliente 0: treino=7.4s (7.4s/epoca), VRAM pico=2545 MiB, RAM pico=3456 MiB, energia GPU=1462 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[10, 11, 4, 14]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=2.2474 (classification=1.6660, bbox_regression=0.5814), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.8665, LOSS_CLASSIFICATION=2.2699, LOSS_BBOX_REGRESSION=0.5967, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2588 MiB
[RTN] tracker > rodada 1 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2588 MiB, RAM pico=3351 MiB, energia GPU=1269 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[50, 23, 32, 3]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.2908 (classification=1.7102, bbox_regression=0.5805), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=2.5525 (classification=1.9399, bbox_regression=0.6126), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=4.2315, LOSS_CLASSIFICATION=3.6532, LOSS_BBOX_REGRESSION=0.5783, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2634 MiB
[RTN] tracker > rodada 1 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2634 MiB, RAM pico=3503 MiB, energia GPU=2167 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[1, 6, 1, 5]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=2.7134 (classification=2.1189, bbox_regression=0.5945), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.4234 (classification=1.8428, bbox_regression=0.5806), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.9548, LOSS_CLASSIFICATION=2.3734, LOSS_BBOX_REGRESSION=0.5814, BOXES=853.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2518 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2518 MiB, RAM pico=3742 MiB, energia GPU=2027 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[7, 7, 36, 1]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=3.3294 (classification=2.6941, bbox_regression=0.6353), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=2.2981 (classification=1.6844, bbox_regression=0.6137), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=3.1837, LOSS_CLASSIFICATION=2.5753, LOSS_BBOX_REGRESSION=0.6083, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2647 MiB
[RTN] tracker > rodada 1 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2647 MiB, RAM pico=3862 MiB, energia GPU=1955 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.05s, RAM pico=3889 MiB (+135; modelos em memoria=972 MiB), comunicacao acumulada=1.46 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=7, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] fl/valid > rodada 1: PRECISION=0.5455, RECALL=0.1373, F1=0.2193, AP_TESE=0.0830, AP_VOC=0.2715, AP50=0.0264, F1_IOU50=0.0522, THRESHOLD=0.5000, PREDICTIONS=77.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.3000, F1_BEST_THRESHOLD=0.3248
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.2715 na rodada 1; limiar escolhido=0.30
[RTN] fl/srv > rodada 1/30 concluida em 47s; loss_treino=3.2719, F1_val=0.2193, AP_VOC_val=0.2715
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.4079 (classification=0.8051, bbox_regression=0.6028), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.3852, LOSS_CLASSIFICATION=0.7873, LOSS_BBOX_REGRESSION=0.5978, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=4659 MiB, energia GPU=1354 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.6795 (classification=1.1058, bbox_regression=0.5737), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.7327, LOSS_CLASSIFICATION=1.1485, LOSS_BBOX_REGRESSION=0.5841, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 2 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2593 MiB, RAM pico=4528 MiB, energia GPU=1269 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.7963 (classification=1.2241, bbox_regression=0.5721), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=1.4042 (classification=0.8444, bbox_regression=0.5598), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.7383, LOSS_CLASSIFICATION=1.1687, LOSS_BBOX_REGRESSION=0.5696, BOXES=5778.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=4767 MiB, energia GPU=2240 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=2.6576 (classification=2.0502, bbox_regression=0.6074), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=2.2008 (classification=1.7520, bbox_regression=0.4489), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.7472, LOSS_CLASSIFICATION=2.1924, LOSS_BBOX_REGRESSION=0.5548, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2519 MiB
[RTN] tracker > rodada 2 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2519 MiB, RAM pico=4815 MiB, energia GPU=2054 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=2.3558 (classification=1.7257, bbox_regression=0.6301), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=1.4615 (classification=0.8761, bbox_regression=0.5854), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.3241, LOSS_CLASSIFICATION=1.7430, LOSS_BBOX_REGRESSION=0.5811, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2644 MiB
[RTN] tracker > rodada 2 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2644 MiB, RAM pico=5047 MiB, energia GPU=1892 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.05s, RAM pico=5060 MiB (+136; modelos em memoria=972 MiB), comunicacao acumulada=2.91 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=34, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=23, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=26, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=61, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=10, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=26, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=22, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=34, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=20, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=70, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=26, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=36, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=33, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=71, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=42, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=29, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=92, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] fl/valid > rodada 2: PRECISION=0.3086, RECALL=0.6928, F1=0.4270, AP_TESE=0.4269, AP_VOC=0.5613, AP50=0.1486, F1_IOU50=0.2034, THRESHOLD=0.5000, PREDICTIONS=687.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.8000, F1_BEST_THRESHOLD=0.5448
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.2715 -> 0.5613 na rodada 2; limiar escolhido=0.80
[RTN] fl/srv > rodada 2/30 concluida em 46s; loss_treino=2.0543, F1_val=0.4270, AP_VOC_val=0.5613
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.1655 (classification=0.5879, bbox_regression=0.5776), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1912, LOSS_CLASSIFICATION=0.6207, LOSS_BBOX_REGRESSION=0.5705, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5435 MiB, energia GPU=1367 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.2092 (classification=0.6420, bbox_regression=0.5672), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.3829, LOSS_CLASSIFICATION=0.8175, LOSS_BBOX_REGRESSION=0.5654, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2587 MiB
[RTN] tracker > rodada 3 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2587 MiB, RAM pico=5423 MiB, energia GPU=1285 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=1.4122 (classification=0.8535, bbox_regression=0.5587), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.3809 (classification=0.8370, bbox_regression=0.5439), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.9786, LOSS_CLASSIFICATION=1.4339, LOSS_BBOX_REGRESSION=0.5446, BOXES=5847.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2640 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2640 MiB, RAM pico=5458 MiB, energia GPU=2234 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=1.4798 (classification=0.9083, bbox_regression=0.5714), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=2.0198 (classification=1.4706, bbox_regression=0.5492), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.7666, LOSS_CLASSIFICATION=1.2205, LOSS_BBOX_REGRESSION=0.5461, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2524 MiB
[RTN] tracker > rodada 3 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2524 MiB, RAM pico=5448 MiB, energia GPU=2061 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
/nfs/tmp/bernardozschaber/fedavg-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.3440 (classification=0.7733, bbox_regression=0.5707), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.2335 (classification=0.6739, bbox_regression=0.5596), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4288, LOSS_CLASSIFICATION=0.8687, LOSS_BBOX_REGRESSION=0.5601, BOXES=3233.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 3 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2645 MiB, RAM pico=5404 MiB, energia GPU=1931 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.05s, RAM pico=5308 MiB (+116; modelos em memoria=972 MiB), comunicacao acumulada=4.37 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=18, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=36, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=14, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=15, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=17, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=46, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=10, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=18, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=24, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=32, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=15, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=50, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=17, acertos(IoU 0.1)=15
[RTN] fl/valid > rodada 3: PRECISION=0.5231, RECALL=0.7026, F1=0.5997, AP_TESE=0.5495, AP_VOC=0.6791, AP50=0.2579, F1_IOU50=0.3264, THRESHOLD=0.5000, PREDICTIONS=411.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.6207
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.5613 -> 0.6791 na rodada 3; limiar escolhido=0.65
[RTN] fl/srv > rodada 3/30 concluida em 46s; loss_treino=1.6053, F1_val=0.5997, AP_VOC_val=0.6791
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=1.0978 (classification=0.5743, bbox_regression=0.5235), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0262, LOSS_CLASSIFICATION=0.4914, LOSS_BBOX_REGRESSION=0.5348, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2547 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.6s (6.5s/epoca), VRAM pico=2547 MiB, RAM pico=5704 MiB, energia GPU=1368 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.1244 (classification=0.5756, bbox_regression=0.5488), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.3246, LOSS_CLASSIFICATION=0.7773, LOSS_BBOX_REGRESSION=0.5473, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2591 MiB
[RTN] tracker > rodada 4 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2591 MiB, RAM pico=5657 MiB, energia GPU=1267 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.1974 (classification=0.6583, bbox_regression=0.5391), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.1748 (classification=0.6407, bbox_regression=0.5341), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2804, LOSS_CLASSIFICATION=0.7533, LOSS_BBOX_REGRESSION=0.5271, BOXES=5739.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2644 MiB
[RTN] tracker > rodada 4 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2644 MiB, RAM pico=5591 MiB, energia GPU=2264 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=1.2060 (classification=0.6651, bbox_regression=0.5408), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=1.3231 (classification=0.8153, bbox_regression=0.5078), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.5289, LOSS_CLASSIFICATION=1.0132, LOSS_BBOX_REGRESSION=0.5158, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2521 MiB
[RTN] tracker > rodada 4 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2521 MiB, RAM pico=5607 MiB, energia GPU=2071 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.1366 (classification=0.5490, bbox_regression=0.5876), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=1.4951 (classification=0.9711, bbox_regression=0.5240), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2743, LOSS_CLASSIFICATION=0.7438, LOSS_BBOX_REGRESSION=0.5305, BOXES=3240.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2638 MiB, RAM pico=5631 MiB, energia GPU=1942 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.05s, RAM pico=5324 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=5.82 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=23, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=14, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=39, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=30, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=12, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=26, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=31, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=44, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=7, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=21, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=25, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=40, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=20, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=25, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=53, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=29, acertos(IoU 0.1)=20
[RTN] fl/valid > rodada 4: PRECISION=0.5072, RECALL=0.8072, F1=0.6230, AP_TESE=0.6584, AP_VOC=0.7655, AP50=0.3647, F1_IOU50=0.4187, THRESHOLD=0.5000, PREDICTIONS=487.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.7000, F1_BEST_THRESHOLD=0.7101
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6791 -> 0.7655 na rodada 4; limiar escolhido=0.70
[RTN] fl/srv > rodada 4/30 concluida em 47s; loss_treino=1.3057, F1_val=0.6230, AP_VOC_val=0.7655
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=0.9321 (classification=0.4311, bbox_regression=0.5010), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9724, LOSS_CLASSIFICATION=0.4599, LOSS_BBOX_REGRESSION=0.5124, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2546 MiB
[RTN] tracker > rodada 5 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2546 MiB, RAM pico=5713 MiB, energia GPU=1359 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=1.0494 (classification=0.5390, bbox_regression=0.5104), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.2095, LOSS_CLASSIFICATION=0.6833, LOSS_BBOX_REGRESSION=0.5263, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2592 MiB
[RTN] tracker > rodada 5 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2592 MiB, RAM pico=5677 MiB, energia GPU=1289 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.2374 (classification=0.7287, bbox_regression=0.5087), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.0921 (classification=0.5828, bbox_regression=0.5093), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.2352, LOSS_CLASSIFICATION=0.7264, LOSS_BBOX_REGRESSION=0.5088, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2632 MiB
[RTN] tracker > rodada 5 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2632 MiB, RAM pico=5671 MiB, energia GPU=2191 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=0.8497 (classification=0.3486, bbox_regression=0.5010), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=1.0469 (classification=0.5410, bbox_regression=0.5059), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1006, LOSS_CLASSIFICATION=0.6095, LOSS_BBOX_REGRESSION=0.4911, BOXES=857.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 5 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2521 MiB, RAM pico=5643 MiB, energia GPU=2046 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=1.0920 (classification=0.5672, bbox_regression=0.5248), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=1.0125 (classification=0.5083, bbox_regression=0.5042), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.0862, LOSS_CLASSIFICATION=0.5867, LOSS_BBOX_REGRESSION=0.4995, BOXES=3218.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 5 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2647 MiB, RAM pico=5612 MiB, energia GPU=1910 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.04s, RAM pico=5327 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=7.28 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=26, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=31, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=23, acertos(IoU 0.1)=22
[RTN] fl/valid > rodada 5: PRECISION=0.7554, RECALL=0.7974, F1=0.7758, AP_TESE=0.7159, AP_VOC=0.8279, AP50=0.3367, F1_IOU50=0.5024, THRESHOLD=0.5000, PREDICTIONS=323.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.7776
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7655 -> 0.8279 na rodada 5; limiar escolhido=0.55
[RTN] fl/srv > rodada 5/30 concluida em 45s; loss_treino=1.1268, F1_val=0.7758, AP_VOC_val=0.8279
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=0.8381 (classification=0.3717, bbox_regression=0.4664), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.8972, LOSS_CLASSIFICATION=0.4141, LOSS_BBOX_REGRESSION=0.4831, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2551 MiB
[RTN] tracker > rodada 6 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2551 MiB, RAM pico=5661 MiB, energia GPU=1355 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=1.1551 (classification=0.6598, bbox_regression=0.4953), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.2258, LOSS_CLASSIFICATION=0.7177, LOSS_BBOX_REGRESSION=0.5081, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 6 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2593 MiB, RAM pico=5680 MiB, energia GPU=1261 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=1.0873 (classification=0.6016, bbox_regression=0.4857), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.0480 (classification=0.5546, bbox_regression=0.4934), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1036, LOSS_CLASSIFICATION=0.6122, LOSS_BBOX_REGRESSION=0.4914, BOXES=5754.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2639 MiB, RAM pico=5639 MiB, energia GPU=2258 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=0.9330 (classification=0.4593, bbox_regression=0.4737), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=0.8752 (classification=0.3982, bbox_regression=0.4770), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9346, LOSS_CLASSIFICATION=0.4892, LOSS_BBOX_REGRESSION=0.4454, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 6 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2521 MiB, RAM pico=5663 MiB, energia GPU=2135 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=2.3009 (classification=1.8027, bbox_regression=0.4982), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=0.8883 (classification=0.4349, bbox_regression=0.4535), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0559, LOSS_CLASSIFICATION=0.5724, LOSS_BBOX_REGRESSION=0.4836, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2647 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.9s (9.9s/epoca), VRAM pico=2647 MiB, RAM pico=5580 MiB, energia GPU=2040 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.04s, RAM pico=5333 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=8.74 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=29, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=23, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=26
[RTN] fl/valid > rodada 6: PRECISION=0.7330, RECALL=0.8431, F1=0.7842, AP_TESE=0.7645, AP_VOC=0.8490, AP50=0.4107, F1_IOU50=0.5258, THRESHOLD=0.5000, PREDICTIONS=352.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8006
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8279 -> 0.8490 na rodada 6; limiar escolhido=0.55
[RTN] fl/srv > rodada 6/30 concluida em 47s; loss_treino=1.0384, F1_val=0.7842, AP_VOC_val=0.8490
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.7918 (classification=0.3485, bbox_regression=0.4433), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8502, LOSS_CLASSIFICATION=0.3919, LOSS_BBOX_REGRESSION=0.4583, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2546 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2546 MiB, RAM pico=5693 MiB, energia GPU=1426 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=1.1774 (classification=0.6807, bbox_regression=0.4967), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.1570, LOSS_CLASSIFICATION=0.6700, LOSS_BBOX_REGRESSION=0.4870, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2592 MiB
[RTN] tracker > rodada 7 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2592 MiB, RAM pico=5681 MiB, energia GPU=1267 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=1.0715 (classification=0.6038, bbox_regression=0.4677), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=0.8848 (classification=0.4465, bbox_regression=0.4383), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0417, LOSS_CLASSIFICATION=0.5732, LOSS_BBOX_REGRESSION=0.4685, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2639 MiB
[RTN] tracker > rodada 7 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2639 MiB, RAM pico=5679 MiB, energia GPU=2292 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=0.6696 (classification=0.2526, bbox_regression=0.4170), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=0.7600 (classification=0.3374, bbox_regression=0.4226), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8919, LOSS_CLASSIFICATION=0.4736, LOSS_BBOX_REGRESSION=0.4183, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 7 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2521 MiB, RAM pico=5611 MiB, energia GPU=2047 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=0.8811 (classification=0.4512, bbox_regression=0.4298), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=0.8938 (classification=0.4651, bbox_regression=0.4288), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9411, LOSS_CLASSIFICATION=0.4951, LOSS_BBOX_REGRESSION=0.4460, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2649 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2649 MiB, RAM pico=5616 MiB, energia GPU=1994 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.04s, RAM pico=5334 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=10.19 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 7: PRECISION=0.7357, RECALL=0.8824, F1=0.8024, AP_TESE=0.7895, AP_VOC=0.8539, AP50=0.5079, F1_IOU50=0.6003, THRESHOLD=0.5000, PREDICTIONS=367.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8193
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8490 -> 0.8539 na rodada 7; limiar escolhido=0.55
[RTN] fl/srv > rodada 7/30 concluida em 47s; loss_treino=0.9705, F1_val=0.8024, AP_VOC_val=0.8539
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.8611 (classification=0.3987, bbox_regression=0.4624), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8299, LOSS_CLASSIFICATION=0.3977, LOSS_BBOX_REGRESSION=0.4323, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2550 MiB
[RTN] tracker > rodada 8 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2550 MiB, RAM pico=5720 MiB, energia GPU=1372 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=1.0602 (classification=0.6036, bbox_regression=0.4566), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0634, LOSS_CLASSIFICATION=0.6021, LOSS_BBOX_REGRESSION=0.4612, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2591 MiB
[RTN] tracker > rodada 8 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2591 MiB, RAM pico=5661 MiB, energia GPU=1241 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=0.9553 (classification=0.4926, bbox_regression=0.4627), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=1.2774 (classification=0.8191, bbox_regression=0.4583), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9987, LOSS_CLASSIFICATION=0.5450, LOSS_BBOX_REGRESSION=0.4537, BOXES=5826.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 8 cliente 2: treino=11.2s (11.2s/epoca), VRAM pico=2635 MiB, RAM pico=5657 MiB, energia GPU=2339 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=0.7783 (classification=0.3777, bbox_regression=0.4007), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.9572 (classification=0.5526, bbox_regression=0.4047), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8659, LOSS_CLASSIFICATION=0.4659, LOSS_BBOX_REGRESSION=0.4000, BOXES=875.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 8 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5609 MiB, energia GPU=2086 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=5.1983 (classification=4.8921, bbox_regression=0.3061), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=0.7515 (classification=0.3642, bbox_regression=0.3874), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8999, LOSS_CLASSIFICATION=0.4759, LOSS_BBOX_REGRESSION=0.4240, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2648 MiB
[RTN] tracker > rodada 8 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2648 MiB, RAM pico=5621 MiB, energia GPU=1987 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.04s, RAM pico=5338 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=11.65 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 8: PRECISION=0.7571, RECALL=0.8758, F1=0.8121, AP_TESE=0.7937, AP_VOC=0.8582, AP50=0.5035, F1_IOU50=0.5970, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8127
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8539 -> 0.8582 na rodada 8; limiar escolhido=0.55
[RTN] fl/srv > rodada 8/30 concluida em 47s; loss_treino=0.9285, F1_val=0.8121, AP_VOC_val=0.8582
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.7855 (classification=0.3853, bbox_regression=0.4003), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8100, LOSS_CLASSIFICATION=0.3958, LOSS_BBOX_REGRESSION=0.4141, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2545 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2545 MiB, RAM pico=5678 MiB, energia GPU=1403 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=1.2580 (classification=0.7786, bbox_regression=0.4794), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9862, LOSS_CLASSIFICATION=0.5454, LOSS_BBOX_REGRESSION=0.4408, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2594 MiB
[RTN] tracker > rodada 9 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2594 MiB, RAM pico=5668 MiB, energia GPU=1331 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=0.7921 (classification=0.3615, bbox_regression=0.4307), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=1.1426 (classification=0.6904, bbox_regression=0.4522), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9927, LOSS_CLASSIFICATION=0.5565, LOSS_BBOX_REGRESSION=0.4362, BOXES=5770.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 9 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2638 MiB, RAM pico=5682 MiB, energia GPU=2243 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=1.0963 (classification=0.6432, bbox_regression=0.4530), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=0.9601 (classification=0.5170, bbox_regression=0.4431), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8536, LOSS_CLASSIFICATION=0.4788, LOSS_BBOX_REGRESSION=0.3748, BOXES=846.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 9 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2521 MiB, RAM pico=5643 MiB, energia GPU=1794 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=0.7804 (classification=0.3781, bbox_regression=0.4023), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=1.0869 (classification=0.6741, bbox_regression=0.4128), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8877, LOSS_CLASSIFICATION=0.4799, LOSS_BBOX_REGRESSION=0.4078, BOXES=3197.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2643 MiB, RAM pico=5580 MiB, energia GPU=1543 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.04s, RAM pico=5342 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=13.11 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=40, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 9: PRECISION=0.7771, RECALL=0.8660, F1=0.8192, AP_TESE=0.7961, AP_VOC=0.8725, AP50=0.5464, F1_IOU50=0.6399, THRESHOLD=0.5000, PREDICTIONS=341.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8339
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8582 -> 0.8725 na rodada 9; limiar escolhido=0.55
[RTN] fl/srv > rodada 9/30 concluida em 46s; loss_treino=0.9078, F1_val=0.8192, AP_VOC_val=0.8725
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.7789 (classification=0.3849, bbox_regression=0.3941), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8005, LOSS_CLASSIFICATION=0.3977, LOSS_BBOX_REGRESSION=0.4028, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2549 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5698 MiB, energia GPU=1374 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=1.0008 (classification=0.5701, bbox_regression=0.4307), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9818, LOSS_CLASSIFICATION=0.5570, LOSS_BBOX_REGRESSION=0.4248, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2590 MiB
[RTN] tracker > rodada 10 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2590 MiB, RAM pico=5657 MiB, energia GPU=1301 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=0.8997 (classification=0.4685, bbox_regression=0.4312), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=0.8654 (classification=0.4779, bbox_regression=0.3876), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=1.0770, LOSS_CLASSIFICATION=0.6563, LOSS_BBOX_REGRESSION=0.4207, BOXES=5760.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 10 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2636 MiB, RAM pico=5710 MiB, energia GPU=2260 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.6975 (classification=0.3124, bbox_regression=0.3851), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.7427 (classification=0.3600, bbox_regression=0.3827), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8738, LOSS_CLASSIFICATION=0.5107, LOSS_BBOX_REGRESSION=0.3632, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2519 MiB
[RTN] tracker > rodada 10 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2519 MiB, RAM pico=5676 MiB, energia GPU=2135 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=0.9288 (classification=0.5098, bbox_regression=0.4190), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.8109 (classification=0.4304, bbox_regression=0.3805), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7966, LOSS_CLASSIFICATION=0.4045, LOSS_BBOX_REGRESSION=0.3921, BOXES=3236.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2653 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2653 MiB, RAM pico=5659 MiB, energia GPU=2004 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.04s, RAM pico=5347 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=14.56 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 10: PRECISION=0.7690, RECALL=0.8922, F1=0.8260, AP_TESE=0.8111, AP_VOC=0.8733, AP50=0.5537, F1_IOU50=0.6505, THRESHOLD=0.5000, PREDICTIONS=355.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8275
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8725 -> 0.8733 na rodada 10; limiar escolhido=0.55
[RTN] fl/srv > rodada 10/30 concluida em 47s; loss_treino=0.9114, F1_val=0.8260, AP_VOC_val=0.8733
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.7560 (classification=0.3647, bbox_regression=0.3914), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7686, LOSS_CLASSIFICATION=0.3754, LOSS_BBOX_REGRESSION=0.3932, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5632 MiB, energia GPU=1368 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=1.1081 (classification=0.7010, bbox_regression=0.4071), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9760, LOSS_CLASSIFICATION=0.5620, LOSS_BBOX_REGRESSION=0.4140, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2589 MiB
[RTN] tracker > rodada 11 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5627 MiB, energia GPU=1233 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.7549 (classification=0.3547, bbox_regression=0.4002), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=0.9550 (classification=0.5358, bbox_regression=0.4192), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9238, LOSS_CLASSIFICATION=0.5064, LOSS_BBOX_REGRESSION=0.4173, BOXES=5823.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2637 MiB
[RTN] tracker > rodada 11 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2637 MiB, RAM pico=5638 MiB, energia GPU=2299 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.6277 (classification=0.2647, bbox_regression=0.3630), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=0.8520 (classification=0.4660, bbox_regression=0.3860), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=1.0474, LOSS_CLASSIFICATION=0.6989, LOSS_BBOX_REGRESSION=0.3485, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2521 MiB
[RTN] tracker > rodada 11 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2521 MiB, RAM pico=5563 MiB, energia GPU=2035 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=0.7230 (classification=0.3316, bbox_regression=0.3914), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=2.6133 (classification=2.3218, bbox_regression=0.2915), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8543, LOSS_CLASSIFICATION=0.4763, LOSS_BBOX_REGRESSION=0.3779, BOXES=3249.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2640 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2640 MiB, RAM pico=5517 MiB, energia GPU=1854 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.04s, RAM pico=5340 MiB (+52; modelos em memoria=972 MiB), comunicacao acumulada=16.02 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 11: PRECISION=0.7662, RECALL=0.8889, F1=0.8230, AP_TESE=0.8164, AP_VOC=0.8766, AP50=0.6101, F1_IOU50=0.6687, THRESHOLD=0.5000, PREDICTIONS=355.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8259
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8733 -> 0.8766 na rodada 11; limiar escolhido=0.55
[RTN] fl/srv > rodada 11/30 concluida em 45s; loss_treino=0.9213, F1_val=0.8230, AP_VOC_val=0.8766
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.8718 (classification=0.4756, bbox_regression=0.3962), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7618, LOSS_CLASSIFICATION=0.3741, LOSS_BBOX_REGRESSION=0.3878, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2550 MiB
[RTN] tracker > rodada 12 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2550 MiB, RAM pico=5677 MiB, energia GPU=1419 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.9073 (classification=0.4980, bbox_regression=0.4093), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9578, LOSS_CLASSIFICATION=0.5516, LOSS_BBOX_REGRESSION=0.4061, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2589 MiB
[RTN] tracker > rodada 12 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2589 MiB, RAM pico=5650 MiB, energia GPU=1295 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=0.9858 (classification=0.5598, bbox_regression=0.4260), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=1.0327 (classification=0.5976, bbox_regression=0.4351), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9252, LOSS_CLASSIFICATION=0.5152, LOSS_BBOX_REGRESSION=0.4100, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 12 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2638 MiB, RAM pico=5648 MiB, energia GPU=2256 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.6958 (classification=0.3297, bbox_regression=0.3661), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=0.6504 (classification=0.3223, bbox_regression=0.3281), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7491, LOSS_CLASSIFICATION=0.4125, LOSS_BBOX_REGRESSION=0.3366, BOXES=824.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 12 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2525 MiB, RAM pico=5618 MiB, energia GPU=2034 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.9698 (classification=0.5612, bbox_regression=0.4085), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=2.2995 (classification=2.0198, bbox_regression=0.2797), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.8556, LOSS_CLASSIFICATION=0.4740, LOSS_BBOX_REGRESSION=0.3816, BOXES=3191.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2648 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2648 MiB, RAM pico=5639 MiB, energia GPU=1904 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.04s, RAM pico=5345 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=17.47 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=35
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 12: PRECISION=0.7554, RECALL=0.9085, F1=0.8249, AP_TESE=0.8297, AP_VOC=0.8889, AP50=0.5810, F1_IOU50=0.6588, THRESHOLD=0.5000, PREDICTIONS=368.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8328
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8766 -> 0.8889 na rodada 12; limiar escolhido=0.60
[RTN] fl/srv > rodada 12/30 concluida em 46s; loss_treino=0.8476, F1_val=0.8249, AP_VOC_val=0.8889
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.9122 (classification=0.5109, bbox_regression=0.4013), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7554, LOSS_CLASSIFICATION=0.3738, LOSS_BBOX_REGRESSION=0.3815, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2545 MiB
[RTN] tracker > rodada 13 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2545 MiB, RAM pico=5665 MiB, energia GPU=1388 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=0.8045 (classification=0.4163, bbox_regression=0.3881), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9202, LOSS_CLASSIFICATION=0.5242, LOSS_BBOX_REGRESSION=0.3960, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2593 MiB
[RTN] tracker > rodada 13 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5673 MiB, energia GPU=1261 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.7683 (classification=0.3780, bbox_regression=0.3903), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.8255 (classification=0.4251, bbox_regression=0.4004), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9072, LOSS_CLASSIFICATION=0.5055, LOSS_BBOX_REGRESSION=0.4017, BOXES=5777.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2633 MiB
[RTN] tracker > rodada 13 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2633 MiB, RAM pico=5619 MiB, energia GPU=2241 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=0.6395 (classification=0.3068, bbox_regression=0.3327), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.6996 (classification=0.3478, bbox_regression=0.3518), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7128, LOSS_CLASSIFICATION=0.3733, LOSS_BBOX_REGRESSION=0.3395, BOXES=832.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 13 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2521 MiB, RAM pico=5559 MiB, energia GPU=2057 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.7570 (classification=0.3952, bbox_regression=0.3618), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.6423 (classification=0.2945, bbox_regression=0.3478), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8362, LOSS_CLASSIFICATION=0.4608, LOSS_BBOX_REGRESSION=0.3754, BOXES=3212.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2649 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2649 MiB, RAM pico=5594 MiB, energia GPU=1932 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.05s, RAM pico=5348 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=18.93 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 13: PRECISION=0.7654, RECALL=0.8954, F1=0.8253, AP_TESE=0.8267, AP_VOC=0.8853, AP50=0.6037, F1_IOU50=0.6747, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8396
[RTN] fl/ckpt > sem melhora: AP atual=0.8853, melhor=0.8889 (rodada 12)
[RTN] fl/srv > rodada 13/30 concluida em 46s; loss_treino=0.8241, F1_val=0.8253, AP_VOC_val=0.8853
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.6842 (classification=0.3195, bbox_regression=0.3647), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7507, LOSS_CLASSIFICATION=0.3724, LOSS_BBOX_REGRESSION=0.3783, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2551 MiB
[RTN] tracker > rodada 14 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2551 MiB, RAM pico=5691 MiB, energia GPU=1393 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=0.8011 (classification=0.4198, bbox_regression=0.3813), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9193, LOSS_CLASSIFICATION=0.5260, LOSS_BBOX_REGRESSION=0.3934, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2590 MiB
[RTN] tracker > rodada 14 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5581 MiB, energia GPU=1303 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.8364 (classification=0.4350, bbox_regression=0.4015), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=1.1898 (classification=0.7771, bbox_regression=0.4127), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8874, LOSS_CLASSIFICATION=0.4862, LOSS_BBOX_REGRESSION=0.4012, BOXES=5767.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2633 MiB
[RTN] tracker > rodada 14 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2633 MiB, RAM pico=5587 MiB, energia GPU=2282 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=0.7774 (classification=0.3928, bbox_regression=0.3846), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.5390 (classification=0.2345, bbox_regression=0.3045), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7763, LOSS_CLASSIFICATION=0.4328, LOSS_BBOX_REGRESSION=0.3435, BOXES=864.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2526 MiB
[RTN] tracker > rodada 14 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2526 MiB, RAM pico=5567 MiB, energia GPU=2105 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.7934 (classification=0.4006, bbox_regression=0.3929), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.8901 (classification=0.4730, bbox_regression=0.4171), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7449, LOSS_CLASSIFICATION=0.3751, LOSS_BBOX_REGRESSION=0.3699, BOXES=3249.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2649 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2649 MiB, RAM pico=5649 MiB, energia GPU=1908 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.04s, RAM pico=5350 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=20.39 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=50, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=53, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=41, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 14: PRECISION=0.7256, RECALL=0.9248, F1=0.8132, AP_TESE=0.8435, AP_VOC=0.8884, AP50=0.6455, F1_IOU50=0.6782, THRESHOLD=0.5000, PREDICTIONS=390.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8412
[RTN] fl/ckpt > sem melhora: AP atual=0.8884, melhor=0.8889 (rodada 12)
[RTN] fl/srv > rodada 14/30 concluida em 47s; loss_treino=0.8130, F1_val=0.8132, AP_VOC_val=0.8884
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.6986 (classification=0.3256, bbox_regression=0.3730), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7361, LOSS_CLASSIFICATION=0.3596, LOSS_BBOX_REGRESSION=0.3765, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2548 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2548 MiB, RAM pico=5687 MiB, energia GPU=1400 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.7660 (classification=0.4090, bbox_regression=0.3570), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.9068, LOSS_CLASSIFICATION=0.5184, LOSS_BBOX_REGRESSION=0.3884, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2593 MiB
[RTN] tracker > rodada 15 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5635 MiB, energia GPU=1315 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=0.7034 (classification=0.3577, bbox_regression=0.3456), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=0.8895 (classification=0.4932, bbox_regression=0.3963), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8781, LOSS_CLASSIFICATION=0.4814, LOSS_BBOX_REGRESSION=0.3968, BOXES=5742.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2637 MiB
[RTN] tracker > rodada 15 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2637 MiB, RAM pico=5648 MiB, energia GPU=2242 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=0.5524 (classification=0.2047, bbox_regression=0.3477), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.7635 (classification=0.4049, bbox_regression=0.3587), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7483, LOSS_CLASSIFICATION=0.4188, LOSS_BBOX_REGRESSION=0.3295, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2529 MiB
[RTN] tracker > rodada 15 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2529 MiB, RAM pico=5603 MiB, energia GPU=2091 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.7828 (classification=0.4141, bbox_regression=0.3687), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.7631 (classification=0.3854, bbox_regression=0.3777), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8300, LOSS_CLASSIFICATION=0.4630, LOSS_BBOX_REGRESSION=0.3671, BOXES=3225.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2650 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2650 MiB, RAM pico=5646 MiB, energia GPU=1934 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.04s, RAM pico=5353 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=21.84 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 15: PRECISION=0.7647, RECALL=0.8922, F1=0.8235, AP_TESE=0.8186, AP_VOC=0.8869, AP50=0.6299, F1_IOU50=0.6908, THRESHOLD=0.5000, PREDICTIONS=357.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8402
[RTN] fl/ckpt > sem melhora: AP atual=0.8869, melhor=0.8889 (rodada 12)
[RTN] fl/srv > rodada 15/30 concluida em 46s; loss_treino=0.8190, F1_val=0.8235, AP_VOC_val=0.8869
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.6742 (classification=0.3284, bbox_regression=0.3458), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7279, LOSS_CLASSIFICATION=0.3566, LOSS_BBOX_REGRESSION=0.3713, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2545 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2545 MiB, RAM pico=5686 MiB, energia GPU=1374 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.7615 (classification=0.4199, bbox_regression=0.3416), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.9032, LOSS_CLASSIFICATION=0.5211, LOSS_BBOX_REGRESSION=0.3821, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2586 MiB
[RTN] tracker > rodada 16 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2586 MiB, RAM pico=5665 MiB, energia GPU=1299 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=0.8110 (classification=0.4391, bbox_regression=0.3719), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8269 (classification=0.4194, bbox_regression=0.4076), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8787, LOSS_CLASSIFICATION=0.4938, LOSS_BBOX_REGRESSION=0.3850, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2635 MiB
[RTN] tracker > rodada 16 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2635 MiB, RAM pico=5595 MiB, energia GPU=2296 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=0.9432 (classification=0.4880, bbox_regression=0.4552), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.5791 (classification=0.2576, bbox_regression=0.3215), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7019, LOSS_CLASSIFICATION=0.3630, LOSS_BBOX_REGRESSION=0.3389, BOXES=869.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 16 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2521 MiB, RAM pico=5681 MiB, energia GPU=2139 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.6959 (classification=0.3532, bbox_regression=0.3427), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.7383 (classification=0.3387, bbox_regression=0.3996), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7042, LOSS_CLASSIFICATION=0.3525, LOSS_BBOX_REGRESSION=0.3517, BOXES=3242.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2642 MiB, RAM pico=5636 MiB, energia GPU=1928 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.04s, RAM pico=5353 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=23.30 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 16: PRECISION=0.7839, RECALL=0.8889, F1=0.8331, AP_TESE=0.8171, AP_VOC=0.8870, AP50=0.6586, F1_IOU50=0.6953, THRESHOLD=0.5000, PREDICTIONS=347.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8381
[RTN] fl/ckpt > sem melhora: AP atual=0.8870, melhor=0.8889 (rodada 12)
[RTN] fl/srv > rodada 16/30 concluida em 46s; loss_treino=0.7784, F1_val=0.8331, AP_VOC_val=0.8870
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.6950 (classification=0.3282, bbox_regression=0.3668), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7290, LOSS_CLASSIFICATION=0.3579, LOSS_BBOX_REGRESSION=0.3711, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 17 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5675 MiB, energia GPU=1397 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=0.8019 (classification=0.4405, bbox_regression=0.3614), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8868, LOSS_CLASSIFICATION=0.5084, LOSS_BBOX_REGRESSION=0.3784, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2590 MiB
[RTN] tracker > rodada 17 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2590 MiB, RAM pico=5641 MiB, energia GPU=1332 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.8406 (classification=0.4320, bbox_regression=0.4086), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=1.0168 (classification=0.6720, bbox_regression=0.3448), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8873, LOSS_CLASSIFICATION=0.4993, LOSS_BBOX_REGRESSION=0.3880, BOXES=5757.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2637 MiB
[RTN] tracker > rodada 17 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2637 MiB, RAM pico=5615 MiB, energia GPU=2273 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.6014 (classification=0.2925, bbox_regression=0.3090), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=0.7472 (classification=0.3773, bbox_regression=0.3699), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7306, LOSS_CLASSIFICATION=0.4133, LOSS_BBOX_REGRESSION=0.3172, BOXES=828.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2526 MiB
[RTN] tracker > rodada 17 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2526 MiB, RAM pico=5601 MiB, energia GPU=2111 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.6827 (classification=0.3200, bbox_regression=0.3627), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.6847 (classification=0.3232, bbox_regression=0.3615), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.9118, LOSS_CLASSIFICATION=0.5559, LOSS_BBOX_REGRESSION=0.3559, BOXES=3235.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2641 MiB
[RTN] tracker > rodada 17 cliente 4: treino=9.9s (9.9s/epoca), VRAM pico=2641 MiB, RAM pico=5580 MiB, energia GPU=2026 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.04s, RAM pico=5352 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=24.76 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 17: PRECISION=0.7527, RECALL=0.8954, F1=0.8179, AP_TESE=0.8226, AP_VOC=0.8886, AP50=0.6686, F1_IOU50=0.6925, THRESHOLD=0.5000, PREDICTIONS=364.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8385
[RTN] fl/ckpt > sem melhora: AP atual=0.8886, melhor=0.8889 (rodada 12)
[RTN] fl/srv > rodada 17/30 concluida em 47s; loss_treino=0.8316, F1_val=0.8179, AP_VOC_val=0.8886
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.6750 (classification=0.3280, bbox_regression=0.3470), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7193, LOSS_CLASSIFICATION=0.3503, LOSS_BBOX_REGRESSION=0.3690, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 18 cliente 0: treino=7.0s (7.0s/epoca), VRAM pico=2549 MiB, RAM pico=5700 MiB, energia GPU=1433 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=1.1176 (classification=0.7273, bbox_regression=0.3903), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8939, LOSS_CLASSIFICATION=0.5183, LOSS_BBOX_REGRESSION=0.3756, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 18 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2589 MiB, RAM pico=5677 MiB, energia GPU=1283 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.8623 (classification=0.4586, bbox_regression=0.4037), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.7931 (classification=0.4203, bbox_regression=0.3728), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8492, LOSS_CLASSIFICATION=0.4603, LOSS_BBOX_REGRESSION=0.3890, BOXES=5799.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2638 MiB
[RTN] tracker > rodada 18 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2638 MiB, RAM pico=5643 MiB, energia GPU=2282 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.5701 (classification=0.2263, bbox_regression=0.3438), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.6842 (classification=0.3186, bbox_regression=0.3657), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7433, LOSS_CLASSIFICATION=0.4113, LOSS_BBOX_REGRESSION=0.3320, BOXES=837.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2524 MiB
[RTN] tracker > rodada 18 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5606 MiB, energia GPU=2021 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=2.1432 (classification=1.9073, bbox_regression=0.2359), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.6677 (classification=0.3180, bbox_regression=0.3497), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7813, LOSS_CLASSIFICATION=0.4252, LOSS_BBOX_REGRESSION=0.3561, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2642 MiB, RAM pico=5621 MiB, energia GPU=2034 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.04s, RAM pico=5361 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=26.21 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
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
[RTN] fl/valid > rodada 18: PRECISION=0.7682, RECALL=0.8987, F1=0.8283, AP_TESE=0.8320, AP_VOC=0.8929, AP50=0.6799, F1_IOU50=0.7048, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8362
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8889 -> 0.8929 na rodada 18; limiar escolhido=0.55
[RTN] fl/srv > rodada 18/30 concluida em 47s; loss_treino=0.7954, F1_val=0.8283, AP_VOC_val=0.8929
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.6353 (classification=0.3043, bbox_regression=0.3311), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7285, LOSS_CLASSIFICATION=0.3591, LOSS_BBOX_REGRESSION=0.3694, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2546 MiB, RAM pico=5675 MiB, energia GPU=1454 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=0.8830 (classification=0.5171, bbox_regression=0.3659), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8851, LOSS_CLASSIFICATION=0.5096, LOSS_BBOX_REGRESSION=0.3755, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2590 MiB
[RTN] tracker > rodada 19 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2590 MiB, RAM pico=5636 MiB, energia GPU=1305 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=0.7027 (classification=0.3489, bbox_regression=0.3538), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.8715 (classification=0.4704, bbox_regression=0.4011), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8469, LOSS_CLASSIFICATION=0.4653, LOSS_BBOX_REGRESSION=0.3815, BOXES=5777.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2635 MiB
[RTN] tracker > rodada 19 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2635 MiB, RAM pico=5663 MiB, energia GPU=2277 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=0.9187 (classification=0.6486, bbox_regression=0.2701), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.4718 (classification=0.2446, bbox_regression=0.2273), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7684, LOSS_CLASSIFICATION=0.4422, LOSS_BBOX_REGRESSION=0.3262, BOXES=830.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 19 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2520 MiB, RAM pico=5595 MiB, energia GPU=2045 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.7856 (classification=0.4060, bbox_regression=0.3796), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.6039 (classification=0.2783, bbox_regression=0.3256), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7021, LOSS_CLASSIFICATION=0.3437, LOSS_BBOX_REGRESSION=0.3584, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2646 MiB
[RTN] tracker > rodada 19 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2646 MiB, RAM pico=5600 MiB, energia GPU=2035 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.04s, RAM pico=5365 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=27.67 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=34, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 19: PRECISION=0.7849, RECALL=0.8824, F1=0.8308, AP_TESE=0.8236, AP_VOC=0.8900, AP50=0.6793, F1_IOU50=0.7108, THRESHOLD=0.5000, PREDICTIONS=344.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8403
[RTN] fl/ckpt > sem melhora: AP atual=0.8900, melhor=0.8929 (rodada 18)
[RTN] fl/srv > rodada 19/30 concluida em 47s; loss_treino=0.7833, F1_val=0.8308, AP_VOC_val=0.8900
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.6934 (classification=0.3281, bbox_regression=0.3653), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7207, LOSS_CLASSIFICATION=0.3533, LOSS_BBOX_REGRESSION=0.3674, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5708 MiB, energia GPU=1451 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.9398 (classification=0.5338, bbox_regression=0.4060), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8513, LOSS_CLASSIFICATION=0.4798, LOSS_BBOX_REGRESSION=0.3714, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2588 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2588 MiB, RAM pico=5628 MiB, energia GPU=1305 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.7914 (classification=0.4118, bbox_regression=0.3796), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.6778 (classification=0.3339, bbox_regression=0.3439), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8548, LOSS_CLASSIFICATION=0.4700, LOSS_BBOX_REGRESSION=0.3848, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2633 MiB
[RTN] tracker > rodada 20 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2633 MiB, RAM pico=5592 MiB, energia GPU=2322 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.4964 (classification=0.2041, bbox_regression=0.2922), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.7307 (classification=0.4133, bbox_regression=0.3174), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.6384, LOSS_CLASSIFICATION=0.3145, LOSS_BBOX_REGRESSION=0.3239, BOXES=822.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2522 MiB
[RTN] tracker > rodada 20 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2522 MiB, RAM pico=5596 MiB, energia GPU=2068 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.8747 (classification=0.5034, bbox_regression=0.3713), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.7772 (classification=0.4009, bbox_regression=0.3763), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.6835, LOSS_CLASSIFICATION=0.3312, LOSS_BBOX_REGRESSION=0.3524, BOXES=3242.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2643 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2643 MiB, RAM pico=5605 MiB, energia GPU=2007 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.04s, RAM pico=5371 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=29.12 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 20: PRECISION=0.7762, RECALL=0.8954, F1=0.8316, AP_TESE=0.8233, AP_VOC=0.8996, AP50=0.6552, F1_IOU50=0.6950, THRESHOLD=0.5000, PREDICTIONS=353.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8396
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8929 -> 0.8996 na rodada 20; limiar escolhido=0.55
[RTN] fl/srv > rodada 20/30 concluida em 48s; loss_treino=0.7445, F1_val=0.8316, AP_VOC_val=0.8996
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.6696 (classification=0.3219, bbox_regression=0.3477), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7137, LOSS_CLASSIFICATION=0.3484, LOSS_BBOX_REGRESSION=0.3653, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2550 MiB, RAM pico=5691 MiB, energia GPU=1413 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=0.7575 (classification=0.3978, bbox_regression=0.3597), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8623, LOSS_CLASSIFICATION=0.4914, LOSS_BBOX_REGRESSION=0.3709, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 21 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5651 MiB, energia GPU=1271 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.9252 (classification=0.5353, bbox_regression=0.3899), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=1.2324 (classification=0.8122, bbox_regression=0.4202), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8599, LOSS_CLASSIFICATION=0.4810, LOSS_BBOX_REGRESSION=0.3790, BOXES=5717.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2636 MiB
[RTN] tracker > rodada 21 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2636 MiB, RAM pico=5679 MiB, energia GPU=2239 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.6648 (classification=0.3262, bbox_regression=0.3386), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=0.5243 (classification=0.3001, bbox_regression=0.2242), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.6908, LOSS_CLASSIFICATION=0.3686, LOSS_BBOX_REGRESSION=0.3222, BOXES=813.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2519 MiB
[RTN] tracker > rodada 21 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2519 MiB, RAM pico=5566 MiB, energia GPU=2021 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.6401 (classification=0.2830, bbox_regression=0.3572), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=0.7745 (classification=0.4160, bbox_regression=0.3585), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7611, LOSS_CLASSIFICATION=0.4125, LOSS_BBOX_REGRESSION=0.3486, BOXES=3220.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2647 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2647 MiB, RAM pico=5624 MiB, energia GPU=2012 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.04s, RAM pico=5386 MiB (+10; modelos em memoria=972 MiB), comunicacao acumulada=30.58 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 21: PRECISION=0.7684, RECALL=0.8889, F1=0.8242, AP_TESE=0.8203, AP_VOC=0.8903, AP50=0.6304, F1_IOU50=0.6818, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8354
[RTN] fl/ckpt > sem melhora: AP atual=0.8903, melhor=0.8996 (rodada 20)
[RTN] fl/srv > rodada 21/30 concluida em 46s; loss_treino=0.7760, F1_val=0.8242, AP_VOC_val=0.8903
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.6779 (classification=0.3081, bbox_regression=0.3698), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7161, LOSS_CLASSIFICATION=0.3510, LOSS_BBOX_REGRESSION=0.3652, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 22 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2546 MiB, RAM pico=5692 MiB, energia GPU=1385 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.7704 (classification=0.4175, bbox_regression=0.3530), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8632, LOSS_CLASSIFICATION=0.4938, LOSS_BBOX_REGRESSION=0.3694, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 22 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5694 MiB, energia GPU=1307 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.8911 (classification=0.4816, bbox_regression=0.4095), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.7965 (classification=0.4247, bbox_regression=0.3718), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8176, LOSS_CLASSIFICATION=0.4388, LOSS_BBOX_REGRESSION=0.3788, BOXES=5738.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2636 MiB
[RTN] tracker > rodada 22 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2636 MiB, RAM pico=5650 MiB, energia GPU=2264 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.7300 (classification=0.3875, bbox_regression=0.3425), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=0.6328 (classification=0.2907, bbox_regression=0.3420), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7213, LOSS_CLASSIFICATION=0.3974, LOSS_BBOX_REGRESSION=0.3239, BOXES=819.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2528 MiB
[RTN] tracker > rodada 22 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2528 MiB, RAM pico=5620 MiB, energia GPU=2043 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.6082 (classification=0.2817, bbox_regression=0.3265), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=0.7192 (classification=0.3461, bbox_regression=0.3730), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7533, LOSS_CLASSIFICATION=0.4074, LOSS_BBOX_REGRESSION=0.3459, BOXES=3238.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2650 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2650 MiB, RAM pico=5646 MiB, energia GPU=1985 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.04s, RAM pico=5388 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=32.04 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 22: PRECISION=0.7832, RECALL=0.8856, F1=0.8313, AP_TESE=0.8201, AP_VOC=0.8933, AP50=0.6792, F1_IOU50=0.7086, THRESHOLD=0.5000, PREDICTIONS=346.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8435
[RTN] fl/ckpt > sem melhora: AP atual=0.8933, melhor=0.8996 (rodada 20)
[RTN] fl/srv > rodada 22/30 concluida em 46s; loss_treino=0.7713, F1_val=0.8313, AP_VOC_val=0.8933
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.7313 (classification=0.3582, bbox_regression=0.3731), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7242, LOSS_CLASSIFICATION=0.3582, LOSS_BBOX_REGRESSION=0.3659, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2549 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5701 MiB, energia GPU=1393 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.7938 (classification=0.4348, bbox_regression=0.3590), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8711, LOSS_CLASSIFICATION=0.5004, LOSS_BBOX_REGRESSION=0.3707, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2589 MiB
[RTN] tracker > rodada 23 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5679 MiB, energia GPU=1274 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=1.0129 (classification=0.6226, bbox_regression=0.3904), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.8376 (classification=0.4657, bbox_regression=0.3719), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8298, LOSS_CLASSIFICATION=0.4547, LOSS_BBOX_REGRESSION=0.3751, BOXES=5805.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2634 MiB
[RTN] tracker > rodada 23 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2634 MiB, RAM pico=5613 MiB, energia GPU=2239 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.4748 (classification=0.1966, bbox_regression=0.2782), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.5408 (classification=0.2266, bbox_regression=0.3142), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6477, LOSS_CLASSIFICATION=0.3276, LOSS_BBOX_REGRESSION=0.3201, BOXES=828.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2532 MiB
[RTN] tracker > rodada 23 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2532 MiB, RAM pico=5610 MiB, energia GPU=2157 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.6236 (classification=0.2775, bbox_regression=0.3461), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.7053 (classification=0.3310, bbox_regression=0.3743), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7145, LOSS_CLASSIFICATION=0.3626, LOSS_BBOX_REGRESSION=0.3520, BOXES=3200.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2645 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2645 MiB, RAM pico=5658 MiB, energia GPU=2008 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.04s, RAM pico=5399 MiB (+7; modelos em memoria=972 MiB), comunicacao acumulada=33.49 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 23: PRECISION=0.7918, RECALL=0.8824, F1=0.8346, AP_TESE=0.8143, AP_VOC=0.8900, AP50=0.6648, F1_IOU50=0.7202, THRESHOLD=0.5000, PREDICTIONS=341.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8370
[RTN] fl/ckpt > sem melhora: AP atual=0.8900, melhor=0.8996 (rodada 20)
[RTN] fl/srv > rodada 23/30 concluida em 47s; loss_treino=0.7505, F1_val=0.8346, AP_VOC_val=0.8900
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.6878 (classification=0.3323, bbox_regression=0.3555), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7168, LOSS_CLASSIFICATION=0.3512, LOSS_BBOX_REGRESSION=0.3656, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2549 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5696 MiB, energia GPU=1395 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.9953 (classification=0.6083, bbox_regression=0.3870), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8746, LOSS_CLASSIFICATION=0.5018, LOSS_BBOX_REGRESSION=0.3728, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 24 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2589 MiB, RAM pico=5675 MiB, energia GPU=1275 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.8306 (classification=0.4523, bbox_regression=0.3783), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.9545 (classification=0.5524, bbox_regression=0.4021), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8510, LOSS_CLASSIFICATION=0.4755, LOSS_BBOX_REGRESSION=0.3756, BOXES=5792.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2639 MiB
[RTN] tracker > rodada 24 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2639 MiB, RAM pico=5619 MiB, energia GPU=2267 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=0.6682 (classification=0.3270, bbox_regression=0.3413), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.6144 (classification=0.2903, bbox_regression=0.3241), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6415, LOSS_CLASSIFICATION=0.3237, LOSS_BBOX_REGRESSION=0.3178, BOXES=838.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2526 MiB
[RTN] tracker > rodada 24 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2526 MiB, RAM pico=5624 MiB, energia GPU=2053 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.5499 (classification=0.2495, bbox_regression=0.3003), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.5973 (classification=0.3027, bbox_regression=0.2947), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7057, LOSS_CLASSIFICATION=0.3569, LOSS_BBOX_REGRESSION=0.3488, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2645 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2645 MiB, RAM pico=5634 MiB, energia GPU=2029 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.04s, RAM pico=5400 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=34.95 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 24: PRECISION=0.7548, RECALL=0.8954, F1=0.8191, AP_TESE=0.8278, AP_VOC=0.8919, AP50=0.6551, F1_IOU50=0.6906, THRESHOLD=0.5000, PREDICTIONS=363.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8390
[RTN] fl/ckpt > sem melhora: AP atual=0.8919, melhor=0.8996 (rodada 20)
[RTN] fl/srv > rodada 24/30 concluida em 46s; loss_treino=0.7518, F1_val=0.8191, AP_VOC_val=0.8919
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.6624 (classification=0.3283, bbox_regression=0.3341), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7258, LOSS_CLASSIFICATION=0.3606, LOSS_BBOX_REGRESSION=0.3652, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2548 MiB, RAM pico=5660 MiB, energia GPU=1449 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.8404 (classification=0.4850, bbox_regression=0.3554), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8679, LOSS_CLASSIFICATION=0.4977, LOSS_BBOX_REGRESSION=0.3702, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2587 MiB
[RTN] tracker > rodada 25 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2587 MiB, RAM pico=5641 MiB, energia GPU=1244 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.6854 (classification=0.3247, bbox_regression=0.3607), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8852 (classification=0.4932, bbox_regression=0.3920), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8082, LOSS_CLASSIFICATION=0.4330, LOSS_BBOX_REGRESSION=0.3752, BOXES=5800.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2637 MiB
[RTN] tracker > rodada 25 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2637 MiB, RAM pico=5641 MiB, energia GPU=2204 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.6757 (classification=0.3690, bbox_regression=0.3067), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.5654 (classification=0.2461, bbox_regression=0.3193), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6836, LOSS_CLASSIFICATION=0.3652, LOSS_BBOX_REGRESSION=0.3184, BOXES=823.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 25 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2522 MiB, RAM pico=5604 MiB, energia GPU=2065 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.6611 (classification=0.3035, bbox_regression=0.3576), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.9209 (classification=0.5842, bbox_regression=0.3367), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6862, LOSS_CLASSIFICATION=0.3356, LOSS_BBOX_REGRESSION=0.3506, BOXES=3236.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2647 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.9s (9.9s/epoca), VRAM pico=2647 MiB, RAM pico=5556 MiB, energia GPU=2070 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.04s, RAM pico=5383 MiB (+21; modelos em memoria=972 MiB), comunicacao acumulada=36.41 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 25: PRECISION=0.7705, RECALL=0.8889, F1=0.8255, AP_TESE=0.8207, AP_VOC=0.8915, AP50=0.6320, F1_IOU50=0.6859, THRESHOLD=0.5000, PREDICTIONS=353.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8407
[RTN] fl/ckpt > sem melhora: AP atual=0.8915, melhor=0.8996 (rodada 20)
[RTN] fl/srv > rodada 25/30 concluida em 47s; loss_treino=0.7471, F1_val=0.8255, AP_VOC_val=0.8915
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.6394 (classification=0.2960, bbox_regression=0.3435), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7242, LOSS_CLASSIFICATION=0.3582, LOSS_BBOX_REGRESSION=0.3660, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 26 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5675 MiB, energia GPU=1398 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.7313 (classification=0.3833, bbox_regression=0.3480), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8804, LOSS_CLASSIFICATION=0.5063, LOSS_BBOX_REGRESSION=0.3740, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2588 MiB
[RTN] tracker > rodada 26 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2588 MiB, RAM pico=5662 MiB, energia GPU=1238 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.8009 (classification=0.4234, bbox_regression=0.3775), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.8205 (classification=0.4343, bbox_regression=0.3862), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8161, LOSS_CLASSIFICATION=0.4410, LOSS_BBOX_REGRESSION=0.3750, BOXES=5796.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2634 MiB
[RTN] tracker > rodada 26 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2634 MiB, RAM pico=5667 MiB, energia GPU=2249 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.6495 (classification=0.2912, bbox_regression=0.3583), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.6664 (classification=0.3027, bbox_regression=0.3638), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6116, LOSS_CLASSIFICATION=0.2938, LOSS_BBOX_REGRESSION=0.3178, BOXES=844.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 26 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2521 MiB, RAM pico=5629 MiB, energia GPU=2060 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.6754 (classification=0.3338, bbox_regression=0.3416), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.6875 (classification=0.3406, bbox_regression=0.3469), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6793, LOSS_CLASSIFICATION=0.3344, LOSS_BBOX_REGRESSION=0.3449, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2651 MiB
[RTN] tracker > rodada 26 cliente 4: treino=9.7s (9.6s/epoca), VRAM pico=2651 MiB, RAM pico=5614 MiB, energia GPU=2006 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.05s, RAM pico=5383 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=37.86 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 26: PRECISION=0.7820, RECALL=0.8791, F1=0.8277, AP_TESE=0.8115, AP_VOC=0.8940, AP50=0.6370, F1_IOU50=0.6862, THRESHOLD=0.5000, PREDICTIONS=344.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8347
[RTN] fl/ckpt > sem melhora: AP atual=0.8940, melhor=0.8996 (rodada 20)
[RTN] fl/srv > rodada 26/30 concluida em 47s; loss_treino=0.7319, F1_val=0.8277, AP_VOC_val=0.8940
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6777 (classification=0.3060, bbox_regression=0.3716), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7161, LOSS_CLASSIFICATION=0.3519, LOSS_BBOX_REGRESSION=0.3641, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2546 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2546 MiB, RAM pico=5675 MiB, energia GPU=1425 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8496 (classification=0.4829, bbox_regression=0.3666), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8917, LOSS_CLASSIFICATION=0.5170, LOSS_BBOX_REGRESSION=0.3747, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2593 MiB
[RTN] tracker > rodada 27 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2593 MiB, RAM pico=5639 MiB, energia GPU=1321 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.8730 (classification=0.4833, bbox_regression=0.3897), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=1.6170 (classification=1.3437, bbox_regression=0.2733), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8524, LOSS_CLASSIFICATION=0.4768, LOSS_BBOX_REGRESSION=0.3756, BOXES=5770.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2633 MiB
[RTN] tracker > rodada 27 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2633 MiB, RAM pico=5679 MiB, energia GPU=2229 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.4897 (classification=0.2110, bbox_regression=0.2787), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.4633 (classification=0.2073, bbox_regression=0.2560), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6442, LOSS_CLASSIFICATION=0.3310, LOSS_BBOX_REGRESSION=0.3132, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2524 MiB
[RTN] tracker > rodada 27 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5646 MiB, energia GPU=2059 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.7624 (classification=0.4257, bbox_regression=0.3367), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.7595 (classification=0.3921, bbox_regression=0.3675), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6886, LOSS_CLASSIFICATION=0.3413, LOSS_BBOX_REGRESSION=0.3473, BOXES=3245.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 27 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2643 MiB, RAM pico=5674 MiB, energia GPU=1929 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.04s, RAM pico=5403 MiB (+23; modelos em memoria=972 MiB), comunicacao acumulada=39.32 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 27: PRECISION=0.7606, RECALL=0.8824, F1=0.8169, AP_TESE=0.8139, AP_VOC=0.8919, AP50=0.6452, F1_IOU50=0.6838, THRESHOLD=0.5000, PREDICTIONS=355.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8358
[RTN] fl/ckpt > sem melhora: AP atual=0.8919, melhor=0.8996 (rodada 20)
[RTN] fl/srv > rodada 27/30 concluida em 46s; loss_treino=0.7512, F1_val=0.8169, AP_VOC_val=0.8919
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7651 (classification=0.3982, bbox_regression=0.3669), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7271, LOSS_CLASSIFICATION=0.3629, LOSS_BBOX_REGRESSION=0.3642, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2546 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2546 MiB, RAM pico=5690 MiB, energia GPU=1408 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.7849 (classification=0.4254, bbox_regression=0.3595), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8697, LOSS_CLASSIFICATION=0.4964, LOSS_BBOX_REGRESSION=0.3732, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 28 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2588 MiB, RAM pico=5702 MiB, energia GPU=1312 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.7449 (classification=0.3844, bbox_regression=0.3605), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.8274 (classification=0.4337, bbox_regression=0.3937), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8163, LOSS_CLASSIFICATION=0.4382, LOSS_BBOX_REGRESSION=0.3780, BOXES=5800.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 28 cliente 2: treino=11.2s (11.2s/epoca), VRAM pico=2634 MiB, RAM pico=5696 MiB, energia GPU=2272 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.5365 (classification=0.2302, bbox_regression=0.3063), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.6042 (classification=0.2822, bbox_regression=0.3220), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6588, LOSS_CLASSIFICATION=0.3426, LOSS_BBOX_REGRESSION=0.3161, BOXES=781.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2526 MiB
[RTN] tracker > rodada 28 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2526 MiB, RAM pico=5614 MiB, energia GPU=2041 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=0.6177 (classification=0.2753, bbox_regression=0.3424), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.8046 (classification=0.4409, bbox_regression=0.3637), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7165, LOSS_CLASSIFICATION=0.3704, LOSS_BBOX_REGRESSION=0.3461, BOXES=3207.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2649 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2649 MiB, RAM pico=5685 MiB, energia GPU=2038 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.04s, RAM pico=5402 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=40.77 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 28: PRECISION=0.7736, RECALL=0.8824, F1=0.8244, AP_TESE=0.8170, AP_VOC=0.8918, AP50=0.6447, F1_IOU50=0.6840, THRESHOLD=0.5000, PREDICTIONS=349.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8408
[RTN] fl/ckpt > sem melhora: AP atual=0.8918, melhor=0.8996 (rodada 20)
[RTN] fl/srv > rodada 28/30 concluida em 47s; loss_treino=0.7505, F1_val=0.8244, AP_VOC_val=0.8918
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.7852 (classification=0.4102, bbox_regression=0.3750), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7330, LOSS_CLASSIFICATION=0.3673, LOSS_BBOX_REGRESSION=0.3657, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2546 MiB
[RTN] tracker > rodada 29 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2546 MiB, RAM pico=5676 MiB, energia GPU=1357 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=1.3723 (classification=0.9747, bbox_regression=0.3976), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8977, LOSS_CLASSIFICATION=0.5244, LOSS_BBOX_REGRESSION=0.3732, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2590 MiB
[RTN] tracker > rodada 29 cliente 1: treino=6.5s (6.5s/epoca), VRAM pico=2590 MiB, RAM pico=5654 MiB, energia GPU=1341 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.7988 (classification=0.4328, bbox_regression=0.3660), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.5772 (classification=0.3112, bbox_regression=0.2660), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8197, LOSS_CLASSIFICATION=0.4454, LOSS_BBOX_REGRESSION=0.3743, BOXES=5729.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 29 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2636 MiB, RAM pico=5680 MiB, energia GPU=2211 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=0.7341 (classification=0.3677, bbox_regression=0.3664), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.4663 (classification=0.1573, bbox_regression=0.3090), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6803, LOSS_CLASSIFICATION=0.3568, LOSS_BBOX_REGRESSION=0.3236, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2523 MiB
[RTN] tracker > rodada 29 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2523 MiB, RAM pico=5634 MiB, energia GPU=2062 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.6796 (classification=0.3155, bbox_regression=0.3641), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.6945 (classification=0.3492, bbox_regression=0.3452), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6742, LOSS_CLASSIFICATION=0.3271, LOSS_BBOX_REGRESSION=0.3470, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 29 cliente 4: treino=9.9s (9.9s/epoca), VRAM pico=2643 MiB, RAM pico=5639 MiB, energia GPU=2051 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.04s, RAM pico=5389 MiB (+30; modelos em memoria=972 MiB), comunicacao acumulada=42.23 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 29: PRECISION=0.7759, RECALL=0.8824, F1=0.8257, AP_TESE=0.8148, AP_VOC=0.8928, AP50=0.6357, F1_IOU50=0.6881, THRESHOLD=0.5000, PREDICTIONS=348.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8399
[RTN] fl/ckpt > sem melhora: AP atual=0.8928, melhor=0.8996 (rodada 20)
[RTN] fl/srv > rodada 29/30 concluida em 47s; loss_treino=0.7517, F1_val=0.8257, AP_VOC_val=0.8928
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.7737 (classification=0.3845, bbox_regression=0.3892), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7387, LOSS_CLASSIFICATION=0.3728, LOSS_BBOX_REGRESSION=0.3659, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2547 MiB
[RTN] tracker > rodada 30 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5680 MiB, energia GPU=1356 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9570 (classification=0.5725, bbox_regression=0.3845), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8804, LOSS_CLASSIFICATION=0.5079, LOSS_BBOX_REGRESSION=0.3726, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 30 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5662 MiB, energia GPU=1305 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.6539 (classification=0.2972, bbox_regression=0.3568), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.7573 (classification=0.3482, bbox_regression=0.4091), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8218, LOSS_CLASSIFICATION=0.4430, LOSS_BBOX_REGRESSION=0.3788, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2633 MiB
[RTN] tracker > rodada 30 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2633 MiB, RAM pico=5672 MiB, energia GPU=2218 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.4705 (classification=0.1940, bbox_regression=0.2765), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.5328 (classification=0.2556, bbox_regression=0.2772), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7293, LOSS_CLASSIFICATION=0.4155, LOSS_BBOX_REGRESSION=0.3137, BOXES=853.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 30 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2522 MiB, RAM pico=5582 MiB, energia GPU=2082 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.6642 (classification=0.3160, bbox_regression=0.3482), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.7487 (classification=0.3752, bbox_regression=0.3735), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6970, LOSS_CLASSIFICATION=0.3476, LOSS_BBOX_REGRESSION=0.3494, BOXES=3208.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2634 MiB, RAM pico=5612 MiB, energia GPU=1978 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.04s, RAM pico=5389 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=43.69 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 30: PRECISION=0.7670, RECALL=0.8824, F1=0.8207, AP_TESE=0.8125, AP_VOC=0.8895, AP50=0.6442, F1_IOU50=0.6869, THRESHOLD=0.5000, PREDICTIONS=352.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8346
[RTN] fl/ckpt > sem melhora: AP atual=0.8895, melhor=0.8996 (rodada 20)
[RTN] fl/srv > rodada 30/30 concluida em 46s; loss_treino=0.7675, F1_val=0.8207, AP_VOC_val=0.8895
[RTN] OK: treino federado (fedavg) | 1394.4s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 20 com limiar 0.55
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=23, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=42, acertos(IoU 0.1)=34
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=17, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=24, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=55, acertos(IoU 0.1)=38
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 18/40: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=19, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste 19/40: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 20/40: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 21/40: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste 22/40: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 23/40: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste 24/40: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 25/40: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 26/40: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 27/40: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=14, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=29, acertos(IoU 0.1)=24
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=24, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=24, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8426, RECALL=0.8893, F1=0.8653, AP_TESE=0.8502, AP_VOC=0.9224, AP50=0.6863, F1_IOU50=0.7401, THRESHOLD=0.5000, PREDICTIONS=648.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.55 (escolhido na validacao): PRECISION=0.8571, RECALL=0.8599, F1=0.8585, AP_TESE=0.8255, AP_VOC=0.9224, AP50=0.6863, F1_IOU50=0.7350, THRESHOLD=0.5500, PREDICTIONS=616.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.027s +- 0.004s, RAM +0 MiB (modelos em memoria=972 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.056s +- 0.001s, RAM +116 MiB (modelos em memoria=1667 MiB)
[RTN] OK: escalabilidade da agregacao | 0.8s
[codecarbon WARNING @ 10:33:22] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.69 GB (download 21.84 + upload 21.84) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.7 s |
[RTN] tracker > | tempo medio por epoca local | 8.7 s |
[RTN] tracker > | pico de VRAM num cliente | 2653 MiB |
[RTN] tracker > | pico de RAM (processo) | 5720 MiB |
[RTN] tracker > | energia da GPU nos clientes | 74.7 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.04 s |
[RTN] tracker > | pico de RAM na agregacao | +136 MiB medidos; 972 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.027, 10: 0.056 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 46: ok em 0.39 h
[RTN] sementes > fim: 5/5 ok
