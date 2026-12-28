[RTN] sementes > 5 sementes [42, 43, 44, 45, 46], split fixo=42, saida=/output/seed_<s>
[RTN] sementes > ===== semente 42 (1/5) =====
[RTN] rtn/run > experimento federado: retinanet-fednova
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fednova-3/input codigo=/nfs/tmp/bernardozschaber/fednova-3/input output=/output/seed_42
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fednova', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_42', 'RETINA_SEED': '42', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=42, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fednova-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 58 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fednova-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fednova-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fednova-3/input/Dataset/Annotation.csv (113694 bytes)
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
[RTN] OK: validar e carregar as imagens anotadas | 7.0s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.2s
[RTN] OK: construcao do Dataset | 7.2s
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
[RTN] OK: carregar o detector e o backbone ResNet-50 | 16.7s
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
[RTN] fl/srv > estrategia=fednova; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.6 MB (362/362 tensores; BatchNorm: 265 tensores, agregados)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.5s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 08:44:15] offline tracker init
[codecarbon WARNING @ 08:44:15] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fednova-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_42/tracker
[RTN] OK: montar servidor e clientes | 19.7s
[RTN] INICIO: treino federado (fednova)
[RTN] fl/srv > INICIO: fednova, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[19, 18, 12, 14]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fednova-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.5871 (classification=1.9732, bbox_regression=0.6139), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.4706, LOSS_CLASSIFICATION=1.8583, LOSS_BBOX_REGRESSION=0.6123, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2548 MiB
[RTN] tracker > rodada 1 cliente 0: treino=7.8s (7.8s/epoca), VRAM pico=2548 MiB, RAM pico=3380 MiB, energia GPU=1583 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[20, 20, 12, 4]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=3.0221 (classification=2.4319, bbox_regression=0.5902), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.7438, LOSS_CLASSIFICATION=2.1468, LOSS_BBOX_REGRESSION=0.5969, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2587 MiB
[RTN] tracker > rodada 1 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2587 MiB, RAM pico=3432 MiB, energia GPU=1173 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[0, 3, 9, 26]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.4491 (classification=1.8689, bbox_regression=0.5802), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=1.9782 (classification=1.4149, bbox_regression=0.5633), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.5343, LOSS_CLASSIFICATION=1.9411, LOSS_BBOX_REGRESSION=0.5932, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2633 MiB
[RTN] tracker > rodada 1 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2633 MiB, RAM pico=3548 MiB, energia GPU=2210 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[1, 2, 2, 13]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=2.6367 (classification=2.0337, bbox_regression=0.6030), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.4660 (classification=1.8578, bbox_regression=0.6082), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.9626, LOSS_CLASSIFICATION=2.3780, LOSS_BBOX_REGRESSION=0.5847, BOXES=850.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2533 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2533 MiB, RAM pico=3646 MiB, energia GPU=2036 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[28, 10, 4, 2]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=3.1310 (classification=2.5120, bbox_regression=0.6190), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=2.2839 (classification=1.6722, bbox_regression=0.6118), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.5806, LOSS_CLASSIFICATION=1.9706, LOSS_BBOX_REGRESSION=0.6100, BOXES=3209.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2646 MiB
[RTN] tracker > rodada 1 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2646 MiB, RAM pico=3917 MiB, energia GPU=1959 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.10s, RAM pico=3960 MiB (+187; modelos em memoria=972 MiB), comunicacao acumulada=1.46 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=3, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=5, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] fl/valid > rodada 1: PRECISION=0.4032, RECALL=0.0817, F1=0.1359, AP_TESE=0.0389, AP_VOC=0.2404, AP50=0.0429, F1_IOU50=0.0543, THRESHOLD=0.5000, PREDICTIONS=62.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.3000, F1_BEST_THRESHOLD=0.3235
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.2404 na rodada 1; limiar escolhido=0.30
[RTN] fl/srv > rodada 1/30 concluida em 48s; loss_treino=2.6653, F1_val=0.1359, AP_VOC_val=0.2404
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.2771 (classification=0.6709, bbox_regression=0.6061), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.3753, LOSS_CLASSIFICATION=0.7759, LOSS_BBOX_REGRESSION=0.5994, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2546 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2546 MiB, RAM pico=4701 MiB, energia GPU=1359 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.5509 (classification=0.9623, bbox_regression=0.5886), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.5960, LOSS_CLASSIFICATION=1.0107, LOSS_BBOX_REGRESSION=0.5853, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2585 MiB
[RTN] tracker > rodada 2 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2585 MiB, RAM pico=4604 MiB, energia GPU=1210 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.8641 (classification=1.2803, bbox_regression=0.5838), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=4.5406 (classification=4.1224, bbox_regression=0.4182), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.8780, LOSS_CLASSIFICATION=1.3116, LOSS_BBOX_REGRESSION=0.5664, BOXES=5752.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2640 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2640 MiB, RAM pico=4739 MiB, energia GPU=2215 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=2.0133 (classification=1.4237, bbox_regression=0.5896), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=1.6712 (classification=1.0303, bbox_regression=0.6409), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.0559, LOSS_CLASSIFICATION=1.4773, LOSS_BBOX_REGRESSION=0.5786, BOXES=863.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2519 MiB
[RTN] tracker > rodada 2 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2519 MiB, RAM pico=4899 MiB, energia GPU=2095 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=1.8423 (classification=1.2435, bbox_regression=0.5987), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=3.4623 (classification=3.0414, bbox_regression=0.4209), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.9996, LOSS_CLASSIFICATION=1.4143, LOSS_BBOX_REGRESSION=0.5853, BOXES=3202.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2645 MiB
[RTN] tracker > rodada 2 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2645 MiB, RAM pico=5045 MiB, energia GPU=2005 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.10s, RAM pico=5114 MiB (+189; modelos em memoria=972 MiB), comunicacao acumulada=2.91 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=40, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=23, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=34, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=75, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=21, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=34, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=28, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=19, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=75, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=35, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=40, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=54, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=58, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=54, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=25, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=95, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=17
[RTN] fl/valid > rodada 2: PRECISION=0.2811, RECALL=0.7092, F1=0.4026, AP_TESE=0.4099, AP_VOC=0.5321, AP50=0.1787, F1_IOU50=0.2041, THRESHOLD=0.5000, PREDICTIONS=772.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.8000, F1_BEST_THRESHOLD=0.5265
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.2404 -> 0.5321 na rodada 2; limiar escolhido=0.80
[RTN] fl/srv > rodada 2/30 concluida em 46s; loss_treino=1.8329, F1_val=0.4026, AP_VOC_val=0.5321
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.2306 (classification=0.6705, bbox_regression=0.5602), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1248, LOSS_CLASSIFICATION=0.5578, LOSS_BBOX_REGRESSION=0.5670, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2548 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5521 MiB, energia GPU=1350 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
/nfs/tmp/bernardozschaber/fednova-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.3461 (classification=0.7710, bbox_regression=0.5751), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.3849, LOSS_CLASSIFICATION=0.8196, LOSS_BBOX_REGRESSION=0.5654, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2588 MiB
[RTN] tracker > rodada 3 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2588 MiB, RAM pico=5514 MiB, energia GPU=1246 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=1.5009 (classification=0.9358, bbox_regression=0.5651), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.3877 (classification=0.8523, bbox_regression=0.5354), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.5245, LOSS_CLASSIFICATION=0.9792, LOSS_BBOX_REGRESSION=0.5453, BOXES=5798.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2637 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2637 MiB, RAM pico=5478 MiB, energia GPU=2177 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=1.8042 (classification=1.2469, bbox_regression=0.5573), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=1.2767 (classification=0.6938, bbox_regression=0.5829), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.6918, LOSS_CLASSIFICATION=1.1459, LOSS_BBOX_REGRESSION=0.5458, BOXES=863.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2526 MiB
[RTN] tracker > rodada 3 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2526 MiB, RAM pico=5469 MiB, energia GPU=2074 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.3772 (classification=0.7992, bbox_regression=0.5780), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.0455 (classification=0.4954, bbox_regression=0.5501), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.3387, LOSS_CLASSIFICATION=0.7716, LOSS_BBOX_REGRESSION=0.5671, BOXES=3191.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2638 MiB
[RTN] tracker > rodada 3 cliente 4: treino=10.1s (10.1s/epoca), VRAM pico=2638 MiB, RAM pico=5464 MiB, energia GPU=2081 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.13s, RAM pico=5405 MiB (+172; modelos em memoria=972 MiB), comunicacao acumulada=4.37 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=30, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=23, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=40, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=21, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=20, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=25, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=29, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=51, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=14, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=30, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=30, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=50, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=28, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=24, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=72, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] fl/valid > rodada 3: PRECISION=0.4217, RECALL=0.7745, F1=0.5461, AP_TESE=0.5673, AP_VOC=0.6708, AP50=0.2571, F1_IOU50=0.3157, THRESHOLD=0.5000, PREDICTIONS=562.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.7000, F1_BEST_THRESHOLD=0.6106
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.5321 -> 0.6708 na rodada 3; limiar escolhido=0.70
[RTN] fl/srv > rodada 3/30 concluida em 46s; loss_treino=1.4433, F1_val=0.5461, AP_VOC_val=0.6708
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=1.0391 (classification=0.5011, bbox_regression=0.5380), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0930, LOSS_CLASSIFICATION=0.5588, LOSS_BBOX_REGRESSION=0.5342, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2548 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5819 MiB, energia GPU=1293 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.0533 (classification=0.5202, bbox_regression=0.5331), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2024, LOSS_CLASSIFICATION=0.6615, LOSS_BBOX_REGRESSION=0.5409, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 4 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5730 MiB, energia GPU=1283 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.4406 (classification=0.9086, bbox_regression=0.5319), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.1633 (classification=0.6379, bbox_regression=0.5255), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2614, LOSS_CLASSIFICATION=0.7351, LOSS_BBOX_REGRESSION=0.5263, BOXES=5799.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2639 MiB
[RTN] tracker > rodada 4 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2639 MiB, RAM pico=5792 MiB, energia GPU=2317 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=1.2109 (classification=0.6714, bbox_regression=0.5395), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=0.8646 (classification=0.3281, bbox_regression=0.5365), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.4189, LOSS_CLASSIFICATION=0.9116, LOSS_BBOX_REGRESSION=0.5073, BOXES=812.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2523 MiB
[RTN] tracker > rodada 4 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2523 MiB, RAM pico=5744 MiB, energia GPU=2133 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.1636 (classification=0.6321, bbox_regression=0.5314), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=1.4459 (classification=0.9219, bbox_regression=0.5240), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.4817, LOSS_CLASSIFICATION=0.9603, LOSS_BBOX_REGRESSION=0.5213, BOXES=3226.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2647 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2647 MiB, RAM pico=5808 MiB, energia GPU=2030 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.12s, RAM pico=5407 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=5.82 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=19, acertos(IoU 0.1)=15
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=30, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=30, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=19, acertos(IoU 0.1)=18
[RTN] fl/valid > rodada 4: PRECISION=0.7391, RECALL=0.7222, F1=0.7306, AP_TESE=0.6226, AP_VOC=0.7745, AP50=0.2412, F1_IOU50=0.4099, THRESHOLD=0.5000, PREDICTIONS=299.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.7306
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6708 -> 0.7745 na rodada 4; limiar escolhido=0.50
[RTN] fl/srv > rodada 4/30 concluida em 47s; loss_treino=1.3144, F1_val=0.7306, AP_VOC_val=0.7745
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=0.9622 (classification=0.4592, bbox_regression=0.5030), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9687, LOSS_CLASSIFICATION=0.4635, LOSS_BBOX_REGRESSION=0.5052, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 5 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2548 MiB, RAM pico=5857 MiB, energia GPU=1333 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=1.2875 (classification=0.7599, bbox_regression=0.5276), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1709, LOSS_CLASSIFICATION=0.6484, LOSS_BBOX_REGRESSION=0.5225, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2590 MiB
[RTN] tracker > rodada 5 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5797 MiB, energia GPU=1287 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.3105 (classification=0.7878, bbox_regression=0.5226), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.2501 (classification=0.7386, bbox_regression=0.5116), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.2023, LOSS_CLASSIFICATION=0.6947, LOSS_BBOX_REGRESSION=0.5076, BOXES=5828.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2634 MiB
[RTN] tracker > rodada 5 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2634 MiB, RAM pico=5798 MiB, energia GPU=2313 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=1.1414 (classification=0.6404, bbox_regression=0.5010), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=1.6925 (classification=1.2668, bbox_regression=0.4256), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.0461, LOSS_CLASSIFICATION=0.5805, LOSS_BBOX_REGRESSION=0.4656, BOXES=828.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2527 MiB
[RTN] tracker > rodada 5 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2527 MiB, RAM pico=5706 MiB, energia GPU=2137 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=0.9871 (classification=0.5046, bbox_regression=0.4825), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=1.0534 (classification=0.5577, bbox_regression=0.4956), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1746, LOSS_CLASSIFICATION=0.6757, LOSS_BBOX_REGRESSION=0.4989, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2647 MiB
[RTN] tracker > rodada 5 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2647 MiB, RAM pico=5724 MiB, energia GPU=2043 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.12s, RAM pico=5406 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=7.28 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=27, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=33, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=33, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=20, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=29, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=13, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=42, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=25
[RTN] fl/valid > rodada 5: PRECISION=0.6462, RECALL=0.8595, F1=0.7377, AP_TESE=0.7593, AP_VOC=0.8355, AP50=0.3502, F1_IOU50=0.4684, THRESHOLD=0.5000, PREDICTIONS=407.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.7806
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7745 -> 0.8355 na rodada 5; limiar escolhido=0.60
[RTN] fl/srv > rodada 5/30 concluida em 48s; loss_treino=1.1194, F1_val=0.7377, AP_VOC_val=0.8355
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=0.8751 (classification=0.3867, bbox_regression=0.4884), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.8987, LOSS_CLASSIFICATION=0.4187, LOSS_BBOX_REGRESSION=0.4800, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 6 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5784 MiB, energia GPU=1414 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=1.0468 (classification=0.5539, bbox_regression=0.4928), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1206, LOSS_CLASSIFICATION=0.6207, LOSS_BBOX_REGRESSION=0.4998, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 6 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5739 MiB, energia GPU=1271 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=0.9110 (classification=0.4340, bbox_regression=0.4770), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.1475 (classification=0.6634, bbox_regression=0.4842), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1885, LOSS_CLASSIFICATION=0.7026, LOSS_BBOX_REGRESSION=0.4860, BOXES=5805.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2639 MiB, RAM pico=5759 MiB, energia GPU=2268 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=1.1755 (classification=0.6796, bbox_regression=0.4960), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=0.9184 (classification=0.4382, bbox_regression=0.4802), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1250, LOSS_CLASSIFICATION=0.6794, LOSS_BBOX_REGRESSION=0.4456, BOXES=830.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2528 MiB
[RTN] tracker > rodada 6 cliente 3: treino=10.3s (10.3s/epoca), VRAM pico=2528 MiB, RAM pico=5826 MiB, energia GPU=2156 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=0.9713 (classification=0.5063, bbox_regression=0.4650), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=0.9335 (classification=0.4629, bbox_regression=0.4706), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0538, LOSS_CLASSIFICATION=0.5735, LOSS_BBOX_REGRESSION=0.4803, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2652 MiB, RAM pico=5684 MiB, energia GPU=1963 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.12s, RAM pico=5361 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=8.74 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=23, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=32, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=38, acertos(IoU 0.1)=25
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=34, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=23, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=48, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=28, acertos(IoU 0.1)=24
[RTN] fl/valid > rodada 6: PRECISION=0.6917, RECALL=0.8431, F1=0.7599, AP_TESE=0.7401, AP_VOC=0.8315, AP50=0.4319, F1_IOU50=0.5331, THRESHOLD=0.5000, PREDICTIONS=373.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.7719
[RTN] fl/ckpt > sem melhora: AP atual=0.8315, melhor=0.8355 (rodada 5)
[RTN] fl/srv > rodada 6/30 concluida em 47s; loss_treino=1.0903, F1_val=0.7599, AP_VOC_val=0.8315
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.8326 (classification=0.3898, bbox_regression=0.4427), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8549, LOSS_CLASSIFICATION=0.4021, LOSS_BBOX_REGRESSION=0.4528, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5779 MiB, energia GPU=1427 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=0.9474 (classification=0.4705, bbox_regression=0.4769), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0435, LOSS_CLASSIFICATION=0.5669, LOSS_BBOX_REGRESSION=0.4766, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 7 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5763 MiB, energia GPU=1281 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=0.9790 (classification=0.5046, bbox_regression=0.4744), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=0.9675 (classification=0.4995, bbox_regression=0.4680), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0263, LOSS_CLASSIFICATION=0.5607, LOSS_BBOX_REGRESSION=0.4656, BOXES=5789.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 7 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2638 MiB, RAM pico=5755 MiB, energia GPU=2316 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=0.7800 (classification=0.3236, bbox_regression=0.4565), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=0.8167 (classification=0.3818, bbox_regression=0.4349), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9973, LOSS_CLASSIFICATION=0.5811, LOSS_BBOX_REGRESSION=0.4162, BOXES=837.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 7 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5742 MiB, energia GPU=2089 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=0.9003 (classification=0.4423, bbox_regression=0.4580), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=1.2822 (classification=0.8442, bbox_regression=0.4380), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9005, LOSS_CLASSIFICATION=0.4489, LOSS_BBOX_REGRESSION=0.4516, BOXES=3235.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2645 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2645 MiB, RAM pico=5695 MiB, energia GPU=1977 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.12s, RAM pico=5362 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=10.19 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=34, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] fl/valid > rodada 7: PRECISION=0.7697, RECALL=0.8627, F1=0.8136, AP_TESE=0.7915, AP_VOC=0.8594, AP50=0.4692, F1_IOU50=0.5886, THRESHOLD=0.5000, PREDICTIONS=343.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8191
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8355 -> 0.8594 na rodada 7; limiar escolhido=0.60
[RTN] fl/srv > rodada 7/30 concluida em 47s; loss_treino=0.9678, F1_val=0.8136, AP_VOC_val=0.8594
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.7832 (classification=0.3445, bbox_regression=0.4386), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8184, LOSS_CLASSIFICATION=0.3865, LOSS_BBOX_REGRESSION=0.4319, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 8 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5796 MiB, energia GPU=1413 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=0.8928 (classification=0.4458, bbox_regression=0.4470), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0208, LOSS_CLASSIFICATION=0.5641, LOSS_BBOX_REGRESSION=0.4567, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 8 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5768 MiB, energia GPU=1298 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=1.0647 (classification=0.5963, bbox_regression=0.4685), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=1.0363 (classification=0.5903, bbox_regression=0.4459), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0158, LOSS_CLASSIFICATION=0.5637, LOSS_BBOX_REGRESSION=0.4521, BOXES=5810.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2637 MiB
[RTN] tracker > rodada 8 cliente 2: treino=11.3s (11.3s/epoca), VRAM pico=2637 MiB, RAM pico=5879 MiB, energia GPU=2353 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=0.9213 (classification=0.4931, bbox_regression=0.4283), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.7864 (classification=0.3735, bbox_regression=0.4128), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9489, LOSS_CLASSIFICATION=0.5529, LOSS_BBOX_REGRESSION=0.3960, BOXES=815.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2521 MiB
[RTN] tracker > rodada 8 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2521 MiB, RAM pico=5708 MiB, energia GPU=2107 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=0.7636 (classification=0.3322, bbox_regression=0.4314), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=0.9580 (classification=0.5553, bbox_regression=0.4027), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8632, LOSS_CLASSIFICATION=0.4393, LOSS_BBOX_REGRESSION=0.4239, BOXES=3239.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 8 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2652 MiB, RAM pico=5762 MiB, energia GPU=1967 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.12s, RAM pico=5361 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=11.65 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=34, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=25
[RTN] fl/valid > rodada 8: PRECISION=0.7706, RECALL=0.8562, F1=0.8111, AP_TESE=0.7930, AP_VOC=0.8822, AP50=0.5231, F1_IOU50=0.6130, THRESHOLD=0.5000, PREDICTIONS=340.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8284
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8594 -> 0.8822 na rodada 8; limiar escolhido=0.55
[RTN] fl/srv > rodada 8/30 concluida em 48s; loss_treino=0.9368, F1_val=0.8111, AP_VOC_val=0.8822
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.7710 (classification=0.3573, bbox_regression=0.4137), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.7974, LOSS_CLASSIFICATION=0.3818, LOSS_BBOX_REGRESSION=0.4157, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5784 MiB, energia GPU=1381 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=0.9777 (classification=0.5423, bbox_regression=0.4353), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9876, LOSS_CLASSIFICATION=0.5504, LOSS_BBOX_REGRESSION=0.4372, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 9 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5789 MiB, energia GPU=1290 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=1.0768 (classification=0.6098, bbox_regression=0.4671), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=0.9950 (classification=0.5551, bbox_regression=0.4398), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=1.0396, LOSS_CLASSIFICATION=0.6043, LOSS_BBOX_REGRESSION=0.4353, BOXES=5768.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 9 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2639 MiB, RAM pico=5754 MiB, energia GPU=2296 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=0.7718 (classification=0.3923, bbox_regression=0.3795), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=2.0953 (classification=1.7950, bbox_regression=0.3003), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9038, LOSS_CLASSIFICATION=0.5228, LOSS_BBOX_REGRESSION=0.3810, BOXES=837.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2525 MiB
[RTN] tracker > rodada 9 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2525 MiB, RAM pico=5761 MiB, energia GPU=2062 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=0.7894 (classification=0.3867, bbox_regression=0.4027), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=0.7932 (classification=0.3743, bbox_regression=0.4189), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8879, LOSS_CLASSIFICATION=0.4814, LOSS_BBOX_REGRESSION=0.4065, BOXES=3206.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2641 MiB, RAM pico=5764 MiB, energia GPU=1994 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.11s, RAM pico=5382 MiB (+30; modelos em memoria=972 MiB), comunicacao acumulada=13.11 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=50, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=56, acertos(IoU 0.1)=35
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=31, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=18, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=41, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 9: PRECISION=0.6846, RECALL=0.9150, F1=0.7832, AP_TESE=0.8269, AP_VOC=0.8766, AP50=0.5281, F1_IOU50=0.5958, THRESHOLD=0.5000, PREDICTIONS=409.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8266
[RTN] fl/ckpt > sem melhora: AP atual=0.8766, melhor=0.8822 (rodada 8)
[RTN] fl/srv > rodada 9/30 concluida em 47s; loss_treino=0.9298, F1_val=0.7832, AP_VOC_val=0.8766
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.7316 (classification=0.3444, bbox_regression=0.3872), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7670, LOSS_CLASSIFICATION=0.3645, LOSS_BBOX_REGRESSION=0.4025, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5842 MiB, energia GPU=1510 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=0.9564 (classification=0.5254, bbox_regression=0.4310), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9471, LOSS_CLASSIFICATION=0.5241, LOSS_BBOX_REGRESSION=0.4229, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2588 MiB
[RTN] tracker > rodada 10 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2588 MiB, RAM pico=5814 MiB, energia GPU=1399 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=0.9349 (classification=0.5501, bbox_regression=0.3848), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=0.8481 (classification=0.4196, bbox_regression=0.4284), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9988, LOSS_CLASSIFICATION=0.5708, LOSS_BBOX_REGRESSION=0.4279, BOXES=5783.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2642 MiB
[RTN] tracker > rodada 10 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2642 MiB, RAM pico=5817 MiB, energia GPU=2398 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.8502 (classification=0.4344, bbox_regression=0.4158), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.6954 (classification=0.4071, bbox_regression=0.2882), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7711, LOSS_CLASSIFICATION=0.3996, LOSS_BBOX_REGRESSION=0.3715, BOXES=869.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2521 MiB
[RTN] tracker > rodada 10 cliente 3: treino=10.4s (10.4s/epoca), VRAM pico=2521 MiB, RAM pico=5698 MiB, energia GPU=2279 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=1.0752 (classification=0.6473, bbox_regression=0.4279), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.5635 (classification=0.2237, bbox_regression=0.3399), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8250, LOSS_CLASSIFICATION=0.4270, LOSS_BBOX_REGRESSION=0.3980, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2642 MiB, RAM pico=5749 MiB, energia GPU=2104 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.11s, RAM pico=5377 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=14.56 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=32, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=37, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 10: PRECISION=0.8185, RECALL=0.8399, F1=0.8290, AP_TESE=0.7630, AP_VOC=0.8576, AP50=0.4510, F1_IOU50=0.5839, THRESHOLD=0.5000, PREDICTIONS=314.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8290
[RTN] fl/ckpt > sem melhora: AP atual=0.8576, melhor=0.8822 (rodada 8)
[RTN] fl/srv > rodada 10/30 concluida em 48s; loss_treino=0.8639, F1_val=0.8290, AP_VOC_val=0.8576
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.7895 (classification=0.3928, bbox_regression=0.3967), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7547, LOSS_CLASSIFICATION=0.3609, LOSS_BBOX_REGRESSION=0.3938, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2547 MiB, RAM pico=5815 MiB, energia GPU=1573 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=1.1582 (classification=0.7194, bbox_regression=0.4388), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9246, LOSS_CLASSIFICATION=0.5162, LOSS_BBOX_REGRESSION=0.4084, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 11 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2588 MiB, RAM pico=5801 MiB, energia GPU=1379 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.9538 (classification=0.5270, bbox_regression=0.4267), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=1.1476 (classification=0.8014, bbox_regression=0.3462), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9610, LOSS_CLASSIFICATION=0.5443, LOSS_BBOX_REGRESSION=0.4167, BOXES=5737.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2636 MiB
[RTN] tracker > rodada 11 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2636 MiB, RAM pico=5812 MiB, energia GPU=2396 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.6001 (classification=0.3182, bbox_regression=0.2820), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=0.9095 (classification=0.5513, bbox_regression=0.3582), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8072, LOSS_CLASSIFICATION=0.4589, LOSS_BBOX_REGRESSION=0.3483, BOXES=791.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 11 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5766 MiB, energia GPU=2163 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=0.9195 (classification=0.5557, bbox_regression=0.3638), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=0.6462 (classification=0.3144, bbox_regression=0.3319), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8898, LOSS_CLASSIFICATION=0.4984, LOSS_BBOX_REGRESSION=0.3914, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2648 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2648 MiB, RAM pico=5801 MiB, energia GPU=2129 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.11s, RAM pico=5384 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=16.02 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 11: PRECISION=0.8006, RECALL=0.8529, F1=0.8259, AP_TESE=0.7926, AP_VOC=0.8848, AP50=0.5649, F1_IOU50=0.6582, THRESHOLD=0.5000, PREDICTIONS=326.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8292
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8822 -> 0.8848 na rodada 11; limiar escolhido=0.55
[RTN] fl/srv > rodada 11/30 concluida em 47s; loss_treino=0.8725, F1_val=0.8259, AP_VOC_val=0.8848
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.7291 (classification=0.3488, bbox_regression=0.3804), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7516, LOSS_CLASSIFICATION=0.3655, LOSS_BBOX_REGRESSION=0.3861, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 12 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5764 MiB, energia GPU=1488 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.8815 (classification=0.4881, bbox_regression=0.3933), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9128, LOSS_CLASSIFICATION=0.5113, LOSS_BBOX_REGRESSION=0.4015, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2588 MiB
[RTN] tracker > rodada 12 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2588 MiB, RAM pico=5745 MiB, energia GPU=1369 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=0.7126 (classification=0.3171, bbox_regression=0.3955), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=0.9677 (classification=0.5377, bbox_regression=0.4300), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9273, LOSS_CLASSIFICATION=0.5167, LOSS_BBOX_REGRESSION=0.4106, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 12 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2638 MiB, RAM pico=5755 MiB, energia GPU=2507 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.5891 (classification=0.2579, bbox_regression=0.3312), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=0.5645 (classification=0.2207, bbox_regression=0.3438), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.8337, LOSS_CLASSIFICATION=0.4827, LOSS_BBOX_REGRESSION=0.3510, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 12 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2524 MiB, RAM pico=5734 MiB, energia GPU=2172 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.7511 (classification=0.3463, bbox_regression=0.4047), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=0.8053 (classification=0.4175, bbox_regression=0.3878), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.8013, LOSS_CLASSIFICATION=0.4265, LOSS_BBOX_REGRESSION=0.3749, BOXES=3198.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2643 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2643 MiB, RAM pico=5681 MiB, energia GPU=2170 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.11s, RAM pico=5344 MiB (+14; modelos em memoria=972 MiB), comunicacao acumulada=17.47 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 12: PRECISION=0.8182, RECALL=0.8529, F1=0.8352, AP_TESE=0.7833, AP_VOC=0.8719, AP50=0.5799, F1_IOU50=0.6752, THRESHOLD=0.5000, PREDICTIONS=319.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8352
[RTN] fl/ckpt > sem melhora: AP atual=0.8719, melhor=0.8848 (rodada 11)
[RTN] fl/srv > rodada 12/30 concluida em 47s; loss_treino=0.8484, F1_val=0.8352, AP_VOC_val=0.8719
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.7190 (classification=0.3490, bbox_regression=0.3700), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7417, LOSS_CLASSIFICATION=0.3581, LOSS_BBOX_REGRESSION=0.3836, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 13 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5781 MiB, energia GPU=1570 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=0.7264 (classification=0.3502, bbox_regression=0.3762), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8931, LOSS_CLASSIFICATION=0.5014, LOSS_BBOX_REGRESSION=0.3917, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 13 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5739 MiB, energia GPU=1377 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.9452 (classification=0.5251, bbox_regression=0.4201), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.8024 (classification=0.4065, bbox_regression=0.3960), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8938, LOSS_CLASSIFICATION=0.4875, LOSS_BBOX_REGRESSION=0.4064, BOXES=5808.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 13 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2638 MiB, RAM pico=5754 MiB, energia GPU=2475 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=0.9324 (classification=0.5241, bbox_regression=0.4083), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.9374 (classification=0.5767, bbox_regression=0.3607), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7872, LOSS_CLASSIFICATION=0.4431, LOSS_BBOX_REGRESSION=0.3440, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2526 MiB
[RTN] tracker > rodada 13 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2526 MiB, RAM pico=5733 MiB, energia GPU=2248 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.7272 (classification=0.3382, bbox_regression=0.3890), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.7352 (classification=0.3803, bbox_regression=0.3549), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8824, LOSS_CLASSIFICATION=0.5121, LOSS_BBOX_REGRESSION=0.3703, BOXES=3212.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2651 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2651 MiB, RAM pico=5750 MiB, energia GPU=2164 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.11s, RAM pico=5377 MiB (+33; modelos em memoria=972 MiB), comunicacao acumulada=18.93 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=45, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 13: PRECISION=0.7405, RECALL=0.8954, F1=0.8107, AP_TESE=0.8232, AP_VOC=0.8852, AP50=0.5850, F1_IOU50=0.6538, THRESHOLD=0.5000, PREDICTIONS=370.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8239
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8848 -> 0.8852 na rodada 13; limiar escolhido=0.55
[RTN] fl/srv > rodada 13/30 concluida em 48s; loss_treino=0.8429, F1_val=0.8107, AP_VOC_val=0.8852
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.7254 (classification=0.3572, bbox_regression=0.3682), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7265, LOSS_CLASSIFICATION=0.3510, LOSS_BBOX_REGRESSION=0.3755, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2547 MiB
[RTN] tracker > rodada 14 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2547 MiB, RAM pico=5801 MiB, energia GPU=1527 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=0.7529 (classification=0.3887, bbox_regression=0.3642), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8668, LOSS_CLASSIFICATION=0.4804, LOSS_BBOX_REGRESSION=0.3863, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2591 MiB
[RTN] tracker > rodada 14 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2591 MiB, RAM pico=5771 MiB, energia GPU=1415 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.8121 (classification=0.4074, bbox_regression=0.4046), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=0.8295 (classification=0.4353, bbox_regression=0.3942), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8800, LOSS_CLASSIFICATION=0.4787, LOSS_BBOX_REGRESSION=0.4013, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2636 MiB
[RTN] tracker > rodada 14 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2636 MiB, RAM pico=5797 MiB, energia GPU=2481 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=0.9523 (classification=0.5446, bbox_regression=0.4077), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.5269 (classification=0.2338, bbox_regression=0.2931), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7116, LOSS_CLASSIFICATION=0.3662, LOSS_BBOX_REGRESSION=0.3454, BOXES=825.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2526 MiB
[RTN] tracker > rodada 14 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2526 MiB, RAM pico=5790 MiB, energia GPU=2239 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.5943 (classification=0.3276, bbox_regression=0.2667), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.7027 (classification=0.3128, bbox_regression=0.3899), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7347, LOSS_CLASSIFICATION=0.3676, LOSS_BBOX_REGRESSION=0.3671, BOXES=3232.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2648 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2648 MiB, RAM pico=5732 MiB, energia GPU=2184 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.19s, RAM pico=5376 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=20.39 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 14: PRECISION=0.7855, RECALL=0.8856, F1=0.8326, AP_TESE=0.8207, AP_VOC=0.8957, AP50=0.6417, F1_IOU50=0.6943, THRESHOLD=0.5000, PREDICTIONS=345.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8326
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8852 -> 0.8957 na rodada 14; limiar escolhido=0.50
[RTN] fl/srv > rodada 14/30 concluida em 48s; loss_treino=0.7826, F1_val=0.8326, AP_VOC_val=0.8957
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.6863 (classification=0.3216, bbox_regression=0.3647), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7272, LOSS_CLASSIFICATION=0.3538, LOSS_BBOX_REGRESSION=0.3734, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5811 MiB, energia GPU=1503 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.7385 (classification=0.3634, bbox_regression=0.3751), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8603, LOSS_CLASSIFICATION=0.4781, LOSS_BBOX_REGRESSION=0.3822, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2586 MiB
[RTN] tracker > rodada 15 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2586 MiB, RAM pico=5779 MiB, energia GPU=1397 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=0.9738 (classification=0.5659, bbox_regression=0.4079), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=1.2103 (classification=0.8030, bbox_regression=0.4073), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.9072, LOSS_CLASSIFICATION=0.5092, LOSS_BBOX_REGRESSION=0.3980, BOXES=5792.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2640 MiB
[RTN] tracker > rodada 15 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2640 MiB, RAM pico=5833 MiB, energia GPU=2460 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=0.6848 (classification=0.3407, bbox_regression=0.3441), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.8864 (classification=0.5335, bbox_regression=0.3529), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7230, LOSS_CLASSIFICATION=0.3863, LOSS_BBOX_REGRESSION=0.3367, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2526 MiB
[RTN] tracker > rodada 15 cliente 3: treino=10.3s (10.3s/epoca), VRAM pico=2526 MiB, RAM pico=5767 MiB, energia GPU=2255 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.7121 (classification=0.3484, bbox_regression=0.3637), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.6871 (classification=0.3243, bbox_regression=0.3628), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7106, LOSS_CLASSIFICATION=0.3458, LOSS_BBOX_REGRESSION=0.3648, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2647 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2647 MiB, RAM pico=5807 MiB, energia GPU=2147 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.12s, RAM pico=5392 MiB (+18; modelos em memoria=972 MiB), comunicacao acumulada=21.84 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 15: PRECISION=0.7740, RECALL=0.8954, F1=0.8303, AP_TESE=0.8342, AP_VOC=0.8964, AP50=0.6277, F1_IOU50=0.6788, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8414
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8957 -> 0.8964 na rodada 15; limiar escolhido=0.60
[RTN] fl/srv > rodada 15/30 concluida em 48s; loss_treino=0.7860, F1_val=0.8303, AP_VOC_val=0.8964
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.7286 (classification=0.3558, bbox_regression=0.3728), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7285, LOSS_CLASSIFICATION=0.3565, LOSS_BBOX_REGRESSION=0.3720, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5813 MiB, energia GPU=1585 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.8579 (classification=0.4632, bbox_regression=0.3948), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8532, LOSS_CLASSIFICATION=0.4771, LOSS_BBOX_REGRESSION=0.3760, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 16 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2589 MiB, RAM pico=5813 MiB, energia GPU=1363 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=0.9254 (classification=0.5363, bbox_regression=0.3891), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8743 (classification=0.4718, bbox_regression=0.4024), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8706, LOSS_CLASSIFICATION=0.4772, LOSS_BBOX_REGRESSION=0.3934, BOXES=5785.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 16 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2639 MiB, RAM pico=5833 MiB, energia GPU=2378 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=1.3723 (classification=0.9741, bbox_regression=0.3982), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.6964 (classification=0.3572, bbox_regression=0.3392), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8412, LOSS_CLASSIFICATION=0.5089, LOSS_BBOX_REGRESSION=0.3322, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2526 MiB
[RTN] tracker > rodada 16 cliente 3: treino=10.3s (10.3s/epoca), VRAM pico=2526 MiB, RAM pico=5772 MiB, energia GPU=2231 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.8478 (classification=0.4992, bbox_regression=0.3486), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.7150 (classification=0.3525, bbox_regression=0.3625), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.9466, LOSS_CLASSIFICATION=0.5871, LOSS_BBOX_REGRESSION=0.3595, BOXES=3223.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2642 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.9s (9.9s/epoca), VRAM pico=2642 MiB, RAM pico=5840 MiB, energia GPU=2226 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.12s, RAM pico=5392 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=23.30 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 16: PRECISION=0.7507, RECALL=0.9052, F1=0.8207, AP_TESE=0.8295, AP_VOC=0.8917, AP50=0.6342, F1_IOU50=0.6815, THRESHOLD=0.5000, PREDICTIONS=369.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8341
[RTN] fl/ckpt > sem melhora: AP atual=0.8917, melhor=0.8964 (rodada 15)
[RTN] fl/srv > rodada 16/30 concluida em 48s; loss_treino=0.8567, F1_val=0.8207, AP_VOC_val=0.8917
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.7133 (classification=0.3556, bbox_regression=0.3577), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7090, LOSS_CLASSIFICATION=0.3407, LOSS_BBOX_REGRESSION=0.3683, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 17 cliente 0: treino=7.0s (7.0s/epoca), VRAM pico=2549 MiB, RAM pico=5827 MiB, energia GPU=1534 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=0.9064 (classification=0.5195, bbox_regression=0.3869), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8875, LOSS_CLASSIFICATION=0.5139, LOSS_BBOX_REGRESSION=0.3737, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 17 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2589 MiB, RAM pico=5789 MiB, energia GPU=1409 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.7964 (classification=0.4006, bbox_regression=0.3958), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=1.0139 (classification=0.5948, bbox_regression=0.4191), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8770, LOSS_CLASSIFICATION=0.4882, LOSS_BBOX_REGRESSION=0.3887, BOXES=5729.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 17 cliente 2: treino=11.3s (11.3s/epoca), VRAM pico=2639 MiB, RAM pico=5838 MiB, energia GPU=2467 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.7445 (classification=0.3780, bbox_regression=0.3666), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=0.6324 (classification=0.2939, bbox_regression=0.3385), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.6642, LOSS_CLASSIFICATION=0.3338, LOSS_BBOX_REGRESSION=0.3304, BOXES=823.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2525 MiB
[RTN] tracker > rodada 17 cliente 3: treino=10.4s (10.4s/epoca), VRAM pico=2525 MiB, RAM pico=5783 MiB, energia GPU=2258 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.6673 (classification=0.3133, bbox_regression=0.3540), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.6403 (classification=0.3200, bbox_regression=0.3203), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7229, LOSS_CLASSIFICATION=0.3602, LOSS_BBOX_REGRESSION=0.3627, BOXES=3215.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2646 MiB
[RTN] tracker > rodada 17 cliente 4: treino=10.0s (10.0s/epoca), VRAM pico=2646 MiB, RAM pico=5815 MiB, energia GPU=2247 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.13s, RAM pico=5388 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=24.76 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 17: PRECISION=0.7645, RECALL=0.9020, F1=0.8276, AP_TESE=0.8417, AP_VOC=0.8993, AP50=0.6443, F1_IOU50=0.6837, THRESHOLD=0.5000, PREDICTIONS=361.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8339
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8964 -> 0.8993 na rodada 17; limiar escolhido=0.55
[RTN] fl/srv > rodada 17/30 concluida em 48s; loss_treino=0.7682, F1_val=0.8276, AP_VOC_val=0.8993
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.7955 (classification=0.4102, bbox_regression=0.3853), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7166, LOSS_CLASSIFICATION=0.3494, LOSS_BBOX_REGRESSION=0.3672, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 18 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2550 MiB, RAM pico=5822 MiB, energia GPU=1539 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=0.8484 (classification=0.4925, bbox_regression=0.3559), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8376, LOSS_CLASSIFICATION=0.4658, LOSS_BBOX_REGRESSION=0.3718, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 18 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5805 MiB, energia GPU=1354 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.7979 (classification=0.4138, bbox_regression=0.3841), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.9146 (classification=0.5132, bbox_regression=0.4014), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8580, LOSS_CLASSIFICATION=0.4691, LOSS_BBOX_REGRESSION=0.3889, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2637 MiB
[RTN] tracker > rodada 18 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2637 MiB, RAM pico=5802 MiB, energia GPU=2303 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.6740 (classification=0.3659, bbox_regression=0.3082), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.8266 (classification=0.4727, bbox_regression=0.3539), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7093, LOSS_CLASSIFICATION=0.3801, LOSS_BBOX_REGRESSION=0.3292, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2530 MiB
[RTN] tracker > rodada 18 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2530 MiB, RAM pico=5789 MiB, energia GPU=2047 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=0.7505 (classification=0.3867, bbox_regression=0.3638), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.7455 (classification=0.3703, bbox_regression=0.3752), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8110, LOSS_CLASSIFICATION=0.4559, LOSS_BBOX_REGRESSION=0.3551, BOXES=3214.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2643 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2643 MiB, RAM pico=5813 MiB, energia GPU=2247 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.14s, RAM pico=5385 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=26.21 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 18: PRECISION=0.7500, RECALL=0.9020, F1=0.8190, AP_TESE=0.8369, AP_VOC=0.8978, AP50=0.6618, F1_IOU50=0.6944, THRESHOLD=0.5000, PREDICTIONS=368.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8298
[RTN] fl/ckpt > sem melhora: AP atual=0.8978, melhor=0.8993 (rodada 17)
[RTN] fl/srv > rodada 18/30 concluida em 47s; loss_treino=0.7881, F1_val=0.8190, AP_VOC_val=0.8978
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.6593 (classification=0.3052, bbox_regression=0.3541), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7102, LOSS_CLASSIFICATION=0.3447, LOSS_BBOX_REGRESSION=0.3654, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5800 MiB, energia GPU=1500 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=0.8288 (classification=0.4443, bbox_regression=0.3846), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8409, LOSS_CLASSIFICATION=0.4713, LOSS_BBOX_REGRESSION=0.3695, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2595 MiB
[RTN] tracker > rodada 19 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2595 MiB, RAM pico=5747 MiB, energia GPU=1334 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=0.7694 (classification=0.3797, bbox_regression=0.3897), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.7933 (classification=0.4125, bbox_regression=0.3808), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8503, LOSS_CLASSIFICATION=0.4636, LOSS_BBOX_REGRESSION=0.3867, BOXES=5759.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2643 MiB
[RTN] tracker > rodada 19 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2643 MiB, RAM pico=5772 MiB, energia GPU=2367 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=0.8369 (classification=0.4483, bbox_regression=0.3886), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.8425 (classification=0.4844, bbox_regression=0.3581), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7555, LOSS_CLASSIFICATION=0.4295, LOSS_BBOX_REGRESSION=0.3259, BOXES=819.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2522 MiB
[RTN] tracker > rodada 19 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5747 MiB, energia GPU=2209 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.8411 (classification=0.4647, bbox_regression=0.3764), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.6840 (classification=0.3069, bbox_regression=0.3772), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7437, LOSS_CLASSIFICATION=0.3867, LOSS_BBOX_REGRESSION=0.3569, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2639 MiB
[RTN] tracker > rodada 19 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2639 MiB, RAM pico=5757 MiB, energia GPU=2136 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.15s, RAM pico=5379 MiB (+35; modelos em memoria=972 MiB), comunicacao acumulada=27.67 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=47, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 19: PRECISION=0.7447, RECALL=0.9150, F1=0.8211, AP_TESE=0.8485, AP_VOC=0.9021, AP50=0.6669, F1_IOU50=0.6950, THRESHOLD=0.5000, PREDICTIONS=376.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8328
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8993 -> 0.9021 na rodada 19; limiar escolhido=0.65
[RTN] fl/srv > rodada 19/30 concluida em 46s; loss_treino=0.7815, F1_val=0.8211, AP_VOC_val=0.9021
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.6573 (classification=0.2938, bbox_regression=0.3635), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7088, LOSS_CLASSIFICATION=0.3437, LOSS_BBOX_REGRESSION=0.3651, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2546 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2546 MiB, RAM pico=5805 MiB, energia GPU=1593 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.7836 (classification=0.4182, bbox_regression=0.3654), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8206, LOSS_CLASSIFICATION=0.4543, LOSS_BBOX_REGRESSION=0.3662, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2588 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5776 MiB, energia GPU=1389 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.7660 (classification=0.4134, bbox_regression=0.3526), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.8006 (classification=0.4132, bbox_regression=0.3874), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8651, LOSS_CLASSIFICATION=0.4813, LOSS_BBOX_REGRESSION=0.3838, BOXES=5737.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2640 MiB
[RTN] tracker > rodada 20 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2640 MiB, RAM pico=5793 MiB, energia GPU=2080 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.5040 (classification=0.2034, bbox_regression=0.3006), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.7694 (classification=0.4048, bbox_regression=0.3647), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8542, LOSS_CLASSIFICATION=0.5380, LOSS_BBOX_REGRESSION=0.3162, BOXES=889.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 20 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2524 MiB, RAM pico=5794 MiB, energia GPU=1793 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.7313 (classification=0.3750, bbox_regression=0.3563), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.8006 (classification=0.4603, bbox_regression=0.3404), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7516, LOSS_CLASSIFICATION=0.3978, LOSS_BBOX_REGRESSION=0.3539, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2641 MiB, RAM pico=5791 MiB, energia GPU=1939 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.12s, RAM pico=5398 MiB (+16; modelos em memoria=972 MiB), comunicacao acumulada=29.12 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=45, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=41, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 20: PRECISION=0.7375, RECALL=0.9183, F1=0.8180, AP_TESE=0.8447, AP_VOC=0.9063, AP50=0.6653, F1_IOU50=0.6900, THRESHOLD=0.5000, PREDICTIONS=381.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8317
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9021 -> 0.9063 na rodada 20; limiar escolhido=0.65
[RTN] fl/srv > rodada 20/30 concluida em 46s; loss_treino=0.8075, F1_val=0.8180, AP_VOC_val=0.9063
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.6120 (classification=0.2724, bbox_regression=0.3396), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7017, LOSS_CLASSIFICATION=0.3384, LOSS_BBOX_REGRESSION=0.3633, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5841 MiB, energia GPU=1517 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=1.0261 (classification=0.6593, bbox_regression=0.3669), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8296, LOSS_CLASSIFICATION=0.4621, LOSS_BBOX_REGRESSION=0.3675, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2590 MiB
[RTN] tracker > rodada 21 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5800 MiB, energia GPU=1445 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.6713 (classification=0.3035, bbox_regression=0.3677), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=0.8763 (classification=0.4904, bbox_regression=0.3859), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8446, LOSS_CLASSIFICATION=0.4656, LOSS_BBOX_REGRESSION=0.3789, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2642 MiB
[RTN] tracker > rodada 21 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2642 MiB, RAM pico=5821 MiB, energia GPU=2499 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.6375 (classification=0.2774, bbox_regression=0.3601), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=1.4002 (classification=0.9946, bbox_regression=0.4056), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8353, LOSS_CLASSIFICATION=0.5042, LOSS_BBOX_REGRESSION=0.3310, BOXES=856.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2522 MiB
[RTN] tracker > rodada 21 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2522 MiB, RAM pico=5792 MiB, energia GPU=2173 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.7089 (classification=0.3615, bbox_regression=0.3474), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=0.6095 (classification=0.2594, bbox_regression=0.3501), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8844, LOSS_CLASSIFICATION=0.5317, LOSS_BBOX_REGRESSION=0.3527, BOXES=3179.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2652 MiB, RAM pico=5836 MiB, energia GPU=2081 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.11s, RAM pico=5402 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=30.58 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 21: PRECISION=0.7762, RECALL=0.8725, F1=0.8215, AP_TESE=0.8190, AP_VOC=0.9040, AP50=0.6643, F1_IOU50=0.6862, THRESHOLD=0.5000, PREDICTIONS=344.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8397
[RTN] fl/ckpt > sem melhora: AP atual=0.9040, melhor=0.9063 (rodada 20)
[RTN] fl/srv > rodada 21/30 concluida em 47s; loss_treino=0.8276, F1_val=0.8215, AP_VOC_val=0.9040
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.7496 (classification=0.3882, bbox_regression=0.3614), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7083, LOSS_CLASSIFICATION=0.3459, LOSS_BBOX_REGRESSION=0.3624, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 22 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5770 MiB, energia GPU=1518 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.7723 (classification=0.4180, bbox_regression=0.3543), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8206, LOSS_CLASSIFICATION=0.4551, LOSS_BBOX_REGRESSION=0.3655, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2587 MiB
[RTN] tracker > rodada 22 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2587 MiB, RAM pico=5771 MiB, energia GPU=1360 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.9965 (classification=0.5972, bbox_regression=0.3993), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.7619 (classification=0.3783, bbox_regression=0.3836), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8375, LOSS_CLASSIFICATION=0.4560, LOSS_BBOX_REGRESSION=0.3815, BOXES=5812.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2641 MiB
[RTN] tracker > rodada 22 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2641 MiB, RAM pico=5792 MiB, energia GPU=2478 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.5515 (classification=0.2034, bbox_regression=0.3481), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=1.3447 (classification=1.0639, bbox_regression=0.2808), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6669, LOSS_CLASSIFICATION=0.3514, LOSS_BBOX_REGRESSION=0.3156, BOXES=811.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2518 MiB
[RTN] tracker > rodada 22 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2518 MiB, RAM pico=5744 MiB, energia GPU=2199 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.7291 (classification=0.3697, bbox_regression=0.3594), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=0.5795 (classification=0.2634, bbox_regression=0.3161), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8053, LOSS_CLASSIFICATION=0.4559, LOSS_BBOX_REGRESSION=0.3494, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2638 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2638 MiB, RAM pico=5795 MiB, energia GPU=2108 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.12s, RAM pico=5357 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=32.04 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 22: PRECISION=0.7639, RECALL=0.8987, F1=0.8258, AP_TESE=0.8336, AP_VOC=0.9034, AP50=0.6713, F1_IOU50=0.6967, THRESHOLD=0.5000, PREDICTIONS=360.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8333
[RTN] fl/ckpt > sem melhora: AP atual=0.9034, melhor=0.9063 (rodada 20)
[RTN] fl/srv > rodada 22/30 concluida em 46s; loss_treino=0.7680, F1_val=0.8258, AP_VOC_val=0.9034
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.6323 (classification=0.2828, bbox_regression=0.3495), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6989, LOSS_CLASSIFICATION=0.3358, LOSS_BBOX_REGRESSION=0.3631, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2547 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5790 MiB, energia GPU=1489 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.9021 (classification=0.5145, bbox_regression=0.3876), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8221, LOSS_CLASSIFICATION=0.4566, LOSS_BBOX_REGRESSION=0.3655, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2587 MiB
[RTN] tracker > rodada 23 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2587 MiB, RAM pico=5776 MiB, energia GPU=1352 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.8632 (classification=0.4807, bbox_regression=0.3825), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.8213 (classification=0.4140, bbox_regression=0.4073), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.9374, LOSS_CLASSIFICATION=0.5567, LOSS_BBOX_REGRESSION=0.3807, BOXES=5803.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2634 MiB
[RTN] tracker > rodada 23 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2634 MiB, RAM pico=5791 MiB, energia GPU=2471 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.9892 (classification=0.7420, bbox_regression=0.2473), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.4949 (classification=0.1808, bbox_regression=0.3142), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6908, LOSS_CLASSIFICATION=0.3630, LOSS_BBOX_REGRESSION=0.3278, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 23 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2524 MiB, RAM pico=5760 MiB, energia GPU=2193 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.6510 (classification=0.2998, bbox_regression=0.3512), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.5935 (classification=0.2652, bbox_regression=0.3283), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7306, LOSS_CLASSIFICATION=0.3776, LOSS_BBOX_REGRESSION=0.3530, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2644 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2644 MiB, RAM pico=5780 MiB, energia GPU=2118 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.12s, RAM pico=5374 MiB (+14; modelos em memoria=972 MiB), comunicacao acumulada=33.49 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 23: PRECISION=0.7624, RECALL=0.9020, F1=0.8263, AP_TESE=0.8379, AP_VOC=0.9046, AP50=0.6380, F1_IOU50=0.6766, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8320
[RTN] fl/ckpt > sem melhora: AP atual=0.9046, melhor=0.9063 (rodada 20)
[RTN] fl/srv > rodada 23/30 concluida em 46s; loss_treino=0.7810, F1_val=0.8263, AP_VOC_val=0.9046
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.6356 (classification=0.2976, bbox_regression=0.3380), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6999, LOSS_CLASSIFICATION=0.3390, LOSS_BBOX_REGRESSION=0.3610, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5818 MiB, energia GPU=1460 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.7349 (classification=0.3894, bbox_regression=0.3456), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8261, LOSS_CLASSIFICATION=0.4642, LOSS_BBOX_REGRESSION=0.3619, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2592 MiB
[RTN] tracker > rodada 24 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2592 MiB, RAM pico=5791 MiB, energia GPU=1375 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.8507 (classification=0.4719, bbox_regression=0.3788), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.9074 (classification=0.5067, bbox_regression=0.4007), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8657, LOSS_CLASSIFICATION=0.4823, LOSS_BBOX_REGRESSION=0.3834, BOXES=5791.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2641 MiB
[RTN] tracker > rodada 24 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2641 MiB, RAM pico=5791 MiB, energia GPU=2393 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=1.0241 (classification=0.7784, bbox_regression=0.2456), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.3643 (classification=0.1553, bbox_regression=0.2090), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7287, LOSS_CLASSIFICATION=0.4140, LOSS_BBOX_REGRESSION=0.3147, BOXES=852.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2522 MiB
[RTN] tracker > rodada 24 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2522 MiB, RAM pico=5758 MiB, energia GPU=2181 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.7179 (classification=0.3559, bbox_regression=0.3620), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.6518 (classification=0.3212, bbox_regression=0.3305), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6908, LOSS_CLASSIFICATION=0.3449, LOSS_BBOX_REGRESSION=0.3459, BOXES=3221.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2648 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2648 MiB, RAM pico=5773 MiB, energia GPU=2123 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.12s, RAM pico=5370 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=34.95 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 24: PRECISION=0.7549, RECALL=0.8758, F1=0.8109, AP_TESE=0.8221, AP_VOC=0.9052, AP50=0.6678, F1_IOU50=0.6808, THRESHOLD=0.5000, PREDICTIONS=355.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8328
[RTN] fl/ckpt > sem melhora: AP atual=0.9052, melhor=0.9063 (rodada 20)
[RTN] fl/srv > rodada 24/30 concluida em 47s; loss_treino=0.7637, F1_val=0.8109, AP_VOC_val=0.9052
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.6889 (classification=0.3305, bbox_regression=0.3584), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7005, LOSS_CLASSIFICATION=0.3392, LOSS_BBOX_REGRESSION=0.3613, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5801 MiB, energia GPU=1560 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7307 (classification=0.3828, bbox_regression=0.3479), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8257, LOSS_CLASSIFICATION=0.4592, LOSS_BBOX_REGRESSION=0.3665, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 25 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2589 MiB, RAM pico=5772 MiB, energia GPU=1364 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.9470 (classification=0.5452, bbox_regression=0.4018), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8251 (classification=0.4399, bbox_regression=0.3852), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8440, LOSS_CLASSIFICATION=0.4614, LOSS_BBOX_REGRESSION=0.3825, BOXES=5773.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2640 MiB
[RTN] tracker > rodada 25 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2640 MiB, RAM pico=5831 MiB, energia GPU=2425 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=1.4373 (classification=1.2015, bbox_regression=0.2358), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.6483 (classification=0.2832, bbox_regression=0.3651), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7096, LOSS_CLASSIFICATION=0.3866, LOSS_BBOX_REGRESSION=0.3230, BOXES=829.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2521 MiB
[RTN] tracker > rodada 25 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2521 MiB, RAM pico=5782 MiB, energia GPU=2244 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.7706 (classification=0.3822, bbox_regression=0.3884), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.7728 (classification=0.4035, bbox_regression=0.3693), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6969, LOSS_CLASSIFICATION=0.3511, LOSS_BBOX_REGRESSION=0.3458, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2641 MiB, RAM pico=5801 MiB, energia GPU=2161 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.11s, RAM pico=5366 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=36.41 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 25: PRECISION=0.7657, RECALL=0.8758, F1=0.8171, AP_TESE=0.8180, AP_VOC=0.9026, AP50=0.6448, F1_IOU50=0.6738, THRESHOLD=0.5000, PREDICTIONS=350.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8372
[RTN] fl/ckpt > sem melhora: AP atual=0.9026, melhor=0.9063 (rodada 20)
[RTN] fl/srv > rodada 25/30 concluida em 47s; loss_treino=0.7551, F1_val=0.8171, AP_VOC_val=0.9026
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.7228 (classification=0.3736, bbox_regression=0.3491), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7086, LOSS_CLASSIFICATION=0.3464, LOSS_BBOX_REGRESSION=0.3622, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 26 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5802 MiB, energia GPU=1534 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.8092 (classification=0.4587, bbox_regression=0.3505), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8191, LOSS_CLASSIFICATION=0.4529, LOSS_BBOX_REGRESSION=0.3661, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2594 MiB
[RTN] tracker > rodada 26 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2594 MiB, RAM pico=5788 MiB, energia GPU=1428 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.8456 (classification=0.4515, bbox_regression=0.3941), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.8247 (classification=0.4591, bbox_regression=0.3656), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8351, LOSS_CLASSIFICATION=0.4567, LOSS_BBOX_REGRESSION=0.3784, BOXES=5801.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2641 MiB
[RTN] tracker > rodada 26 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2641 MiB, RAM pico=5790 MiB, energia GPU=2407 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.6028 (classification=0.3533, bbox_regression=0.2494), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.7194 (classification=0.3809, bbox_regression=0.3386), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6337, LOSS_CLASSIFICATION=0.3150, LOSS_BBOX_REGRESSION=0.3187, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2527 MiB
[RTN] tracker > rodada 26 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2527 MiB, RAM pico=5766 MiB, energia GPU=2145 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.7033 (classification=0.3619, bbox_regression=0.3414), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.5990 (classification=0.2595, bbox_regression=0.3395), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6907, LOSS_CLASSIFICATION=0.3463, LOSS_BBOX_REGRESSION=0.3444, BOXES=3195.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2645 MiB
[RTN] tracker > rodada 26 cliente 4: treino=9.7s (9.6s/epoca), VRAM pico=2645 MiB, RAM pico=5785 MiB, energia GPU=2158 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.13s, RAM pico=5365 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=37.86 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 26: PRECISION=0.7590, RECALL=0.8954, F1=0.8216, AP_TESE=0.8325, AP_VOC=0.9054, AP50=0.6715, F1_IOU50=0.6927, THRESHOLD=0.5000, PREDICTIONS=361.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8339
[RTN] fl/ckpt > sem melhora: AP atual=0.9054, melhor=0.9063 (rodada 20)
[RTN] fl/srv > rodada 26/30 concluida em 47s; loss_treino=0.7338, F1_val=0.8216, AP_VOC_val=0.9054
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6894 (classification=0.3375, bbox_regression=0.3520), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7041, LOSS_CLASSIFICATION=0.3426, LOSS_BBOX_REGRESSION=0.3615, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5817 MiB, energia GPU=1560 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8136 (classification=0.4628, bbox_regression=0.3508), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8240, LOSS_CLASSIFICATION=0.4601, LOSS_BBOX_REGRESSION=0.3639, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 27 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5775 MiB, energia GPU=1355 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.7961 (classification=0.4267, bbox_regression=0.3694), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=0.7745 (classification=0.4048, bbox_regression=0.3697), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8405, LOSS_CLASSIFICATION=0.4570, LOSS_BBOX_REGRESSION=0.3834, BOXES=5782.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2636 MiB
[RTN] tracker > rodada 27 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2636 MiB, RAM pico=5802 MiB, energia GPU=2524 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.6721 (classification=0.3317, bbox_regression=0.3404), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=1.0483 (classification=0.7170, bbox_regression=0.3314), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6519, LOSS_CLASSIFICATION=0.3260, LOSS_BBOX_REGRESSION=0.3259, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2528 MiB
[RTN] tracker > rodada 27 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2528 MiB, RAM pico=5763 MiB, energia GPU=2158 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.6969 (classification=0.3073, bbox_regression=0.3896), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.5748 (classification=0.2426, bbox_regression=0.3323), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6914, LOSS_CLASSIFICATION=0.3391, LOSS_BBOX_REGRESSION=0.3523, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 27 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2641 MiB, RAM pico=5786 MiB, energia GPU=2138 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.11s, RAM pico=5367 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=39.32 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 27: PRECISION=0.7642, RECALL=0.8791, F1=0.8176, AP_TESE=0.8211, AP_VOC=0.9051, AP50=0.6540, F1_IOU50=0.6809, THRESHOLD=0.5000, PREDICTIONS=352.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8364
[RTN] fl/ckpt > sem melhora: AP atual=0.9051, melhor=0.9063 (rodada 20)
[RTN] fl/srv > rodada 27/30 concluida em 47s; loss_treino=0.7396, F1_val=0.8176, AP_VOC_val=0.9051
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7087 (classification=0.3451, bbox_regression=0.3636), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7080, LOSS_CLASSIFICATION=0.3447, LOSS_BBOX_REGRESSION=0.3633, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5803 MiB, energia GPU=1511 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.8549 (classification=0.4889, bbox_regression=0.3660), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8268, LOSS_CLASSIFICATION=0.4590, LOSS_BBOX_REGRESSION=0.3678, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2588 MiB
[RTN] tracker > rodada 28 cliente 1: treino=6.2s (6.1s/epoca), VRAM pico=2588 MiB, RAM pico=5814 MiB, energia GPU=1336 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.7548 (classification=0.3962, bbox_regression=0.3585), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.7609 (classification=0.3923, bbox_regression=0.3686), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8294, LOSS_CLASSIFICATION=0.4494, LOSS_BBOX_REGRESSION=0.3800, BOXES=5781.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 28 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2639 MiB, RAM pico=5803 MiB, energia GPU=2440 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.8558 (classification=0.5006, bbox_regression=0.3552), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.5905 (classification=0.2628, bbox_regression=0.3276), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7350, LOSS_CLASSIFICATION=0.4088, LOSS_BBOX_REGRESSION=0.3262, BOXES=896.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2525 MiB
[RTN] tracker > rodada 28 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2525 MiB, RAM pico=5771 MiB, energia GPU=2260 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=0.7106 (classification=0.3400, bbox_regression=0.3705), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.7056 (classification=0.3406, bbox_regression=0.3650), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7228, LOSS_CLASSIFICATION=0.3781, LOSS_BBOX_REGRESSION=0.3447, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2651 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2651 MiB, RAM pico=5792 MiB, energia GPU=2136 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.12s, RAM pico=5377 MiB (+16; modelos em memoria=972 MiB), comunicacao acumulada=40.77 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 28: PRECISION=0.7493, RECALL=0.8889, F1=0.8132, AP_TESE=0.8284, AP_VOC=0.9006, AP50=0.6523, F1_IOU50=0.6816, THRESHOLD=0.5000, PREDICTIONS=363.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8328
[RTN] fl/ckpt > sem melhora: AP atual=0.9006, melhor=0.9063 (rodada 20)
[RTN] fl/srv > rodada 28/30 concluida em 47s; loss_treino=0.7645, F1_val=0.8132, AP_VOC_val=0.9006
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.7161 (classification=0.3664, bbox_regression=0.3497), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6998, LOSS_CLASSIFICATION=0.3389, LOSS_BBOX_REGRESSION=0.3608, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2547 MiB
[RTN] tracker > rodada 29 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2547 MiB, RAM pico=5815 MiB, energia GPU=1509 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=0.7120 (classification=0.3511, bbox_regression=0.3608), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8250, LOSS_CLASSIFICATION=0.4576, LOSS_BBOX_REGRESSION=0.3674, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2588 MiB
[RTN] tracker > rodada 29 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2588 MiB, RAM pico=5795 MiB, energia GPU=1399 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.9363 (classification=0.5562, bbox_regression=0.3802), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.6211 (classification=0.2790, bbox_regression=0.3421), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8282, LOSS_CLASSIFICATION=0.4470, LOSS_BBOX_REGRESSION=0.3812, BOXES=5769.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2643 MiB
[RTN] tracker > rodada 29 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2643 MiB, RAM pico=5825 MiB, energia GPU=2453 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=0.3987 (classification=0.2004, bbox_regression=0.1984), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.6880 (classification=0.3560, bbox_regression=0.3321), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7334, LOSS_CLASSIFICATION=0.4079, LOSS_BBOX_REGRESSION=0.3255, BOXES=871.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2519 MiB
[RTN] tracker > rodada 29 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2519 MiB, RAM pico=5808 MiB, energia GPU=2206 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.6855 (classification=0.3357, bbox_regression=0.3498), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.6330 (classification=0.3121, bbox_regression=0.3208), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7712, LOSS_CLASSIFICATION=0.4258, LOSS_BBOX_REGRESSION=0.3454, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 29 cliente 4: treino=9.9s (9.9s/epoca), VRAM pico=2652 MiB, RAM pico=5821 MiB, energia GPU=2235 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.11s, RAM pico=5379 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=42.23 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 29: PRECISION=0.7535, RECALL=0.8791, F1=0.8115, AP_TESE=0.8206, AP_VOC=0.9027, AP50=0.6394, F1_IOU50=0.6697, THRESHOLD=0.5000, PREDICTIONS=357.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8358
[RTN] fl/ckpt > sem melhora: AP atual=0.9027, melhor=0.9063 (rodada 20)
[RTN] fl/srv > rodada 29/30 concluida em 47s; loss_treino=0.7731, F1_val=0.8115, AP_VOC_val=0.9027
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.6939 (classification=0.3228, bbox_regression=0.3711), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7078, LOSS_CLASSIFICATION=0.3452, LOSS_BBOX_REGRESSION=0.3626, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 30 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2550 MiB, RAM pico=5823 MiB, energia GPU=1513 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.8976 (classification=0.5273, bbox_regression=0.3702), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8377, LOSS_CLASSIFICATION=0.4711, LOSS_BBOX_REGRESSION=0.3667, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 30 cliente 1: treino=6.5s (6.5s/epoca), VRAM pico=2589 MiB, RAM pico=5819 MiB, energia GPU=1407 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.9813 (classification=0.5728, bbox_regression=0.4085), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.7893 (classification=0.4229, bbox_regression=0.3664), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8479, LOSS_CLASSIFICATION=0.4703, LOSS_BBOX_REGRESSION=0.3776, BOXES=5740.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2642 MiB
[RTN] tracker > rodada 30 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2642 MiB, RAM pico=5813 MiB, energia GPU=2444 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.6461 (classification=0.3218, bbox_regression=0.3244), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.4753 (classification=0.1982, bbox_regression=0.2771), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6790, LOSS_CLASSIFICATION=0.3568, LOSS_BBOX_REGRESSION=0.3222, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2527 MiB
[RTN] tracker > rodada 30 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2527 MiB, RAM pico=5789 MiB, energia GPU=2170 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.5489 (classification=0.2180, bbox_regression=0.3308), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.8100 (classification=0.4208, bbox_regression=0.3891), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7573, LOSS_CLASSIFICATION=0.4101, LOSS_BBOX_REGRESSION=0.3472, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2652 MiB, RAM pico=5820 MiB, energia GPU=2103 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.11s, RAM pico=5380 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=43.69 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 30: PRECISION=0.7577, RECALL=0.8791, F1=0.8139, AP_TESE=0.8193, AP_VOC=0.9038, AP50=0.6414, F1_IOU50=0.6747, THRESHOLD=0.5000, PREDICTIONS=355.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8355
[RTN] fl/ckpt > sem melhora: AP atual=0.9038, melhor=0.9063 (rodada 20)
[RTN] fl/srv > rodada 30/30 concluida em 47s; loss_treino=0.7650, F1_val=0.8139, AP_VOC_val=0.9038
[RTN] OK: treino federado (fednova) | 1414.6s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 20 com limiar 0.65
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=46, acertos(IoU 0.1)=33
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=24, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=35, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=57, acertos(IoU 0.1)=38
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=28
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=17, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=26, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=58, acertos(IoU 0.1)=40
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 18/40: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=20, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste 19/40: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > teste 20/40: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 21/40: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste 22/40: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 23/40: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste 24/40: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 25/40: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 26/40: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 27/40: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=14, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=28, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=25, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8028, RECALL=0.9218, F1=0.8582, AP_TESE=0.8758, AP_VOC=0.9279, AP50=0.6888, F1_IOU50=0.7278, THRESHOLD=0.5000, PREDICTIONS=705.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.65 (escolhido na validacao): PRECISION=0.8961, RECALL=0.8143, F1=0.8532, AP_TESE=0.7857, AP_VOC=0.9279, AP50=0.6888, F1_IOU50=0.7355, THRESHOLD=0.6500, PREDICTIONS=558.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.093s +- 0.009s, RAM +0 MiB (modelos em memoria=972 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.188s +- 0.007s, RAM +175 MiB (modelos em memoria=1667 MiB)
[RTN] OK: escalabilidade da agregacao | 1.5s
[codecarbon WARNING @ 09:07:56] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.69 GB (download 21.84 + upload 21.84) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.7 s |
[RTN] tracker > | tempo medio por epoca local | 8.7 s |
[RTN] tracker > | pico de VRAM num cliente | 2652 MiB |
[RTN] tracker > | pico de RAM (processo) | 5879 MiB |
[RTN] tracker > | energia da GPU nos clientes | 78.9 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.12 s |
[RTN] tracker > | pico de RAM na agregacao | +189 MiB medidos; 972 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.093, 10: 0.188 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 42: ok em 0.40 h
[RTN] sementes > ===== semente 43 (2/5) =====
[RTN] rtn/run > experimento federado: retinanet-fednova
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fednova-3/input codigo=/nfs/tmp/bernardozschaber/fednova-3/input output=/output/seed_43
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fednova', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_43', 'RETINA_SEED': '43', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=43, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fednova-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 59 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fednova-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fednova-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fednova-3/input/Dataset/Annotation.csv (113694 bytes)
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
[RTN] OK: validar e carregar as imagens anotadas | 7.0s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.1s
[RTN] OK: construcao do Dataset | 7.1s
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
[RTN] fl/srv > estrategia=fednova; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.6 MB (362/362 tensores; BatchNorm: 265 tensores, agregados)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.5s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 09:08:10] offline tracker init
[codecarbon WARNING @ 09:08:10] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fednova-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_43/tracker
[RTN] OK: montar servidor e clientes | 2.9s
[RTN] INICIO: treino federado (fednova)
[RTN] fl/srv > INICIO: fednova, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[7, 14, 6, 14]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fednova-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.4286 (classification=1.8349, bbox_regression=0.5937), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.5397, LOSS_CLASSIFICATION=1.9281, LOSS_BBOX_REGRESSION=0.6116, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2545 MiB
[RTN] tracker > rodada 1 cliente 0: treino=8.2s (8.1s/epoca), VRAM pico=2545 MiB, RAM pico=3402 MiB, energia GPU=1730 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[18, 10, 17, 14]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=3.2000 (classification=2.5827, bbox_regression=0.6173), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.7371, LOSS_CLASSIFICATION=2.1406, LOSS_BBOX_REGRESSION=0.5965, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 1 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2589 MiB, RAM pico=3392 MiB, energia GPU=1292 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[34, 23, 29, 29]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.5160 (classification=1.9056, bbox_regression=0.6104), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=10.8350 (classification=10.3767, bbox_regression=0.4582), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.8866, LOSS_CLASSIFICATION=2.2998, LOSS_BBOX_REGRESSION=0.5868, BOXES=5737.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2634 MiB
[RTN] tracker > rodada 1 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2634 MiB, RAM pico=3596 MiB, energia GPU=2316 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[3, 3, 3, 2]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=3.4102 (classification=2.9524, bbox_regression=0.4578), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.3293 (classification=1.7523, bbox_regression=0.5769), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=3.1289, LOSS_CLASSIFICATION=2.5618, LOSS_BBOX_REGRESSION=0.5671, BOXES=791.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2519 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2519 MiB, RAM pico=3641 MiB, energia GPU=2191 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[1, 20, 52, 2]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=3.4474 (classification=2.8841, bbox_regression=0.5633), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=2.1148 (classification=1.5120, bbox_regression=0.6028), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.6931, LOSS_CLASSIFICATION=2.0856, LOSS_BBOX_REGRESSION=0.6075, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2645 MiB
[RTN] tracker > rodada 1 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2645 MiB, RAM pico=3889 MiB, energia GPU=2185 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.10s, RAM pico=3967 MiB (+187; modelos em memoria=972 MiB), comunicacao acumulada=1.46 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=7, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=17, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=19, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] fl/valid > rodada 1: PRECISION=0.4958, RECALL=0.1928, F1=0.2776, AP_TESE=0.1039, AP_VOC=0.2829, AP50=0.0368, F1_IOU50=0.0941, THRESHOLD=0.5000, PREDICTIONS=119.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.4000, F1_BEST_THRESHOLD=0.3322
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.2829 na rodada 1; limiar escolhido=0.40
[RTN] fl/srv > rodada 1/30 concluida em 47s; loss_treino=2.8281, F1_val=0.2776, AP_VOC_val=0.2829
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.3880 (classification=0.7894, bbox_regression=0.5986), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.3844, LOSS_CLASSIFICATION=0.7858, LOSS_BBOX_REGRESSION=0.5986, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=4588 MiB, energia GPU=1449 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.5061 (classification=0.9340, bbox_regression=0.5720), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.6906, LOSS_CLASSIFICATION=1.1068, LOSS_BBOX_REGRESSION=0.5838, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 2 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2588 MiB, RAM pico=4569 MiB, energia GPU=1201 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.7740 (classification=1.2094, bbox_regression=0.5646), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=2.2133 (classification=1.6667, bbox_regression=0.5466), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.9558, LOSS_CLASSIFICATION=1.3841, LOSS_BBOX_REGRESSION=0.5717, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2634 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2634 MiB, RAM pico=4702 MiB, energia GPU=2328 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=2.0722 (classification=1.4742, bbox_regression=0.5980), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=1.4680 (classification=0.8867, bbox_regression=0.5813), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.1831, LOSS_CLASSIFICATION=1.6152, LOSS_BBOX_REGRESSION=0.5678, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2525 MiB
[RTN] tracker > rodada 2 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2525 MiB, RAM pico=4875 MiB, energia GPU=2274 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
/nfs/tmp/bernardozschaber/fednova-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=1.7644 (classification=1.1798, bbox_regression=0.5846), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=1.7411 (classification=1.1653, bbox_regression=0.5758), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.0430, LOSS_CLASSIFICATION=1.4558, LOSS_BBOX_REGRESSION=0.5872, BOXES=3198.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2640 MiB
[RTN] tracker > rodada 2 cliente 4: treino=9.5s (9.4s/epoca), VRAM pico=2640 MiB, RAM pico=5013 MiB, energia GPU=2110 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.10s, RAM pico=5124 MiB (+191; modelos em memoria=972 MiB), comunicacao acumulada=2.91 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=24, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=16, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=52, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=2, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=23, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=46, acertos(IoU 0.1)=16
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=17, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=30, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=26, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=45, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=28, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=54, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] fl/valid > rodada 2: PRECISION=0.3848, RECALL=0.5621, F1=0.4568, AP_TESE=0.3934, AP_VOC=0.5002, AP50=0.0945, F1_IOU50=0.1833, THRESHOLD=0.5000, PREDICTIONS=447.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.5117
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.2829 -> 0.5002 na rodada 2; limiar escolhido=0.65
[RTN] fl/srv > rodada 2/30 concluida em 46s; loss_treino=1.9066, F1_val=0.4568, AP_VOC_val=0.5002
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.2557 (classification=0.6982, bbox_regression=0.5576), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1611, LOSS_CLASSIFICATION=0.5925, LOSS_BBOX_REGRESSION=0.5687, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2550 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2550 MiB, RAM pico=5476 MiB, energia GPU=1532 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.1888 (classification=0.6277, bbox_regression=0.5611), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4154, LOSS_CLASSIFICATION=0.8493, LOSS_BBOX_REGRESSION=0.5661, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2590 MiB
[RTN] tracker > rodada 3 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2590 MiB, RAM pico=5470 MiB, energia GPU=1282 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=1.4749 (classification=0.9349, bbox_regression=0.5399), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.2148 (classification=0.6677, bbox_regression=0.5470), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.3968, LOSS_CLASSIFICATION=0.8481, LOSS_BBOX_REGRESSION=0.5487, BOXES=5808.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2636 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2636 MiB, RAM pico=5473 MiB, energia GPU=2362 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=1.5866 (classification=1.0143, bbox_regression=0.5724), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=1.3673 (classification=0.8197, bbox_regression=0.5476), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.6394, LOSS_CLASSIFICATION=1.0997, LOSS_BBOX_REGRESSION=0.5397, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2526 MiB
[RTN] tracker > rodada 3 cliente 3: treino=9.8s (9.7s/epoca), VRAM pico=2526 MiB, RAM pico=5488 MiB, energia GPU=2192 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.3452 (classification=0.7554, bbox_regression=0.5898), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.3118 (classification=0.7610, bbox_regression=0.5508), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.6107, LOSS_CLASSIFICATION=1.0537, LOSS_BBOX_REGRESSION=0.5570, BOXES=3212.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2655 MiB
[RTN] tracker > rodada 3 cliente 4: treino=10.1s (10.1s/epoca), VRAM pico=2655 MiB, RAM pico=5455 MiB, energia GPU=2291 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.13s, RAM pico=5419 MiB (+170; modelos em memoria=972 MiB), comunicacao acumulada=4.37 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=14, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=33, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=14, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=14, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=12, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=40, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=10, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=19, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=22, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=34, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=16, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=47, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 3: PRECISION=0.5380, RECALL=0.6471, F1=0.5875, AP_TESE=0.5451, AP_VOC=0.6716, AP50=0.2789, F1_IOU50=0.3501, THRESHOLD=0.5000, PREDICTIONS=368.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.6358
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.5002 -> 0.6716 na rodada 3; limiar escolhido=0.65
[RTN] fl/srv > rodada 3/30 concluida em 46s; loss_treino=1.4691, F1_val=0.5875, AP_VOC_val=0.6716
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=1.0552 (classification=0.5375, bbox_regression=0.5177), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0105, LOSS_CLASSIFICATION=0.4782, LOSS_BBOX_REGRESSION=0.5323, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2546 MiB, RAM pico=5779 MiB, energia GPU=1491 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.2432 (classification=0.7060, bbox_regression=0.5372), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.3118, LOSS_CLASSIFICATION=0.7670, LOSS_BBOX_REGRESSION=0.5448, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2590 MiB
[RTN] tracker > rodada 4 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2590 MiB, RAM pico=5732 MiB, energia GPU=1337 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.1227 (classification=0.5888, bbox_regression=0.5339), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.1015 (classification=0.5721, bbox_regression=0.5295), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2322, LOSS_CLASSIFICATION=0.7068, LOSS_BBOX_REGRESSION=0.5254, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2633 MiB
[RTN] tracker > rodada 4 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2633 MiB, RAM pico=5767 MiB, energia GPU=2365 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=1.4656 (classification=0.9381, bbox_regression=0.5275), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=0.9256 (classification=0.4283, bbox_regression=0.4973), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2796, LOSS_CLASSIFICATION=0.7672, LOSS_BBOX_REGRESSION=0.5124, BOXES=825.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2527 MiB
[RTN] tracker > rodada 4 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2527 MiB, RAM pico=5737 MiB, energia GPU=2179 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.6244 (classification=1.2040, bbox_regression=0.4205), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=0.9416 (classification=0.4207, bbox_regression=0.5208), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.1419, LOSS_CLASSIFICATION=0.6129, LOSS_BBOX_REGRESSION=0.5290, BOXES=3232.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2648 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2648 MiB, RAM pico=5723 MiB, energia GPU=2093 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.12s, RAM pico=5416 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=5.82 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=22, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=24, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=14, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=34, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=14, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=26, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=40, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=44, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=11, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=23, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=24, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=38, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=19, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=26, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=53, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=24
[RTN] fl/valid > rodada 4: PRECISION=0.5029, RECALL=0.8497, F1=0.6318, AP_TESE=0.6819, AP_VOC=0.7572, AP50=0.3448, F1_IOU50=0.4083, THRESHOLD=0.5000, PREDICTIONS=517.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.6837
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6716 -> 0.7572 na rodada 4; limiar escolhido=0.65
[RTN] fl/srv > rodada 4/30 concluida em 45s; loss_treino=1.2007, F1_val=0.6318, AP_VOC_val=0.7572
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=0.8881 (classification=0.3896, bbox_regression=0.4985), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9490, LOSS_CLASSIFICATION=0.4461, LOSS_BBOX_REGRESSION=0.5029, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2548 MiB
[RTN] tracker > rodada 5 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2548 MiB, RAM pico=5786 MiB, energia GPU=1560 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=1.0117 (classification=0.5033, bbox_regression=0.5084), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1475, LOSS_CLASSIFICATION=0.6271, LOSS_BBOX_REGRESSION=0.5204, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2589 MiB
[RTN] tracker > rodada 5 cliente 1: treino=6.1s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5800 MiB, energia GPU=1297 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.2355 (classification=0.7188, bbox_regression=0.5167), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.2182 (classification=0.7076, bbox_regression=0.5106), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1726, LOSS_CLASSIFICATION=0.6667, LOSS_BBOX_REGRESSION=0.5059, BOXES=5792.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2639 MiB
[RTN] tracker > rodada 5 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2639 MiB, RAM pico=5802 MiB, energia GPU=2379 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=1.1904 (classification=0.6607, bbox_regression=0.5297), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=1.0894 (classification=0.5908, bbox_regression=0.4985), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1641, LOSS_CLASSIFICATION=0.6849, LOSS_BBOX_REGRESSION=0.4792, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2528 MiB
[RTN] tracker > rodada 5 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2528 MiB, RAM pico=5752 MiB, energia GPU=2270 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=1.0450 (classification=0.5338, bbox_regression=0.5112), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=0.9081 (classification=0.4134, bbox_regression=0.4947), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.0811, LOSS_CLASSIFICATION=0.5800, LOSS_BBOX_REGRESSION=0.5011, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2648 MiB
[RTN] tracker > rodada 5 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2648 MiB, RAM pico=5788 MiB, energia GPU=2094 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.12s, RAM pico=5411 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=7.28 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=32, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=37, acertos(IoU 0.1)=25
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=31, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=27, acertos(IoU 0.1)=22
[RTN] fl/valid > rodada 5: PRECISION=0.7417, RECALL=0.8072, F1=0.7731, AP_TESE=0.7337, AP_VOC=0.8334, AP50=0.3708, F1_IOU50=0.5102, THRESHOLD=0.5000, PREDICTIONS=333.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.7787
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7572 -> 0.8334 na rodada 5; limiar escolhido=0.55
[RTN] fl/srv > rodada 5/30 concluida em 46s; loss_treino=1.1130, F1_val=0.7731, AP_VOC_val=0.8334
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=0.9133 (classification=0.4290, bbox_regression=0.4843), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.8901, LOSS_CLASSIFICATION=0.4117, LOSS_BBOX_REGRESSION=0.4784, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 6 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5793 MiB, energia GPU=1496 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=1.1037 (classification=0.5934, bbox_regression=0.5103), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0964, LOSS_CLASSIFICATION=0.5996, LOSS_BBOX_REGRESSION=0.4968, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 6 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5760 MiB, energia GPU=1313 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=1.0249 (classification=0.5545, bbox_regression=0.4704), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.0440 (classification=0.5597, bbox_regression=0.4843), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0868, LOSS_CLASSIFICATION=0.5991, LOSS_BBOX_REGRESSION=0.4877, BOXES=5785.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2639 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2639 MiB, RAM pico=5726 MiB, energia GPU=2306 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=1.2620 (classification=0.7937, bbox_regression=0.4683), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=1.0114 (classification=0.5613, bbox_regression=0.4500), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.3068, LOSS_CLASSIFICATION=0.8617, LOSS_BBOX_REGRESSION=0.4451, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 6 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2525 MiB, RAM pico=5717 MiB, energia GPU=2277 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=0.8947 (classification=0.4336, bbox_regression=0.4611), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=0.8246 (classification=0.3700, bbox_regression=0.4545), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1382, LOSS_CLASSIFICATION=0.6711, LOSS_BBOX_REGRESSION=0.4672, BOXES=3223.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2645 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2645 MiB, RAM pico=5733 MiB, energia GPU=2136 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.11s, RAM pico=5357 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=8.74 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=13, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=22, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=29, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=19, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=23, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=12, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=42, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 6: PRECISION=0.6781, RECALL=0.9020, F1=0.7742, AP_TESE=0.8030, AP_VOC=0.8561, AP50=0.4096, F1_IOU50=0.5161, THRESHOLD=0.5000, PREDICTIONS=407.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8006
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8334 -> 0.8561 na rodada 6; limiar escolhido=0.55
[RTN] fl/srv > rodada 6/30 concluida em 46s; loss_treino=1.1221, F1_val=0.7742, AP_VOC_val=0.8561
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.8226 (classification=0.3845, bbox_regression=0.4381), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8372, LOSS_CLASSIFICATION=0.3859, LOSS_BBOX_REGRESSION=0.4513, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5745 MiB, energia GPU=1543 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=1.0039 (classification=0.5246, bbox_regression=0.4793), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0584, LOSS_CLASSIFICATION=0.5806, LOSS_BBOX_REGRESSION=0.4778, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2589 MiB
[RTN] tracker > rodada 7 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5754 MiB, energia GPU=1311 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=0.9584 (classification=0.4834, bbox_regression=0.4750), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=1.1290 (classification=0.6396, bbox_regression=0.4894), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0793, LOSS_CLASSIFICATION=0.6129, LOSS_BBOX_REGRESSION=0.4664, BOXES=5729.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2641 MiB
[RTN] tracker > rodada 7 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2641 MiB, RAM pico=5773 MiB, energia GPU=2325 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=0.8538 (classification=0.3971, bbox_regression=0.4567), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=0.7623 (classification=0.3546, bbox_regression=0.4077), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8932, LOSS_CLASSIFICATION=0.4776, LOSS_BBOX_REGRESSION=0.4157, BOXES=823.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=456 MiB, pico=2527 MiB
[RTN] tracker > rodada 7 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2527 MiB, RAM pico=5719 MiB, energia GPU=2230 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=1.2913 (classification=0.8370, bbox_regression=0.4543), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=1.2349 (classification=0.8170, bbox_regression=0.4179), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0143, LOSS_CLASSIFICATION=0.5610, LOSS_BBOX_REGRESSION=0.4533, BOXES=3215.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2650 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2650 MiB, RAM pico=5759 MiB, energia GPU=2124 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.12s, RAM pico=5353 MiB (+5; modelos em memoria=972 MiB), comunicacao acumulada=10.19 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=22, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=47, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=52, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=17, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=42, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 7: PRECISION=0.6910, RECALL=0.8987, F1=0.7812, AP_TESE=0.8117, AP_VOC=0.8730, AP50=0.5073, F1_IOU50=0.5739, THRESHOLD=0.5000, PREDICTIONS=398.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8200
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8561 -> 0.8730 na rodada 7; limiar escolhido=0.65
[RTN] fl/srv > rodada 7/30 concluida em 46s; loss_treino=0.9812, F1_val=0.7812, AP_VOC_val=0.8730
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.9213 (classification=0.4743, bbox_regression=0.4470), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8367, LOSS_CLASSIFICATION=0.4068, LOSS_BBOX_REGRESSION=0.4298, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2554 MiB
[RTN] tracker > rodada 8 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2554 MiB, RAM pico=5740 MiB, energia GPU=1560 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=1.0202 (classification=0.5798, bbox_regression=0.4404), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9984, LOSS_CLASSIFICATION=0.5429, LOSS_BBOX_REGRESSION=0.4556, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2594 MiB
[RTN] tracker > rodada 8 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2594 MiB, RAM pico=5735 MiB, energia GPU=1286 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=1.0132 (classification=0.5560, bbox_regression=0.4571), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=1.1418 (classification=0.6873, bbox_regression=0.4545), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0217, LOSS_CLASSIFICATION=0.5692, LOSS_BBOX_REGRESSION=0.4525, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2637 MiB
[RTN] tracker > rodada 8 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2637 MiB, RAM pico=5749 MiB, energia GPU=2371 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=0.8664 (classification=0.4861, bbox_regression=0.3803), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.9240 (classification=0.5096, bbox_regression=0.4144), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9556, LOSS_CLASSIFICATION=0.5649, LOSS_BBOX_REGRESSION=0.3907, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2531 MiB
[RTN] tracker > rodada 8 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2531 MiB, RAM pico=5704 MiB, energia GPU=2239 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=1.3799 (classification=0.9283, bbox_regression=0.4516), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=0.8983 (classification=0.4523, bbox_regression=0.4459), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.1338, LOSS_CLASSIFICATION=0.7100, LOSS_BBOX_REGRESSION=0.4238, BOXES=3214.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2643 MiB
[RTN] tracker > rodada 8 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2643 MiB, RAM pico=5729 MiB, energia GPU=2150 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.11s, RAM pico=5353 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=11.65 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=34, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 8: PRECISION=0.7804, RECALL=0.8595, F1=0.8180, AP_TESE=0.7916, AP_VOC=0.8665, AP50=0.5306, F1_IOU50=0.6252, THRESHOLD=0.5000, PREDICTIONS=337.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8180
[RTN] fl/ckpt > sem melhora: AP atual=0.8665, melhor=0.8730 (rodada 7)
[RTN] fl/srv > rodada 8/30 concluida em 47s; loss_treino=0.9999, F1_val=0.8180, AP_VOC_val=0.8665
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.7475 (classification=0.3350, bbox_regression=0.4125), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.7959, LOSS_CLASSIFICATION=0.3832, LOSS_BBOX_REGRESSION=0.4127, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2553 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2553 MiB, RAM pico=5784 MiB, energia GPU=1511 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=1.0000 (classification=0.5571, bbox_regression=0.4429), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9776, LOSS_CLASSIFICATION=0.5418, LOSS_BBOX_REGRESSION=0.4358, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2595 MiB
[RTN] tracker > rodada 9 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2595 MiB, RAM pico=5774 MiB, energia GPU=1348 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=0.8646 (classification=0.4246, bbox_regression=0.4400), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=0.9118 (classification=0.4742, bbox_regression=0.4377), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=1.0006, LOSS_CLASSIFICATION=0.5629, LOSS_BBOX_REGRESSION=0.4377, BOXES=5759.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2639 MiB
[RTN] tracker > rodada 9 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2639 MiB, RAM pico=5757 MiB, energia GPU=2387 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=0.7901 (classification=0.3523, bbox_regression=0.4378), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=0.9286 (classification=0.5233, bbox_regression=0.4053), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9364, LOSS_CLASSIFICATION=0.5567, LOSS_BBOX_REGRESSION=0.3797, BOXES=819.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 9 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2525 MiB, RAM pico=5724 MiB, energia GPU=2154 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=1.0225 (classification=0.5948, bbox_regression=0.4277), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=0.8295 (classification=0.3946, bbox_regression=0.4350), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8551, LOSS_CLASSIFICATION=0.4430, LOSS_BBOX_REGRESSION=0.4120, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2639 MiB, RAM pico=5864 MiB, energia GPU=2101 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.11s, RAM pico=5386 MiB (+33; modelos em memoria=972 MiB), comunicacao acumulada=13.11 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 9: PRECISION=0.7721, RECALL=0.8856, F1=0.8250, AP_TESE=0.8106, AP_VOC=0.8810, AP50=0.5355, F1_IOU50=0.6240, THRESHOLD=0.5000, PREDICTIONS=351.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8360
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8730 -> 0.8810 na rodada 9; limiar escolhido=0.55
[RTN] fl/srv > rodada 9/30 concluida em 45s; loss_treino=0.9188, F1_val=0.8250, AP_VOC_val=0.8810
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.7318 (classification=0.3323, bbox_regression=0.3995), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7755, LOSS_CLASSIFICATION=0.3747, LOSS_BBOX_REGRESSION=0.4008, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2548 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5845 MiB, energia GPU=1502 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=0.9952 (classification=0.5748, bbox_regression=0.4204), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9558, LOSS_CLASSIFICATION=0.5366, LOSS_BBOX_REGRESSION=0.4192, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2592 MiB
[RTN] tracker > rodada 10 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2592 MiB, RAM pico=5790 MiB, energia GPU=1305 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=0.8587 (classification=0.4686, bbox_regression=0.3901), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=0.8892 (classification=0.4603, bbox_regression=0.4289), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9606, LOSS_CLASSIFICATION=0.5333, LOSS_BBOX_REGRESSION=0.4273, BOXES=5737.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2642 MiB
[RTN] tracker > rodada 10 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2642 MiB, RAM pico=5814 MiB, energia GPU=2444 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.6495 (classification=0.3006, bbox_regression=0.3489), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.9300 (classification=0.5303, bbox_regression=0.3997), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8951, LOSS_CLASSIFICATION=0.5392, LOSS_BBOX_REGRESSION=0.3559, BOXES=889.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2526 MiB
[RTN] tracker > rodada 10 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2526 MiB, RAM pico=5800 MiB, energia GPU=2165 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=0.8789 (classification=0.4823, bbox_regression=0.3966), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.8755 (classification=0.4783, bbox_regression=0.3972), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8712, LOSS_CLASSIFICATION=0.4725, LOSS_BBOX_REGRESSION=0.3987, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2641 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2641 MiB, RAM pico=5842 MiB, energia GPU=2118 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.13s, RAM pico=5384 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=14.56 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 10: PRECISION=0.7843, RECALL=0.8791, F1=0.8290, AP_TESE=0.8098, AP_VOC=0.8824, AP50=0.5919, F1_IOU50=0.6595, THRESHOLD=0.5000, PREDICTIONS=343.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8317
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8810 -> 0.8824 na rodada 10; limiar escolhido=0.55
[RTN] fl/srv > rodada 10/30 concluida em 46s; loss_treino=0.8965, F1_val=0.8290, AP_VOC_val=0.8824
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.6579 (classification=0.2925, bbox_regression=0.3654), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7575, LOSS_CLASSIFICATION=0.3660, LOSS_BBOX_REGRESSION=0.3916, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2551 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2551 MiB, RAM pico=5832 MiB, energia GPU=1512 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=1.1880 (classification=0.7854, bbox_regression=0.4026), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9531, LOSS_CLASSIFICATION=0.5434, LOSS_BBOX_REGRESSION=0.4097, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2590 MiB
[RTN] tracker > rodada 11 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5807 MiB, energia GPU=1314 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.7263 (classification=0.3344, bbox_regression=0.3919), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=0.9190 (classification=0.5006, bbox_regression=0.4184), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9495, LOSS_CLASSIFICATION=0.5364, LOSS_BBOX_REGRESSION=0.4132, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 11 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2638 MiB, RAM pico=5787 MiB, energia GPU=2407 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.8096 (classification=0.4096, bbox_regression=0.4000), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=1.3889 (classification=0.9631, bbox_regression=0.4258), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=1.0571, LOSS_CLASSIFICATION=0.6940, LOSS_BBOX_REGRESSION=0.3631, BOXES=856.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 11 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2523 MiB, RAM pico=5766 MiB, energia GPU=2299 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=0.7951 (classification=0.4035, bbox_regression=0.3916), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=0.7143 (classification=0.3248, bbox_regression=0.3895), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9904, LOSS_CLASSIFICATION=0.6034, LOSS_BBOX_REGRESSION=0.3870, BOXES=3179.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2655 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2655 MiB, RAM pico=5785 MiB, energia GPU=2103 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.13s, RAM pico=5379 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=16.02 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=48, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=54, acertos(IoU 0.1)=36
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 11: PRECISION=0.7368, RECALL=0.9150, F1=0.8163, AP_TESE=0.8383, AP_VOC=0.8896, AP50=0.6066, F1_IOU50=0.6618, THRESHOLD=0.5000, PREDICTIONS=380.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8339
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8824 -> 0.8896 na rodada 11; limiar escolhido=0.65
[RTN] fl/srv > rodada 11/30 concluida em 47s; loss_treino=0.9557, F1_val=0.8163, AP_VOC_val=0.8896
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.7683 (classification=0.3782, bbox_regression=0.3901), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7560, LOSS_CLASSIFICATION=0.3699, LOSS_BBOX_REGRESSION=0.3861, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 12 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5755 MiB, energia GPU=1472 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.8619 (classification=0.4736, bbox_regression=0.3883), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9254, LOSS_CLASSIFICATION=0.5263, LOSS_BBOX_REGRESSION=0.3991, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2589 MiB
[RTN] tracker > rodada 12 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5758 MiB, energia GPU=1306 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=1.0764 (classification=0.6400, bbox_regression=0.4365), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=0.8285 (classification=0.4155, bbox_regression=0.4130), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9035, LOSS_CLASSIFICATION=0.4936, LOSS_BBOX_REGRESSION=0.4100, BOXES=5812.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 12 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2639 MiB, RAM pico=5758 MiB, energia GPU=2442 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.6149 (classification=0.2409, bbox_regression=0.3740), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=1.1156 (classification=0.8091, bbox_regression=0.3066), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7497, LOSS_CLASSIFICATION=0.4080, LOSS_BBOX_REGRESSION=0.3417, BOXES=811.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2518 MiB
[RTN] tracker > rodada 12 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2518 MiB, RAM pico=5736 MiB, energia GPU=2262 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.8046 (classification=0.4222, bbox_regression=0.3824), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=0.6267 (classification=0.2818, bbox_regression=0.3449), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9282, LOSS_CLASSIFICATION=0.5492, LOSS_BBOX_REGRESSION=0.3790, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2638 MiB, RAM pico=5736 MiB, energia GPU=2171 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.12s, RAM pico=5337 MiB (+16; modelos em memoria=972 MiB), comunicacao acumulada=17.47 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=35, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=36, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 12: PRECISION=0.7994, RECALL=0.8333, F1=0.8160, AP_TESE=0.7781, AP_VOC=0.8860, AP50=0.6041, F1_IOU50=0.6784, THRESHOLD=0.5000, PREDICTIONS=319.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8303
[RTN] fl/ckpt > sem melhora: AP atual=0.8860, melhor=0.8896 (rodada 11)
[RTN] fl/srv > rodada 12/30 concluida em 47s; loss_treino=0.8532, F1_val=0.8160, AP_VOC_val=0.8860
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.6806 (classification=0.3157, bbox_regression=0.3649), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7435, LOSS_CLASSIFICATION=0.3615, LOSS_BBOX_REGRESSION=0.3820, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2547 MiB
[RTN] tracker > rodada 13 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5786 MiB, energia GPU=1440 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=1.0387 (classification=0.6309, bbox_regression=0.4078), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9329, LOSS_CLASSIFICATION=0.5423, LOSS_BBOX_REGRESSION=0.3906, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2589 MiB
[RTN] tracker > rodada 13 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5737 MiB, energia GPU=1297 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.9719 (classification=0.5446, bbox_regression=0.4273), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.8734 (classification=0.4484, bbox_regression=0.4250), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9965, LOSS_CLASSIFICATION=0.5919, LOSS_BBOX_REGRESSION=0.4047, BOXES=5803.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2637 MiB
[RTN] tracker > rodada 13 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2637 MiB, RAM pico=5777 MiB, energia GPU=2370 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=0.5378 (classification=0.2718, bbox_regression=0.2660), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.7744 (classification=0.4522, bbox_regression=0.3222), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7945, LOSS_CLASSIFICATION=0.4439, LOSS_BBOX_REGRESSION=0.3506, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2525 MiB
[RTN] tracker > rodada 13 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2525 MiB, RAM pico=5730 MiB, energia GPU=2209 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.7685 (classification=0.3791, bbox_regression=0.3893), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.6761 (classification=0.3087, bbox_regression=0.3674), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8575, LOSS_CLASSIFICATION=0.4802, LOSS_BBOX_REGRESSION=0.3773, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2643 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2643 MiB, RAM pico=5748 MiB, energia GPU=2083 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.11s, RAM pico=5341 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=18.93 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 13: PRECISION=0.7459, RECALL=0.8922, F1=0.8125, AP_TESE=0.8135, AP_VOC=0.8763, AP50=0.5872, F1_IOU50=0.6518, THRESHOLD=0.5000, PREDICTIONS=366.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8314
[RTN] fl/ckpt > sem melhora: AP atual=0.8763, melhor=0.8896 (rodada 11)
[RTN] fl/srv > rodada 13/30 concluida em 45s; loss_treino=0.8706, F1_val=0.8125, AP_VOC_val=0.8763
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.6871 (classification=0.3272, bbox_regression=0.3599), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7239, LOSS_CLASSIFICATION=0.3489, LOSS_BBOX_REGRESSION=0.3750, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2552 MiB
[RTN] tracker > rodada 14 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2552 MiB, RAM pico=5802 MiB, energia GPU=1441 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=0.7975 (classification=0.4299, bbox_regression=0.3676), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8801, LOSS_CLASSIFICATION=0.4978, LOSS_BBOX_REGRESSION=0.3823, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2597 MiB
[RTN] tracker > rodada 14 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2597 MiB, RAM pico=5797 MiB, energia GPU=1366 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.9030 (classification=0.4997, bbox_regression=0.4033), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=0.9464 (classification=0.5256, bbox_regression=0.4208), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9083, LOSS_CLASSIFICATION=0.5065, LOSS_BBOX_REGRESSION=0.4018, BOXES=5791.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 14 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2638 MiB, RAM pico=5804 MiB, energia GPU=2371 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=0.7916 (classification=0.5319, bbox_regression=0.2598), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.5227 (classification=0.2906, bbox_regression=0.2322), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8765, LOSS_CLASSIFICATION=0.5443, LOSS_BBOX_REGRESSION=0.3322, BOXES=852.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 14 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5730 MiB, energia GPU=2226 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.7722 (classification=0.3907, bbox_regression=0.3815), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.7103 (classification=0.3609, bbox_regression=0.3494), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7427, LOSS_CLASSIFICATION=0.3774, LOSS_BBOX_REGRESSION=0.3653, BOXES=3221.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.5s (9.4s/epoca), VRAM pico=2651 MiB, RAM pico=5766 MiB, energia GPU=2153 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.11s, RAM pico=5342 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=20.39 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 14: PRECISION=0.7664, RECALL=0.8791, F1=0.8189, AP_TESE=0.8136, AP_VOC=0.8853, AP50=0.6771, F1_IOU50=0.7002, THRESHOLD=0.5000, PREDICTIONS=351.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8366
[RTN] fl/ckpt > sem melhora: AP atual=0.8853, melhor=0.8896 (rodada 11)
[RTN] fl/srv > rodada 14/30 concluida em 46s; loss_treino=0.8321, F1_val=0.8189, AP_VOC_val=0.8853
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.7065 (classification=0.3349, bbox_regression=0.3715), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7202, LOSS_CLASSIFICATION=0.3469, LOSS_BBOX_REGRESSION=0.3732, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2550 MiB, RAM pico=5785 MiB, energia GPU=1516 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.7700 (classification=0.4083, bbox_regression=0.3617), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8605, LOSS_CLASSIFICATION=0.4800, LOSS_BBOX_REGRESSION=0.3805, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 15 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5764 MiB, energia GPU=1250 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=0.9907 (classification=0.5646, bbox_regression=0.4261), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=0.8559 (classification=0.4628, bbox_regression=0.3931), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8820, LOSS_CLASSIFICATION=0.4834, LOSS_BBOX_REGRESSION=0.3986, BOXES=5773.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2641 MiB
[RTN] tracker > rodada 15 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2641 MiB, RAM pico=5780 MiB, energia GPU=2368 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=2.2654 (classification=2.0172, bbox_regression=0.2482), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.7001 (classification=0.3201, bbox_regression=0.3801), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7816, LOSS_CLASSIFICATION=0.4430, LOSS_BBOX_REGRESSION=0.3387, BOXES=829.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 15 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2522 MiB, RAM pico=5722 MiB, energia GPU=2217 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.7960 (classification=0.3929, bbox_regression=0.4031), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.7773 (classification=0.3817, bbox_regression=0.3956), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7790, LOSS_CLASSIFICATION=0.4184, LOSS_BBOX_REGRESSION=0.3606, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2642 MiB, RAM pico=5767 MiB, energia GPU=2140 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.11s, RAM pico=5350 MiB (+12; modelos em memoria=972 MiB), comunicacao acumulada=21.84 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 15: PRECISION=0.7762, RECALL=0.8725, F1=0.8215, AP_TESE=0.8092, AP_VOC=0.8908, AP50=0.6753, F1_IOU50=0.7077, THRESHOLD=0.5000, PREDICTIONS=344.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8424
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8896 -> 0.8908 na rodada 15; limiar escolhido=0.55
[RTN] fl/srv > rodada 15/30 concluida em 46s; loss_treino=0.8078, F1_val=0.8215, AP_VOC_val=0.8908
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.7613 (classification=0.4062, bbox_regression=0.3551), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7305, LOSS_CLASSIFICATION=0.3592, LOSS_BBOX_REGRESSION=0.3713, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5805 MiB, energia GPU=1498 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.8135 (classification=0.4534, bbox_regression=0.3600), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8472, LOSS_CLASSIFICATION=0.4715, LOSS_BBOX_REGRESSION=0.3757, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2593 MiB
[RTN] tracker > rodada 16 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2593 MiB, RAM pico=5815 MiB, energia GPU=1343 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=0.9085 (classification=0.4939, bbox_regression=0.4146), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8403 (classification=0.4682, bbox_regression=0.3720), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8729, LOSS_CLASSIFICATION=0.4825, LOSS_BBOX_REGRESSION=0.3904, BOXES=5801.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 16 cliente 2: treino=10.8s (10.7s/epoca), VRAM pico=2637 MiB, RAM pico=5808 MiB, energia GPU=2429 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=0.5353 (classification=0.2729, bbox_regression=0.2624), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.7797 (classification=0.4261, bbox_regression=0.3536), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.6629, LOSS_CLASSIFICATION=0.3328, LOSS_BBOX_REGRESSION=0.3301, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2531 MiB
[RTN] tracker > rodada 16 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2531 MiB, RAM pico=5730 MiB, energia GPU=2343 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.7911 (classification=0.4333, bbox_regression=0.3578), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.6943 (classification=0.3460, bbox_regression=0.3483), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7295, LOSS_CLASSIFICATION=0.3726, LOSS_BBOX_REGRESSION=0.3569, BOXES=3195.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2645 MiB, RAM pico=5789 MiB, energia GPU=2212 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.12s, RAM pico=5353 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=23.30 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=40, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 16: PRECISION=0.7797, RECALL=0.8791, F1=0.8264, AP_TESE=0.8117, AP_VOC=0.8837, AP50=0.6213, F1_IOU50=0.6851, THRESHOLD=0.5000, PREDICTIONS=345.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8336
[RTN] fl/ckpt > sem melhora: AP atual=0.8837, melhor=0.8908 (rodada 15)
[RTN] fl/srv > rodada 16/30 concluida em 47s; loss_treino=0.7660, F1_val=0.8264, AP_VOC_val=0.8837
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.6759 (classification=0.3161, bbox_regression=0.3598), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7100, LOSS_CLASSIFICATION=0.3414, LOSS_BBOX_REGRESSION=0.3685, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2552 MiB
[RTN] tracker > rodada 17 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2552 MiB, RAM pico=5811 MiB, energia GPU=1381 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=0.8024 (classification=0.4479, bbox_regression=0.3546), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8423, LOSS_CLASSIFICATION=0.4722, LOSS_BBOX_REGRESSION=0.3701, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 17 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5800 MiB, energia GPU=1198 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.8270 (classification=0.4454, bbox_regression=0.3816), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=0.7945 (classification=0.4160, bbox_regression=0.3784), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8691, LOSS_CLASSIFICATION=0.4758, LOSS_BBOX_REGRESSION=0.3933, BOXES=5782.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2634 MiB
[RTN] tracker > rodada 17 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2634 MiB, RAM pico=5812 MiB, energia GPU=2238 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.6892 (classification=0.3349, bbox_regression=0.3542), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=1.0588 (classification=0.7102, bbox_regression=0.3486), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.6734, LOSS_CLASSIFICATION=0.3350, LOSS_BBOX_REGRESSION=0.3384, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2526 MiB
[RTN] tracker > rodada 17 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2526 MiB, RAM pico=5745 MiB, energia GPU=2111 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.7181 (classification=0.3169, bbox_regression=0.4012), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.5979 (classification=0.2641, bbox_regression=0.3338), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7212, LOSS_CLASSIFICATION=0.3591, LOSS_BBOX_REGRESSION=0.3621, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2645 MiB
[RTN] tracker > rodada 17 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2645 MiB, RAM pico=5787 MiB, energia GPU=2001 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.12s, RAM pico=5353 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=24.76 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 17: PRECISION=0.7800, RECALL=0.8922, F1=0.8323, AP_TESE=0.8350, AP_VOC=0.9026, AP50=0.6774, F1_IOU50=0.7012, THRESHOLD=0.5000, PREDICTIONS=350.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8344
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8908 -> 0.9026 na rodada 17; limiar escolhido=0.60
[RTN] fl/srv > rodada 17/30 concluida em 47s; loss_treino=0.7620, F1_val=0.8323, AP_VOC_val=0.9026
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.7042 (classification=0.3348, bbox_regression=0.3693), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7135, LOSS_CLASSIFICATION=0.3449, LOSS_BBOX_REGRESSION=0.3686, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 18 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5830 MiB, energia GPU=1363 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=0.8300 (classification=0.4756, bbox_regression=0.3544), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8345, LOSS_CLASSIFICATION=0.4652, LOSS_BBOX_REGRESSION=0.3693, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2589 MiB
[RTN] tracker > rodada 18 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5808 MiB, energia GPU=1253 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.7944 (classification=0.4250, bbox_regression=0.3693), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.7702 (classification=0.3953, bbox_regression=0.3749), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8528, LOSS_CLASSIFICATION=0.4654, LOSS_BBOX_REGRESSION=0.3874, BOXES=5781.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 18 cliente 2: treino=10.6s (10.5s/epoca), VRAM pico=2636 MiB, RAM pico=5804 MiB, energia GPU=2191 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.9075 (classification=0.5339, bbox_regression=0.3735), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.5987 (classification=0.2588, bbox_regression=0.3399), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7182, LOSS_CLASSIFICATION=0.3839, LOSS_BBOX_REGRESSION=0.3343, BOXES=896.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2530 MiB
[RTN] tracker > rodada 18 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2530 MiB, RAM pico=5778 MiB, energia GPU=2098 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=0.7356 (classification=0.3587, bbox_regression=0.3769), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.6867 (classification=0.3146, bbox_regression=0.3721), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7883, LOSS_CLASSIFICATION=0.4356, LOSS_BBOX_REGRESSION=0.3527, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2651 MiB, RAM pico=5770 MiB, energia GPU=1979 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.11s, RAM pico=5354 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=26.21 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 18: PRECISION=0.7589, RECALL=0.9052, F1=0.8256, AP_TESE=0.8354, AP_VOC=0.8928, AP50=0.6808, F1_IOU50=0.7004, THRESHOLD=0.5000, PREDICTIONS=365.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8333
[RTN] fl/ckpt > sem melhora: AP atual=0.8928, melhor=0.9026 (rodada 17)
[RTN] fl/srv > rodada 18/30 concluida em 45s; loss_treino=0.7829, F1_val=0.8256, AP_VOC_val=0.8928
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.7055 (classification=0.3483, bbox_regression=0.3573), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7005, LOSS_CLASSIFICATION=0.3353, LOSS_BBOX_REGRESSION=0.3652, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2550 MiB, RAM pico=5781 MiB, energia GPU=1321 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=0.7143 (classification=0.3579, bbox_regression=0.3564), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8307, LOSS_CLASSIFICATION=0.4631, LOSS_BBOX_REGRESSION=0.3676, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2587 MiB
[RTN] tracker > rodada 19 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2587 MiB, RAM pico=5772 MiB, energia GPU=1239 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=0.9411 (classification=0.5511, bbox_regression=0.3899), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.6424 (classification=0.2913, bbox_regression=0.3511), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8401, LOSS_CLASSIFICATION=0.4539, LOSS_BBOX_REGRESSION=0.3862, BOXES=5769.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2643 MiB
[RTN] tracker > rodada 19 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2643 MiB, RAM pico=5784 MiB, energia GPU=2221 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=0.3693 (classification=0.1634, bbox_regression=0.2059), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.7127 (classification=0.3760, bbox_regression=0.3367), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7877, LOSS_CLASSIFICATION=0.4562, LOSS_BBOX_REGRESSION=0.3314, BOXES=871.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2518 MiB
[RTN] tracker > rodada 19 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2518 MiB, RAM pico=5742 MiB, energia GPU=2071 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.7136 (classification=0.3539, bbox_regression=0.3597), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.6312 (classification=0.3051, bbox_regression=0.3261), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7820, LOSS_CLASSIFICATION=0.4309, LOSS_BBOX_REGRESSION=0.3511, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2653 MiB
[RTN] tracker > rodada 19 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2653 MiB, RAM pico=5815 MiB, energia GPU=2008 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.14s, RAM pico=5369 MiB (+10; modelos em memoria=972 MiB), comunicacao acumulada=27.67 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 19: PRECISION=0.7631, RECALL=0.9052, F1=0.8281, AP_TESE=0.8366, AP_VOC=0.8966, AP50=0.6979, F1_IOU50=0.7085, THRESHOLD=0.5000, PREDICTIONS=363.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8385
[RTN] fl/ckpt > sem melhora: AP atual=0.8966, melhor=0.9026 (rodada 17)
[RTN] fl/srv > rodada 19/30 concluida em 45s; loss_treino=0.7923, F1_val=0.8281, AP_VOC_val=0.8966
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.6537 (classification=0.2824, bbox_regression=0.3713), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7022, LOSS_CLASSIFICATION=0.3370, LOSS_BBOX_REGRESSION=0.3652, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5856 MiB, energia GPU=1288 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.8980 (classification=0.5233, bbox_regression=0.3747), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8294, LOSS_CLASSIFICATION=0.4644, LOSS_BBOX_REGRESSION=0.3650, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2591 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2591 MiB, RAM pico=5798 MiB, energia GPU=1039 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.9803 (classification=0.5632, bbox_regression=0.4171), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.7571 (classification=0.3934, bbox_regression=0.3636), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8593, LOSS_CLASSIFICATION=0.4779, LOSS_BBOX_REGRESSION=0.3814, BOXES=5740.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 20 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2640 MiB, RAM pico=5837 MiB, energia GPU=1716 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.6518 (classification=0.3165, bbox_regression=0.3353), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.4550 (classification=0.1699, bbox_regression=0.2850), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.6924, LOSS_CLASSIFICATION=0.3655, LOSS_BBOX_REGRESSION=0.3268, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2530 MiB
[RTN] tracker > rodada 20 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2530 MiB, RAM pico=5798 MiB, energia GPU=1911 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.5985 (classification=0.2606, bbox_regression=0.3380), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.8133 (classification=0.4229, bbox_regression=0.3903), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8230, LOSS_CLASSIFICATION=0.4727, LOSS_BBOX_REGRESSION=0.3503, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2652 MiB, RAM pico=5799 MiB, energia GPU=1976 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.13s, RAM pico=5371 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=29.12 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 20: PRECISION=0.7380, RECALL=0.9020, F1=0.8118, AP_TESE=0.8328, AP_VOC=0.8922, AP50=0.6679, F1_IOU50=0.6824, THRESHOLD=0.5000, PREDICTIONS=374.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8316
[RTN] fl/ckpt > sem melhora: AP atual=0.8922, melhor=0.9026 (rodada 17)
[RTN] fl/srv > rodada 20/30 concluida em 45s; loss_treino=0.7838, F1_val=0.8118, AP_VOC_val=0.8922
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.7350 (classification=0.3605, bbox_regression=0.3745), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7068, LOSS_CLASSIFICATION=0.3442, LOSS_BBOX_REGRESSION=0.3625, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2547 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5793 MiB, energia GPU=1364 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=0.9177 (classification=0.5386, bbox_regression=0.3791), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8274, LOSS_CLASSIFICATION=0.4628, LOSS_BBOX_REGRESSION=0.3646, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2590 MiB
[RTN] tracker > rodada 21 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5809 MiB, energia GPU=1280 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.7960 (classification=0.4215, bbox_regression=0.3745), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=0.7537 (classification=0.3927, bbox_regression=0.3610), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8501, LOSS_CLASSIFICATION=0.4639, LOSS_BBOX_REGRESSION=0.3862, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2640 MiB
[RTN] tracker > rodada 21 cliente 2: treino=10.9s (10.8s/epoca), VRAM pico=2640 MiB, RAM pico=5790 MiB, energia GPU=2241 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.6565 (classification=0.2996, bbox_regression=0.3569), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=0.6024 (classification=0.2955, bbox_regression=0.3069), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.6905, LOSS_CLASSIFICATION=0.3556, LOSS_BBOX_REGRESSION=0.3348, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2528 MiB
[RTN] tracker > rodada 21 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2528 MiB, RAM pico=5786 MiB, energia GPU=2007 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.5452 (classification=0.2230, bbox_regression=0.3223), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=0.6198 (classification=0.2746, bbox_regression=0.3452), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7013, LOSS_CLASSIFICATION=0.3541, LOSS_BBOX_REGRESSION=0.3472, BOXES=3207.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2648 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2648 MiB, RAM pico=5786 MiB, energia GPU=1995 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.11s, RAM pico=5369 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=30.58 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 21: PRECISION=0.7722, RECALL=0.9085, F1=0.8348, AP_TESE=0.8373, AP_VOC=0.8978, AP50=0.6618, F1_IOU50=0.6967, THRESHOLD=0.5000, PREDICTIONS=360.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8393
[RTN] fl/ckpt > sem melhora: AP atual=0.8978, melhor=0.9026 (rodada 17)
[RTN] fl/srv > rodada 21/30 concluida em 46s; loss_treino=0.7543, F1_val=0.8348, AP_VOC_val=0.8978
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.7283 (classification=0.3579, bbox_regression=0.3704), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7035, LOSS_CLASSIFICATION=0.3391, LOSS_BBOX_REGRESSION=0.3644, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2553 MiB
[RTN] tracker > rodada 22 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2553 MiB, RAM pico=5811 MiB, energia GPU=1348 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.8540 (classification=0.4878, bbox_regression=0.3662), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8304, LOSS_CLASSIFICATION=0.4667, LOSS_BBOX_REGRESSION=0.3638, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2592 MiB
[RTN] tracker > rodada 22 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2592 MiB, RAM pico=5822 MiB, energia GPU=1227 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.7342 (classification=0.3869, bbox_regression=0.3473), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.6758 (classification=0.3440, bbox_regression=0.3318), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8615, LOSS_CLASSIFICATION=0.4758, LOSS_BBOX_REGRESSION=0.3856, BOXES=5745.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2636 MiB
[RTN] tracker > rodada 22 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2636 MiB, RAM pico=5782 MiB, energia GPU=2262 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.6169 (classification=0.2805, bbox_regression=0.3365), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=0.5106 (classification=0.2067, bbox_regression=0.3039), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6616, LOSS_CLASSIFICATION=0.3485, LOSS_BBOX_REGRESSION=0.3131, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 22 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2523 MiB, RAM pico=5759 MiB, energia GPU=1973 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.6455 (classification=0.2973, bbox_regression=0.3482), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=0.5512 (classification=0.2557, bbox_regression=0.2955), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7031, LOSS_CLASSIFICATION=0.3547, LOSS_BBOX_REGRESSION=0.3484, BOXES=3187.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2650 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2650 MiB, RAM pico=5785 MiB, energia GPU=1983 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.11s, RAM pico=5364 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=32.04 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 22: PRECISION=0.7756, RECALL=0.8922, F1=0.8298, AP_TESE=0.8310, AP_VOC=0.8937, AP50=0.6729, F1_IOU50=0.6960, THRESHOLD=0.5000, PREDICTIONS=352.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8397
[RTN] fl/ckpt > sem melhora: AP atual=0.8937, melhor=0.9026 (rodada 17)
[RTN] fl/srv > rodada 22/30 concluida em 45s; loss_treino=0.7506, F1_val=0.8298, AP_VOC_val=0.8937
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.7030 (classification=0.3414, bbox_regression=0.3616), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6973, LOSS_CLASSIFICATION=0.3351, LOSS_BBOX_REGRESSION=0.3622, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5790 MiB, energia GPU=1385 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.8336 (classification=0.4606, bbox_regression=0.3730), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8327, LOSS_CLASSIFICATION=0.4694, LOSS_BBOX_REGRESSION=0.3633, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2592 MiB
[RTN] tracker > rodada 23 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2592 MiB, RAM pico=5781 MiB, energia GPU=1259 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.7302 (classification=0.3753, bbox_regression=0.3549), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.8475 (classification=0.4683, bbox_regression=0.3792), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8334, LOSS_CLASSIFICATION=0.4545, LOSS_BBOX_REGRESSION=0.3788, BOXES=5762.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2633 MiB
[RTN] tracker > rodada 23 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2633 MiB, RAM pico=5779 MiB, energia GPU=2169 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=2.6733 (classification=2.4464, bbox_regression=0.2269), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.6849 (classification=0.3202, bbox_regression=0.3647), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7468, LOSS_CLASSIFICATION=0.4226, LOSS_BBOX_REGRESSION=0.3242, BOXES=887.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2528 MiB
[RTN] tracker > rodada 23 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2528 MiB, RAM pico=5759 MiB, energia GPU=2048 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.7067 (classification=0.3550, bbox_regression=0.3517), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.5603 (classification=0.2358, bbox_regression=0.3245), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7392, LOSS_CLASSIFICATION=0.3868, LOSS_BBOX_REGRESSION=0.3524, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2647 MiB, RAM pico=5792 MiB, energia GPU=1913 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.10s, RAM pico=5367 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=33.49 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 23: PRECISION=0.7684, RECALL=0.8889, F1=0.8242, AP_TESE=0.8229, AP_VOC=0.8951, AP50=0.6484, F1_IOU50=0.6879, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8377
[RTN] fl/ckpt > sem melhora: AP atual=0.8951, melhor=0.9026 (rodada 17)
[RTN] fl/srv > rodada 23/30 concluida em 45s; loss_treino=0.7712, F1_val=0.8242, AP_VOC_val=0.8951
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.6760 (classification=0.3104, bbox_regression=0.3657), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7002, LOSS_CLASSIFICATION=0.3388, LOSS_BBOX_REGRESSION=0.3613, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2550 MiB, RAM pico=5834 MiB, energia GPU=1325 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=1.0705 (classification=0.6690, bbox_regression=0.4015), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8139, LOSS_CLASSIFICATION=0.4500, LOSS_BBOX_REGRESSION=0.3639, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2592 MiB
[RTN] tracker > rodada 24 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2592 MiB, RAM pico=5833 MiB, energia GPU=1277 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.8938 (classification=0.5045, bbox_regression=0.3893), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.8421 (classification=0.4635, bbox_regression=0.3787), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8440, LOSS_CLASSIFICATION=0.4611, LOSS_BBOX_REGRESSION=0.3829, BOXES=5796.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2639 MiB
[RTN] tracker > rodada 24 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5785 MiB, energia GPU=2221 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=2.7900 (classification=2.4879, bbox_regression=0.3021), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.5801 (classification=0.2305, bbox_regression=0.3497), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7072, LOSS_CLASSIFICATION=0.3832, LOSS_BBOX_REGRESSION=0.3239, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 24 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2521 MiB, RAM pico=5756 MiB, energia GPU=1985 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.6711 (classification=0.3088, bbox_regression=0.3622), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.7065 (classification=0.3398, bbox_regression=0.3667), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6909, LOSS_CLASSIFICATION=0.3410, LOSS_BBOX_REGRESSION=0.3500, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2655 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2655 MiB, RAM pico=5805 MiB, energia GPU=1904 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.10s, RAM pico=5368 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=34.95 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 24: PRECISION=0.7562, RECALL=0.8922, F1=0.8186, AP_TESE=0.8313, AP_VOC=0.8992, AP50=0.6643, F1_IOU50=0.6867, THRESHOLD=0.5000, PREDICTIONS=361.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8361
[RTN] fl/ckpt > sem melhora: AP atual=0.8992, melhor=0.9026 (rodada 17)
[RTN] fl/srv > rodada 24/30 concluida em 45s; loss_treino=0.7515, F1_val=0.8186, AP_VOC_val=0.8992
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.7726 (classification=0.4169, bbox_regression=0.3557), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7036, LOSS_CLASSIFICATION=0.3422, LOSS_BBOX_REGRESSION=0.3613, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5803 MiB, energia GPU=1384 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7279 (classification=0.3977, bbox_regression=0.3302), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8116, LOSS_CLASSIFICATION=0.4473, LOSS_BBOX_REGRESSION=0.3643, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2593 MiB
[RTN] tracker > rodada 25 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5801 MiB, energia GPU=1240 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.7951 (classification=0.4124, bbox_regression=0.3827), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.7700 (classification=0.4053, bbox_regression=0.3648), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8625, LOSS_CLASSIFICATION=0.4818, LOSS_BBOX_REGRESSION=0.3807, BOXES=5723.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 25 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2636 MiB, RAM pico=5784 MiB, energia GPU=2136 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.6946 (classification=0.3080, bbox_regression=0.3866), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.7706 (classification=0.4097, bbox_regression=0.3609), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6985, LOSS_CLASSIFICATION=0.3775, LOSS_BBOX_REGRESSION=0.3210, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2520 MiB
[RTN] tracker > rodada 25 cliente 3: treino=9.9s (9.8s/epoca), VRAM pico=2520 MiB, RAM pico=5758 MiB, energia GPU=2034 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.5549 (classification=0.2347, bbox_regression=0.3201), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.6982 (classification=0.3252, bbox_regression=0.3731), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7348, LOSS_CLASSIFICATION=0.3920, LOSS_BBOX_REGRESSION=0.3429, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2652 MiB, RAM pico=5787 MiB, energia GPU=1927 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.11s, RAM pico=5366 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=36.41 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 25: PRECISION=0.7755, RECALL=0.8693, F1=0.8197, AP_TESE=0.8103, AP_VOC=0.8910, AP50=0.6521, F1_IOU50=0.6841, THRESHOLD=0.5000, PREDICTIONS=343.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8331
[RTN] fl/ckpt > sem melhora: AP atual=0.8910, melhor=0.9026 (rodada 17)
[RTN] fl/srv > rodada 25/30 concluida em 45s; loss_treino=0.7641, F1_val=0.8197, AP_VOC_val=0.8910
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.6671 (classification=0.3090, bbox_regression=0.3581), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7002, LOSS_CLASSIFICATION=0.3391, LOSS_BBOX_REGRESSION=0.3612, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2547 MiB
[RTN] tracker > rodada 26 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2547 MiB, RAM pico=5820 MiB, energia GPU=1368 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.7844 (classification=0.4201, bbox_regression=0.3643), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8246, LOSS_CLASSIFICATION=0.4594, LOSS_BBOX_REGRESSION=0.3651, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2597 MiB
[RTN] tracker > rodada 26 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2597 MiB, RAM pico=5838 MiB, energia GPU=1179 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=1.0467 (classification=0.6253, bbox_regression=0.4213), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.7708 (classification=0.4218, bbox_regression=0.3489), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8679, LOSS_CLASSIFICATION=0.4924, LOSS_BBOX_REGRESSION=0.3754, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2639 MiB
[RTN] tracker > rodada 26 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2639 MiB, RAM pico=5807 MiB, energia GPU=2191 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.5535 (classification=0.2684, bbox_regression=0.2851), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.5196 (classification=0.2108, bbox_regression=0.3088), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7066, LOSS_CLASSIFICATION=0.3872, LOSS_BBOX_REGRESSION=0.3194, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2523 MiB
[RTN] tracker > rodada 26 cliente 3: treino=9.3s (9.3s/epoca), VRAM pico=2523 MiB, RAM pico=5782 MiB, energia GPU=1911 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.5588 (classification=0.2298, bbox_regression=0.3289), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.5755 (classification=0.2652, bbox_regression=0.3103), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6983, LOSS_CLASSIFICATION=0.3463, LOSS_BBOX_REGRESSION=0.3521, BOXES=3224.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2643 MiB
[RTN] tracker > rodada 26 cliente 4: treino=8.8s (8.8s/epoca), VRAM pico=2643 MiB, RAM pico=5768 MiB, energia GPU=1865 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.10s, RAM pico=5368 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=37.86 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 26: PRECISION=0.7654, RECALL=0.8954, F1=0.8253, AP_TESE=0.8350, AP_VOC=0.9011, AP50=0.6668, F1_IOU50=0.6988, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8354
[RTN] fl/ckpt > sem melhora: AP atual=0.9011, melhor=0.9026 (rodada 17)
[RTN] fl/srv > rodada 26/30 concluida em 43s; loss_treino=0.7605, F1_val=0.8253, AP_VOC_val=0.9011
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6926 (classification=0.3311, bbox_regression=0.3615), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7014, LOSS_CLASSIFICATION=0.3407, LOSS_BBOX_REGRESSION=0.3607, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2551 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.2s (6.2s/epoca), VRAM pico=2551 MiB, RAM pico=5814 MiB, energia GPU=1318 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8740 (classification=0.4951, bbox_regression=0.3788), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8289, LOSS_CLASSIFICATION=0.4627, LOSS_BBOX_REGRESSION=0.3662, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2591 MiB
[RTN] tracker > rodada 27 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2591 MiB, RAM pico=5791 MiB, energia GPU=1170 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.7954 (classification=0.4131, bbox_regression=0.3822), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=0.8865 (classification=0.4802, bbox_regression=0.4064), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8384, LOSS_CLASSIFICATION=0.4588, LOSS_BBOX_REGRESSION=0.3796, BOXES=5747.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2635 MiB
[RTN] tracker > rodada 27 cliente 2: treino=10.0s (10.0s/epoca), VRAM pico=2635 MiB, RAM pico=5789 MiB, energia GPU=2120 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.7544 (classification=0.4072, bbox_regression=0.3472), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.5934 (classification=0.2431, bbox_regression=0.3503), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7363, LOSS_CLASSIFICATION=0.4084, LOSS_BBOX_REGRESSION=0.3278, BOXES=841.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 27 cliente 3: treino=9.0s (9.0s/epoca), VRAM pico=2522 MiB, RAM pico=5762 MiB, energia GPU=1929 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.6895 (classification=0.3442, bbox_regression=0.3453), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.7383 (classification=0.3710, bbox_regression=0.3673), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7242, LOSS_CLASSIFICATION=0.3743, LOSS_BBOX_REGRESSION=0.3499, BOXES=3200.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2647 MiB
[RTN] tracker > rodada 27 cliente 4: treino=8.7s (8.7s/epoca), VRAM pico=2647 MiB, RAM pico=5809 MiB, energia GPU=1791 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.10s, RAM pico=5384 MiB (+14; modelos em memoria=972 MiB), comunicacao acumulada=39.32 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 27: PRECISION=0.7781, RECALL=0.8824, F1=0.8270, AP_TESE=0.8271, AP_VOC=0.8989, AP50=0.6634, F1_IOU50=0.6922, THRESHOLD=0.5000, PREDICTIONS=347.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8360
[RTN] fl/ckpt > sem melhora: AP atual=0.8989, melhor=0.9026 (rodada 17)
[RTN] fl/srv > rodada 27/30 concluida em 42s; loss_treino=0.7667, F1_val=0.8270, AP_VOC_val=0.8989
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7772 (classification=0.3850, bbox_regression=0.3922), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7041, LOSS_CLASSIFICATION=0.3444, LOSS_BBOX_REGRESSION=0.3597, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2551 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.3s (6.3s/epoca), VRAM pico=2551 MiB, RAM pico=5833 MiB, energia GPU=1318 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.8484 (classification=0.4646, bbox_regression=0.3837), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8234, LOSS_CLASSIFICATION=0.4587, LOSS_BBOX_REGRESSION=0.3648, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2597 MiB
[RTN] tracker > rodada 28 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2597 MiB, RAM pico=5848 MiB, energia GPU=1251 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.8041 (classification=0.4087, bbox_regression=0.3953), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.8433 (classification=0.4547, bbox_regression=0.3885), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8579, LOSS_CLASSIFICATION=0.4798, LOSS_BBOX_REGRESSION=0.3780, BOXES=5765.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 28 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2639 MiB, RAM pico=5819 MiB, energia GPU=2211 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.5246 (classification=0.2090, bbox_regression=0.3156), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.5598 (classification=0.2296, bbox_regression=0.3301), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7493, LOSS_CLASSIFICATION=0.4194, LOSS_BBOX_REGRESSION=0.3299, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2525 MiB
[RTN] tracker > rodada 28 cliente 3: treino=9.4s (9.4s/epoca), VRAM pico=2525 MiB, RAM pico=5793 MiB, energia GPU=1997 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=0.9500 (classification=0.5224, bbox_regression=0.4276), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.7971 (classification=0.4357, bbox_regression=0.3614), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7399, LOSS_CLASSIFICATION=0.3905, LOSS_BBOX_REGRESSION=0.3493, BOXES=3248.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2651 MiB, RAM pico=5812 MiB, energia GPU=1903 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.14s, RAM pico=5383 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=40.77 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 28: PRECISION=0.7775, RECALL=0.8791, F1=0.8252, AP_TESE=0.8217, AP_VOC=0.8938, AP50=0.6600, F1_IOU50=0.6933, THRESHOLD=0.5000, PREDICTIONS=346.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8336
[RTN] fl/ckpt > sem melhora: AP atual=0.8938, melhor=0.9026 (rodada 17)
[RTN] fl/srv > rodada 28/30 concluida em 44s; loss_treino=0.7778, F1_val=0.8252, AP_VOC_val=0.8938
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.6479 (classification=0.3006, bbox_regression=0.3473), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7020, LOSS_CLASSIFICATION=0.3406, LOSS_BBOX_REGRESSION=0.3614, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 29 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5820 MiB, energia GPU=1361 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=0.7833 (classification=0.4164, bbox_regression=0.3669), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8209, LOSS_CLASSIFICATION=0.4546, LOSS_BBOX_REGRESSION=0.3664, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 29 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5816 MiB, energia GPU=1271 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=1.0516 (classification=0.6805, bbox_regression=0.3711), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.8486 (classification=0.4807, bbox_regression=0.3679), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8514, LOSS_CLASSIFICATION=0.4716, LOSS_BBOX_REGRESSION=0.3798, BOXES=5775.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 29 cliente 2: treino=10.1s (10.1s/epoca), VRAM pico=2638 MiB, RAM pico=5811 MiB, energia GPU=2155 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=0.8221 (classification=0.4506, bbox_regression=0.3715), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.4808 (classification=0.2219, bbox_regression=0.2589), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6993, LOSS_CLASSIFICATION=0.3928, LOSS_BBOX_REGRESSION=0.3065, BOXES=752.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 29 cliente 3: treino=9.4s (9.4s/epoca), VRAM pico=2524 MiB, RAM pico=5785 MiB, energia GPU=1993 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.6015 (classification=0.2564, bbox_regression=0.3450), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.7544 (classification=0.3950, bbox_regression=0.3594), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7052, LOSS_CLASSIFICATION=0.3631, LOSS_BBOX_REGRESSION=0.3421, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2647 MiB
[RTN] tracker > rodada 29 cliente 4: treino=8.9s (8.8s/epoca), VRAM pico=2647 MiB, RAM pico=5781 MiB, energia GPU=1835 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.11s, RAM pico=5383 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=42.23 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 29: PRECISION=0.7655, RECALL=0.8856, F1=0.8212, AP_TESE=0.8192, AP_VOC=0.8953, AP50=0.6597, F1_IOU50=0.6848, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8302
[RTN] fl/ckpt > sem melhora: AP atual=0.8953, melhor=0.9026 (rodada 17)
[RTN] fl/srv > rodada 29/30 concluida em 44s; loss_treino=0.7560, F1_val=0.8212, AP_VOC_val=0.8953
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.7712 (classification=0.3933, bbox_regression=0.3779), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7041, LOSS_CLASSIFICATION=0.3445, LOSS_BBOX_REGRESSION=0.3595, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 30 cliente 0: treino=6.4s (6.3s/epoca), VRAM pico=2548 MiB, RAM pico=5866 MiB, energia GPU=1297 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9035 (classification=0.4991, bbox_regression=0.4045), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8281, LOSS_CLASSIFICATION=0.4619, LOSS_BBOX_REGRESSION=0.3662, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 30 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2588 MiB, RAM pico=5846 MiB, energia GPU=1192 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.7104 (classification=0.3429, bbox_regression=0.3674), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.9741 (classification=0.5762, bbox_regression=0.3980), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8237, LOSS_CLASSIFICATION=0.4474, LOSS_BBOX_REGRESSION=0.3763, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 30 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2637 MiB, RAM pico=5809 MiB, energia GPU=2206 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.5429 (classification=0.2353, bbox_regression=0.3076), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.5806 (classification=0.2724, bbox_regression=0.3082), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7356, LOSS_CLASSIFICATION=0.4103, LOSS_BBOX_REGRESSION=0.3254, BOXES=806.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2521 MiB
[RTN] tracker > rodada 30 cliente 3: treino=9.4s (9.4s/epoca), VRAM pico=2521 MiB, RAM pico=5783 MiB, energia GPU=1978 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.7971 (classification=0.4273, bbox_regression=0.3698), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.6628 (classification=0.3286, bbox_regression=0.3342), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7070, LOSS_CLASSIFICATION=0.3621, LOSS_BBOX_REGRESSION=0.3449, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2644 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.0s (9.0s/epoca), VRAM pico=2644 MiB, RAM pico=5821 MiB, energia GPU=1840 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.10s, RAM pico=5384 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=43.69 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 30: PRECISION=0.7739, RECALL=0.8725, F1=0.8203, AP_TESE=0.8118, AP_VOC=0.8935, AP50=0.6542, F1_IOU50=0.6851, THRESHOLD=0.5000, PREDICTIONS=345.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8269
[RTN] fl/ckpt > sem melhora: AP atual=0.8935, melhor=0.9026 (rodada 17)
[RTN] fl/srv > rodada 30/30 concluida em 44s; loss_treino=0.7593, F1_val=0.8203, AP_VOC_val=0.8935
[RTN] OK: treino federado (fednova) | 1362.3s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 17 com limiar 0.60
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=42, acertos(IoU 0.1)=31
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=22, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=35, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=23, acertos(IoU 0.1)=18
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=17, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=25, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=53, acertos(IoU 0.1)=37
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 18/40: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=18, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste 19/40: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 20/40: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 21/40: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste 22/40: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 23/40: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste 24/40: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 25/40: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 26/40: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 27/40: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=15, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=28, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=24, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8328, RECALL=0.8762, F1=0.8540, AP_TESE=0.8367, AP_VOC=0.9239, AP50=0.6697, F1_IOU50=0.7143, THRESHOLD=0.5000, PREDICTIONS=646.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.60 (escolhido na validacao): PRECISION=0.8824, RECALL=0.8062, F1=0.8426, AP_TESE=0.7772, AP_VOC=0.9239, AP50=0.6697, F1_IOU50=0.7098, THRESHOLD=0.6000, PREDICTIONS=561.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.093s +- 0.002s, RAM +54 MiB (modelos em memoria=972 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.169s +- 0.003s, RAM +170 MiB (modelos em memoria=1667 MiB)
[RTN] OK: escalabilidade da agregacao | 1.4s
[codecarbon WARNING @ 09:30:59] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.69 GB (download 21.84 + upload 21.84) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.5 s |
[RTN] tracker > | tempo medio por epoca local | 8.5 s |
[RTN] tracker > | pico de VRAM num cliente | 2655 MiB |
[RTN] tracker > | pico de RAM (processo) | 5866 MiB |
[RTN] tracker > | energia da GPU nos clientes | 76.2 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.12 s |
[RTN] tracker > | pico de RAM na agregacao | +191 MiB medidos; 972 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.093, 10: 0.169 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 43: ok em 0.38 h
[RTN] sementes > ===== semente 44 (3/5) =====
[RTN] rtn/run > experimento federado: retinanet-fednova
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fednova-3/input codigo=/nfs/tmp/bernardozschaber/fednova-3/input output=/output/seed_44
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fednova', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_44', 'RETINA_SEED': '44', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=44, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fednova-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 59 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fednova-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fednova-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fednova-3/input/Dataset/Annotation.csv (113694 bytes)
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
[RTN] OK: validar e carregar as imagens anotadas | 6.3s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.1s
[RTN] OK: construcao do Dataset | 6.4s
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
[RTN] fl/srv > estrategia=fednova; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.6 MB (362/362 tensores; BatchNorm: 265 tensores, agregados)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.6s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 09:31:11] offline tracker init
[codecarbon WARNING @ 09:31:11] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fednova-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_44/tracker
[RTN] OK: montar servidor e clientes | 3.0s
[RTN] INICIO: treino federado (fednova)
[RTN] fl/srv > INICIO: fednova, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[15, 14, 7, 10]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fednova-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.1924 (classification=1.5869, bbox_regression=0.6056), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.4876, LOSS_CLASSIFICATION=1.8750, LOSS_BBOX_REGRESSION=0.6126, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 1 cliente 0: treino=7.3s (7.3s/epoca), VRAM pico=2548 MiB, RAM pico=3431 MiB, energia GPU=1463 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[34, 20, 13, 34]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=3.5147 (classification=2.9037, bbox_regression=0.6110), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.6909, LOSS_CLASSIFICATION=2.0944, LOSS_BBOX_REGRESSION=0.5965, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2584 MiB
[RTN] tracker > rodada 1 cliente 1: treino=5.7s (5.7s/epoca), VRAM pico=2584 MiB, RAM pico=3434 MiB, energia GPU=1210 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[3, 48, 8, 48]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.4946 (classification=1.8888, bbox_regression=0.6059), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=1.9765 (classification=1.3954, bbox_regression=0.5811), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.8558, LOSS_CLASSIFICATION=2.2706, LOSS_BBOX_REGRESSION=0.5851, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2639 MiB
[RTN] tracker > rodada 1 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2639 MiB, RAM pico=3545 MiB, energia GPU=2147 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[5, 4, 2, 3]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=2.6956 (classification=2.0360, bbox_regression=0.6595), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.4394 (classification=1.8482, bbox_regression=0.5912), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=3.1212, LOSS_CLASSIFICATION=2.5300, LOSS_BBOX_REGRESSION=0.5912, BOXES=856.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2520 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.1s (9.1s/epoca), VRAM pico=2520 MiB, RAM pico=3655 MiB, energia GPU=1878 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[52, 3, 4, 16]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=2.1802 (classification=1.5788, bbox_regression=0.6014), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=1.9771 (classification=1.3839, bbox_regression=0.5932), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.7087, LOSS_CLASSIFICATION=2.1034, LOSS_BBOX_REGRESSION=0.6052, BOXES=3179.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 1 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2652 MiB, RAM pico=3800 MiB, energia GPU=1897 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.10s, RAM pico=3947 MiB (+186; modelos em memoria=972 MiB), comunicacao acumulada=1.46 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=5, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=6, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=9, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] fl/valid > rodada 1: PRECISION=0.4688, RECALL=0.0980, F1=0.1622, AP_TESE=0.0526, AP_VOC=0.2667, AP50=0.0484, F1_IOU50=0.0703, THRESHOLD=0.5000, PREDICTIONS=64.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.3500, F1_BEST_THRESHOLD=0.3333
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.2667 na rodada 1; limiar escolhido=0.35
[RTN] fl/srv > rodada 1/30 concluida em 45s; loss_treino=2.8078, F1_val=0.1622, AP_VOC_val=0.2667
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.3451 (classification=0.7259, bbox_regression=0.6192), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.4555, LOSS_CLASSIFICATION=0.8585, LOSS_BBOX_REGRESSION=0.5971, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.3s (6.3s/epoca), VRAM pico=2548 MiB, RAM pico=4662 MiB, energia GPU=1304 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.6399 (classification=1.0594, bbox_regression=0.5805), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.6324, LOSS_CLASSIFICATION=1.0489, LOSS_BBOX_REGRESSION=0.5835, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 2 cliente 1: treino=5.7s (5.7s/epoca), VRAM pico=2586 MiB, RAM pico=4555 MiB, energia GPU=1213 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.7625 (classification=1.1715, bbox_regression=0.5910), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=1.4700 (classification=0.8917, bbox_regression=0.5783), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.7547, LOSS_CLASSIFICATION=1.1831, LOSS_BBOX_REGRESSION=0.5716, BOXES=5812.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2638 MiB, RAM pico=4726 MiB, energia GPU=2199 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
/nfs/tmp/bernardozschaber/fednova-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=2.1683 (classification=1.5606, bbox_regression=0.6076), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=4.2895 (classification=3.8238, bbox_regression=0.4657), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.5828, LOSS_CLASSIFICATION=2.0210, LOSS_BBOX_REGRESSION=0.5619, BOXES=811.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 2 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=4926 MiB, energia GPU=2062 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=1.9682 (classification=1.3590, bbox_regression=0.6092), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=1.6533 (classification=1.0770, bbox_regression=0.5763), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.9024, LOSS_CLASSIFICATION=1.3116, LOSS_BBOX_REGRESSION=0.5908, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2638 MiB
[RTN] tracker > rodada 2 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2638 MiB, RAM pico=5037 MiB, energia GPU=1931 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.11s, RAM pico=5105 MiB (+189; modelos em memoria=972 MiB), comunicacao acumulada=2.91 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=31, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=23, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=52, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=8, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=21, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=6, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=55, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=25, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=35, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=32, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=50, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=32, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=79, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 2: PRECISION=0.3545, RECALL=0.6373, F1=0.4556, AP_TESE=0.4086, AP_VOC=0.5254, AP50=0.1723, F1_IOU50=0.2336, THRESHOLD=0.5000, PREDICTIONS=550.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.7000, F1_BEST_THRESHOLD=0.5382
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.2667 -> 0.5254 na rodada 2; limiar escolhido=0.70
[RTN] fl/srv > rodada 2/30 concluida em 46s; loss_treino=1.9223, F1_val=0.4556, AP_VOC_val=0.5254
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.0417 (classification=0.4613, bbox_regression=0.5804), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1216, LOSS_CLASSIFICATION=0.5584, LOSS_BBOX_REGRESSION=0.5632, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2550 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2550 MiB, RAM pico=5481 MiB, energia GPU=1309 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.5793 (classification=0.9959, bbox_regression=0.5834), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4391, LOSS_CLASSIFICATION=0.8747, LOSS_BBOX_REGRESSION=0.5644, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 3 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2586 MiB, RAM pico=5469 MiB, energia GPU=1255 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=2.6262 (classification=2.0591, bbox_regression=0.5670), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.3453 (classification=0.8139, bbox_regression=0.5314), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.6530, LOSS_CLASSIFICATION=1.1042, LOSS_BBOX_REGRESSION=0.5488, BOXES=5803.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2634 MiB, RAM pico=5454 MiB, energia GPU=2190 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=9.7579 (classification=9.3211, bbox_regression=0.4368), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=1.2054 (classification=0.6747, bbox_regression=0.5306), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.6202, LOSS_CLASSIFICATION=1.0700, LOSS_BBOX_REGRESSION=0.5502, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 3 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5433 MiB, energia GPU=2052 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.1531 (classification=0.5887, bbox_regression=0.5644), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.8387 (classification=1.2877, bbox_regression=0.5510), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=2.0478, LOSS_CLASSIFICATION=1.4869, LOSS_BBOX_REGRESSION=0.5609, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 3 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2643 MiB, RAM pico=5507 MiB, energia GPU=1989 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.11s, RAM pico=5425 MiB (+173; modelos em memoria=972 MiB), comunicacao acumulada=4.37 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=32, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=25, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=16, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=27, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=55, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=29, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=26, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=26, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=32, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=66, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=20, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=36, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=37, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=57, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=38, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=25, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=73, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=21
[RTN] fl/valid > rodada 3: PRECISION=0.3642, RECALL=0.8366, F1=0.5074, AP_TESE=0.5553, AP_VOC=0.6767, AP50=0.2751, F1_IOU50=0.2993, THRESHOLD=0.5000, PREDICTIONS=703.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.7500, F1_BEST_THRESHOLD=0.6204
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.5254 -> 0.6767 na rodada 3; limiar escolhido=0.75
[RTN] fl/srv > rodada 3/30 concluida em 46s; loss_treino=1.6238, F1_val=0.5074, AP_VOC_val=0.6767
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=0.8940 (classification=0.3871, bbox_regression=0.5068), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0102, LOSS_CLASSIFICATION=0.4800, LOSS_BBOX_REGRESSION=0.5302, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2548 MiB, RAM pico=5803 MiB, energia GPU=1373 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.1149 (classification=0.5707, bbox_regression=0.5442), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2571, LOSS_CLASSIFICATION=0.7159, LOSS_BBOX_REGRESSION=0.5412, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2592 MiB
[RTN] tracker > rodada 4 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2592 MiB, RAM pico=5771 MiB, energia GPU=1303 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.3050 (classification=0.7760, bbox_regression=0.5290), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.1872 (classification=0.6672, bbox_regression=0.5200), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2826, LOSS_CLASSIFICATION=0.7598, LOSS_BBOX_REGRESSION=0.5228, BOXES=5791.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 4 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2638 MiB, RAM pico=5791 MiB, energia GPU=2258 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=1.4930 (classification=1.0894, bbox_regression=0.4036), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=2.7789 (classification=2.3987, bbox_regression=0.3802), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.9961, LOSS_CLASSIFICATION=1.4965, LOSS_BBOX_REGRESSION=0.4995, BOXES=852.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2523 MiB
[RTN] tracker > rodada 4 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2523 MiB, RAM pico=5766 MiB, energia GPU=1986 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.2219 (classification=0.6753, bbox_regression=0.5465), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=1.0141 (classification=0.5052, bbox_regression=0.5089), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.3924, LOSS_CLASSIFICATION=0.8707, LOSS_BBOX_REGRESSION=0.5217, BOXES=3221.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2643 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2643 MiB, RAM pico=5784 MiB, energia GPU=1957 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.09s, RAM pico=5425 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=5.82 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=13, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=30, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=26, acertos(IoU 0.1)=16
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=10, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=33, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=39, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=18, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=18, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=34, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=15, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=49, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=29, acertos(IoU 0.1)=22
[RTN] fl/valid > rodada 4: PRECISION=0.5880, RECALL=0.7974, F1=0.6768, AP_TESE=0.6756, AP_VOC=0.7765, AP50=0.3218, F1_IOU50=0.4078, THRESHOLD=0.5000, PREDICTIONS=415.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.7152
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6767 -> 0.7765 na rodada 4; limiar escolhido=0.60
[RTN] fl/srv > rodada 4/30 concluida em 46s; loss_treino=1.4318, F1_val=0.6768, AP_VOC_val=0.7765
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=0.9685 (classification=0.4693, bbox_regression=0.4992), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9714, LOSS_CLASSIFICATION=0.4707, LOSS_BBOX_REGRESSION=0.5007, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2549 MiB
[RTN] tracker > rodada 5 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5819 MiB, energia GPU=1343 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=1.0145 (classification=0.5023, bbox_regression=0.5122), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1755, LOSS_CLASSIFICATION=0.6591, LOSS_BBOX_REGRESSION=0.5164, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2586 MiB
[RTN] tracker > rodada 5 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2586 MiB, RAM pico=5799 MiB, energia GPU=1216 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.2909 (classification=0.7838, bbox_regression=0.5071), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.1136 (classification=0.6124, bbox_regression=0.5012), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.2286, LOSS_CLASSIFICATION=0.7211, LOSS_BBOX_REGRESSION=0.5075, BOXES=5773.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 5 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2640 MiB, RAM pico=5828 MiB, energia GPU=2215 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=1.9854 (classification=1.6004, bbox_regression=0.3850), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=0.9346 (classification=0.4154, bbox_regression=0.5191), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1881, LOSS_CLASSIFICATION=0.7073, LOSS_BBOX_REGRESSION=0.4808, BOXES=829.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2523 MiB
[RTN] tracker > rodada 5 cliente 3: treino=9.4s (9.4s/epoca), VRAM pico=2523 MiB, RAM pico=5786 MiB, energia GPU=1940 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=1.0494 (classification=0.5306, bbox_regression=0.5188), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=1.1092 (classification=0.5914, bbox_regression=0.5177), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.0934, LOSS_CLASSIFICATION=0.5973, LOSS_BBOX_REGRESSION=0.4960, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2640 MiB
[RTN] tracker > rodada 5 cliente 4: treino=8.9s (8.9s/epoca), VRAM pico=2640 MiB, RAM pico=5724 MiB, energia GPU=1843 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.10s, RAM pico=5426 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=7.28 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=30, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=38, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=19, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=31, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=15, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=49, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=25
[RTN] fl/valid > rodada 5: PRECISION=0.6074, RECALL=0.8595, F1=0.7118, AP_TESE=0.7553, AP_VOC=0.8212, AP50=0.3442, F1_IOU50=0.4601, THRESHOLD=0.5000, PREDICTIONS=433.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.7726
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7765 -> 0.8212 na rodada 5; limiar escolhido=0.65
[RTN] fl/srv > rodada 5/30 concluida em 44s; loss_treino=1.1427, F1_val=0.7118, AP_VOC_val=0.8212
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=0.9168 (classification=0.4501, bbox_regression=0.4667), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9294, LOSS_CLASSIFICATION=0.4522, LOSS_BBOX_REGRESSION=0.4772, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2549 MiB
[RTN] tracker > rodada 6 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5857 MiB, energia GPU=1367 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=1.0273 (classification=0.5384, bbox_regression=0.4889), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0847, LOSS_CLASSIFICATION=0.5888, LOSS_BBOX_REGRESSION=0.4960, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2591 MiB
[RTN] tracker > rodada 6 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2591 MiB, RAM pico=5758 MiB, energia GPU=1242 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=1.0498 (classification=0.5512, bbox_regression=0.4986), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.0466 (classification=0.5809, bbox_regression=0.4657), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1198, LOSS_CLASSIFICATION=0.6358, LOSS_BBOX_REGRESSION=0.4840, BOXES=5801.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2636 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.7s (10.6s/epoca), VRAM pico=2636 MiB, RAM pico=5710 MiB, energia GPU=2240 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=0.9176 (classification=0.5698, bbox_regression=0.3478), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=0.9910 (classification=0.5277, bbox_regression=0.4634), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0044, LOSS_CLASSIFICATION=0.5556, LOSS_BBOX_REGRESSION=0.4489, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2529 MiB
[RTN] tracker > rodada 6 cliente 3: treino=9.6s (9.5s/epoca), VRAM pico=2529 MiB, RAM pico=5728 MiB, energia GPU=1951 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=1.1159 (classification=0.6347, bbox_regression=0.4811), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=1.2020 (classification=0.7346, bbox_regression=0.4674), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0785, LOSS_CLASSIFICATION=0.6066, LOSS_BBOX_REGRESSION=0.4718, BOXES=3195.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2645 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2645 MiB, RAM pico=5762 MiB, energia GPU=1871 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.09s, RAM pico=5388 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=8.74 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=32, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=35, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=26, acertos(IoU 0.1)=23
[RTN] fl/valid > rodada 6: PRECISION=0.7875, RECALL=0.8235, F1=0.8051, AP_TESE=0.7539, AP_VOC=0.8564, AP50=0.4319, F1_IOU50=0.5463, THRESHOLD=0.5000, PREDICTIONS=320.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8051
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8212 -> 0.8564 na rodada 6; limiar escolhido=0.50
[RTN] fl/srv > rodada 6/30 concluida em 45s; loss_treino=1.0496, F1_val=0.8051, AP_VOC_val=0.8564
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.8074 (classification=0.3631, bbox_regression=0.4444), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8457, LOSS_CLASSIFICATION=0.3949, LOSS_BBOX_REGRESSION=0.4508, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2550 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2550 MiB, RAM pico=5813 MiB, energia GPU=1410 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=0.9575 (classification=0.4859, bbox_regression=0.4716), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0459, LOSS_CLASSIFICATION=0.5735, LOSS_BBOX_REGRESSION=0.4724, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2588 MiB
[RTN] tracker > rodada 7 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5785 MiB, energia GPU=1245 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=1.0266 (classification=0.5579, bbox_regression=0.4688), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=0.9283 (classification=0.4781, bbox_regression=0.4502), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0382, LOSS_CLASSIFICATION=0.5694, LOSS_BBOX_REGRESSION=0.4688, BOXES=5782.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2635 MiB
[RTN] tracker > rodada 7 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2635 MiB, RAM pico=5772 MiB, energia GPU=2271 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=0.9939 (classification=0.5482, bbox_regression=0.4457), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=1.1734 (classification=0.7666, bbox_regression=0.4067), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8995, LOSS_CLASSIFICATION=0.4737, LOSS_BBOX_REGRESSION=0.4258, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2526 MiB
[RTN] tracker > rodada 7 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2526 MiB, RAM pico=5750 MiB, energia GPU=2028 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=1.0197 (classification=0.5409, bbox_regression=0.4788), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=0.8685 (classification=0.4563, bbox_regression=0.4123), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9289, LOSS_CLASSIFICATION=0.4820, LOSS_BBOX_REGRESSION=0.4469, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2641 MiB, RAM pico=5700 MiB, energia GPU=1992 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.10s, RAM pico=5396 MiB (+9; modelos em memoria=972 MiB), comunicacao acumulada=10.19 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=32, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=40, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=28, acertos(IoU 0.1)=26
[RTN] fl/valid > rodada 7: PRECISION=0.7883, RECALL=0.8399, F1=0.8133, AP_TESE=0.7812, AP_VOC=0.8712, AP50=0.4529, F1_IOU50=0.5854, THRESHOLD=0.5000, PREDICTIONS=326.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8153
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8564 -> 0.8712 na rodada 7; limiar escolhido=0.55
[RTN] fl/srv > rodada 7/30 concluida em 46s; loss_treino=0.9529, F1_val=0.8133, AP_VOC_val=0.8712
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.8250 (classification=0.3969, bbox_regression=0.4281), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8068, LOSS_CLASSIFICATION=0.3780, LOSS_BBOX_REGRESSION=0.4288, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2547 MiB
[RTN] tracker > rodada 8 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2547 MiB, RAM pico=5820 MiB, energia GPU=1389 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=0.9844 (classification=0.5324, bbox_regression=0.4520), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9978, LOSS_CLASSIFICATION=0.5459, LOSS_BBOX_REGRESSION=0.4519, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2590 MiB
[RTN] tracker > rodada 8 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5775 MiB, energia GPU=1269 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=0.9595 (classification=0.5041, bbox_regression=0.4554), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=0.9536 (classification=0.5044, bbox_regression=0.4492), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0358, LOSS_CLASSIFICATION=0.5850, LOSS_BBOX_REGRESSION=0.4508, BOXES=5781.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2635 MiB
[RTN] tracker > rodada 8 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2635 MiB, RAM pico=5830 MiB, energia GPU=2238 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=0.9893 (classification=0.5443, bbox_regression=0.4450), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.7380 (classification=0.3439, bbox_regression=0.3941), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9133, LOSS_CLASSIFICATION=0.5139, LOSS_BBOX_REGRESSION=0.3995, BOXES=896.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2527 MiB
[RTN] tracker > rodada 8 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2527 MiB, RAM pico=5762 MiB, energia GPU=1992 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=0.9676 (classification=0.5370, bbox_regression=0.4306), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=0.8688 (classification=0.4426, bbox_regression=0.4262), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8831, LOSS_CLASSIFICATION=0.4617, LOSS_BBOX_REGRESSION=0.4214, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2651 MiB
[RTN] tracker > rodada 8 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2651 MiB, RAM pico=5742 MiB, energia GPU=1887 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.09s, RAM pico=5397 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=11.65 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=22, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=50, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=53, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=18, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=23, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 8: PRECISION=0.6917, RECALL=0.9020, F1=0.7830, AP_TESE=0.8212, AP_VOC=0.8702, AP50=0.4832, F1_IOU50=0.5730, THRESHOLD=0.5000, PREDICTIONS=399.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8198
[RTN] fl/ckpt > sem melhora: AP atual=0.8702, melhor=0.8712 (rodada 7)
[RTN] fl/srv > rodada 8/30 concluida em 45s; loss_treino=0.9329, F1_val=0.7830, AP_VOC_val=0.8702
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.8328 (classification=0.4185, bbox_regression=0.4143), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.7934, LOSS_CLASSIFICATION=0.3812, LOSS_BBOX_REGRESSION=0.4122, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2548 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5824 MiB, energia GPU=1372 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=0.8147 (classification=0.3913, bbox_regression=0.4234), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9516, LOSS_CLASSIFICATION=0.5179, LOSS_BBOX_REGRESSION=0.4337, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2587 MiB
[RTN] tracker > rodada 9 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2587 MiB, RAM pico=5780 MiB, energia GPU=1212 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=1.0351 (classification=0.5987, bbox_regression=0.4363), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=0.7261 (classification=0.3257, bbox_regression=0.4004), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9566, LOSS_CLASSIFICATION=0.5170, LOSS_BBOX_REGRESSION=0.4396, BOXES=5769.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2639 MiB
[RTN] tracker > rodada 9 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2639 MiB, RAM pico=5877 MiB, energia GPU=2184 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=0.7202 (classification=0.4521, bbox_regression=0.2681), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=0.8797 (classification=0.5084, bbox_regression=0.3713), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9655, LOSS_CLASSIFICATION=0.5847, LOSS_BBOX_REGRESSION=0.3809, BOXES=871.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2518 MiB
[RTN] tracker > rodada 9 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2518 MiB, RAM pico=5762 MiB, energia GPU=1975 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=0.8104 (classification=0.3960, bbox_regression=0.4144), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=0.7580 (classification=0.3768, bbox_regression=0.3812), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9006, LOSS_CLASSIFICATION=0.4964, LOSS_BBOX_REGRESSION=0.4042, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2654 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2654 MiB, RAM pico=5789 MiB, energia GPU=2014 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.11s, RAM pico=5428 MiB (+33; modelos em memoria=972 MiB), comunicacao acumulada=13.11 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=34, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 9: PRECISION=0.7976, RECALL=0.8627, F1=0.8289, AP_TESE=0.7857, AP_VOC=0.8666, AP50=0.5342, F1_IOU50=0.6436, THRESHOLD=0.5000, PREDICTIONS=331.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8289
[RTN] fl/ckpt > sem melhora: AP atual=0.8666, melhor=0.8712 (rodada 7)
[RTN] fl/srv > rodada 9/30 concluida em 45s; loss_treino=0.9209, F1_val=0.8289, AP_VOC_val=0.8666
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.7398 (classification=0.3233, bbox_regression=0.4165), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7697, LOSS_CLASSIFICATION=0.3670, LOSS_BBOX_REGRESSION=0.4027, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2549 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5857 MiB, energia GPU=1432 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=1.0390 (classification=0.6122, bbox_regression=0.4268), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9438, LOSS_CLASSIFICATION=0.5258, LOSS_BBOX_REGRESSION=0.4180, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2590 MiB
[RTN] tracker > rodada 10 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5845 MiB, energia GPU=1262 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=1.0608 (classification=0.5994, bbox_regression=0.4614), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=0.8728 (classification=0.4652, bbox_regression=0.4075), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9889, LOSS_CLASSIFICATION=0.5647, LOSS_BBOX_REGRESSION=0.4242, BOXES=5740.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 10 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2639 MiB, RAM pico=5822 MiB, energia GPU=2217 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.8730 (classification=0.5025, bbox_regression=0.3705), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.6213 (classification=0.3194, bbox_regression=0.3019), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8404, LOSS_CLASSIFICATION=0.4782, LOSS_BBOX_REGRESSION=0.3621, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2528 MiB
[RTN] tracker > rodada 10 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2528 MiB, RAM pico=5804 MiB, energia GPU=1990 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=0.7096 (classification=0.3283, bbox_regression=0.3813), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.8309 (classification=0.4170, bbox_regression=0.4140), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9248, LOSS_CLASSIFICATION=0.5325, LOSS_BBOX_REGRESSION=0.3923, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2651 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2651 MiB, RAM pico=5819 MiB, energia GPU=1938 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.09s, RAM pico=5428 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=14.56 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 10: PRECISION=0.7528, RECALL=0.8758, F1=0.8097, AP_TESE=0.8072, AP_VOC=0.8819, AP50=0.5450, F1_IOU50=0.6284, THRESHOLD=0.5000, PREDICTIONS=356.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8371
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8712 -> 0.8819 na rodada 10; limiar escolhido=0.55
[RTN] fl/srv > rodada 10/30 concluida em 46s; loss_treino=0.9001, F1_val=0.8097, AP_VOC_val=0.8819
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.7523 (classification=0.3546, bbox_regression=0.3977), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7495, LOSS_CLASSIFICATION=0.3589, LOSS_BBOX_REGRESSION=0.3907, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2548 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5805 MiB, energia GPU=1343 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=1.2089 (classification=0.7902, bbox_regression=0.4188), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9202, LOSS_CLASSIFICATION=0.5153, LOSS_BBOX_REGRESSION=0.4049, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2587 MiB
[RTN] tracker > rodada 11 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2587 MiB, RAM pico=5786 MiB, energia GPU=1189 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.8451 (classification=0.4350, bbox_regression=0.4101), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=0.8417 (classification=0.4338, bbox_regression=0.4079), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9301, LOSS_CLASSIFICATION=0.5094, LOSS_BBOX_REGRESSION=0.4207, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 11 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2641 MiB, RAM pico=5787 MiB, energia GPU=2242 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.9691 (classification=0.5568, bbox_regression=0.4123), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=0.7741 (classification=0.4393, bbox_regression=0.3347), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8111, LOSS_CLASSIFICATION=0.4448, LOSS_BBOX_REGRESSION=0.3663, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2521 MiB
[RTN] tracker > rodada 11 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2521 MiB, RAM pico=5746 MiB, energia GPU=2065 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=0.6238 (classification=0.2564, bbox_regression=0.3674), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=0.7322 (classification=0.3410, bbox_regression=0.3913), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8694, LOSS_CLASSIFICATION=0.4854, LOSS_BBOX_REGRESSION=0.3840, BOXES=3207.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2646 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2646 MiB, RAM pico=5782 MiB, energia GPU=1930 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.09s, RAM pico=5394 MiB (+16; modelos em memoria=972 MiB), comunicacao acumulada=16.02 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 11: PRECISION=0.7466, RECALL=0.8856, F1=0.8102, AP_TESE=0.8118, AP_VOC=0.8797, AP50=0.5501, F1_IOU50=0.6278, THRESHOLD=0.5000, PREDICTIONS=363.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8241
[RTN] fl/ckpt > sem melhora: AP atual=0.8797, melhor=0.8819 (rodada 10)
[RTN] fl/srv > rodada 11/30 concluida em 45s; loss_treino=0.8597, F1_val=0.8102, AP_VOC_val=0.8797
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.7844 (classification=0.3888, bbox_regression=0.3955), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7474, LOSS_CLASSIFICATION=0.3605, LOSS_BBOX_REGRESSION=0.3869, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2549 MiB
[RTN] tracker > rodada 12 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5843 MiB, energia GPU=1315 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.8349 (classification=0.4345, bbox_regression=0.4005), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.8987, LOSS_CLASSIFICATION=0.5009, LOSS_BBOX_REGRESSION=0.3978, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2591 MiB
[RTN] tracker > rodada 12 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2591 MiB, RAM pico=5810 MiB, energia GPU=1247 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=0.9575 (classification=0.5781, bbox_regression=0.3793), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=0.8266 (classification=0.4562, bbox_regression=0.3704), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9507, LOSS_CLASSIFICATION=0.5357, LOSS_BBOX_REGRESSION=0.4150, BOXES=5745.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2635 MiB
[RTN] tracker > rodada 12 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2635 MiB, RAM pico=5819 MiB, energia GPU=2169 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.9032 (classification=0.5335, bbox_regression=0.3696), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=0.5488 (classification=0.2325, bbox_regression=0.3163), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7722, LOSS_CLASSIFICATION=0.4337, LOSS_BBOX_REGRESSION=0.3385, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2524 MiB
[RTN] tracker > rodada 12 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2524 MiB, RAM pico=5803 MiB, energia GPU=2009 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.6870 (classification=0.3077, bbox_regression=0.3793), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=0.6163 (classification=0.2736, bbox_regression=0.3427), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7986, LOSS_CLASSIFICATION=0.4198, LOSS_BBOX_REGRESSION=0.3788, BOXES=3187.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2645 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2645 MiB, RAM pico=5738 MiB, energia GPU=1949 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.10s, RAM pico=5391 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=17.47 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=48, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 12: PRECISION=0.7493, RECALL=0.9085, F1=0.8213, AP_TESE=0.8309, AP_VOC=0.8776, AP50=0.5625, F1_IOU50=0.6529, THRESHOLD=0.5000, PREDICTIONS=371.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8379
[RTN] fl/ckpt > sem melhora: AP atual=0.8776, melhor=0.8819 (rodada 10)
[RTN] fl/srv > rodada 12/30 concluida em 45s; loss_treino=0.8366, F1_val=0.8213, AP_VOC_val=0.8776
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.7334 (classification=0.3503, bbox_regression=0.3831), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7332, LOSS_CLASSIFICATION=0.3521, LOSS_BBOX_REGRESSION=0.3810, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2550 MiB
[RTN] tracker > rodada 13 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2550 MiB, RAM pico=5827 MiB, energia GPU=1331 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=0.9000 (classification=0.5031, bbox_regression=0.3969), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8998, LOSS_CLASSIFICATION=0.5107, LOSS_BBOX_REGRESSION=0.3890, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2589 MiB
[RTN] tracker > rodada 13 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2589 MiB, RAM pico=5808 MiB, energia GPU=1245 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.7932 (classification=0.3895, bbox_regression=0.4037), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.9384 (classification=0.5260, bbox_regression=0.4124), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8897, LOSS_CLASSIFICATION=0.4872, LOSS_BBOX_REGRESSION=0.4025, BOXES=5762.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2634 MiB
[RTN] tracker > rodada 13 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2634 MiB, RAM pico=5815 MiB, energia GPU=2225 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=3.0637 (classification=2.8094, bbox_regression=0.2542), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.7430 (classification=0.3499, bbox_regression=0.3931), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9057, LOSS_CLASSIFICATION=0.5587, LOSS_BBOX_REGRESSION=0.3470, BOXES=887.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2527 MiB
[RTN] tracker > rodada 13 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2527 MiB, RAM pico=5788 MiB, energia GPU=2009 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.8543 (classification=0.4762, bbox_regression=0.3781), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.6362 (classification=0.2972, bbox_regression=0.3390), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7961, LOSS_CLASSIFICATION=0.4205, LOSS_BBOX_REGRESSION=0.3756, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2648 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2648 MiB, RAM pico=5785 MiB, energia GPU=1897 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.10s, RAM pico=5391 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=18.93 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=46, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 13: PRECISION=0.7473, RECALL=0.8987, F1=0.8160, AP_TESE=0.8117, AP_VOC=0.8741, AP50=0.6023, F1_IOU50=0.6647, THRESHOLD=0.5000, PREDICTIONS=368.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8322
[RTN] fl/ckpt > sem melhora: AP atual=0.8741, melhor=0.8819 (rodada 10)
[RTN] fl/srv > rodada 13/30 concluida em 45s; loss_treino=0.8504, F1_val=0.8160, AP_VOC_val=0.8741
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.7022 (classification=0.3269, bbox_regression=0.3752), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7323, LOSS_CLASSIFICATION=0.3558, LOSS_BBOX_REGRESSION=0.3766, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2547 MiB
[RTN] tracker > rodada 14 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5817 MiB, energia GPU=1348 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=1.1446 (classification=0.7382, bbox_regression=0.4064), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8678, LOSS_CLASSIFICATION=0.4844, LOSS_BBOX_REGRESSION=0.3834, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2593 MiB
[RTN] tracker > rodada 14 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5784 MiB, energia GPU=1289 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.9166 (classification=0.5084, bbox_regression=0.4081), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=0.9203 (classification=0.5275, bbox_regression=0.3927), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9087, LOSS_CLASSIFICATION=0.5066, LOSS_BBOX_REGRESSION=0.4022, BOXES=5796.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 14 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2638 MiB, RAM pico=5808 MiB, energia GPU=2186 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=1.8935 (classification=1.5816, bbox_regression=0.3119), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.6292 (classification=0.2642, bbox_regression=0.3650), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7650, LOSS_CLASSIFICATION=0.4257, LOSS_BBOX_REGRESSION=0.3393, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2523 MiB
[RTN] tracker > rodada 14 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2523 MiB, RAM pico=5743 MiB, energia GPU=2006 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.7543 (classification=0.3629, bbox_regression=0.3914), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.7814 (classification=0.4205, bbox_regression=0.3608), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7479, LOSS_CLASSIFICATION=0.3792, LOSS_BBOX_REGRESSION=0.3687, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2651 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2651 MiB, RAM pico=5802 MiB, energia GPU=1920 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.10s, RAM pico=5392 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=20.39 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 14: PRECISION=0.7787, RECALL=0.8856, F1=0.8287, AP_TESE=0.8005, AP_VOC=0.8755, AP50=0.5929, F1_IOU50=0.6728, THRESHOLD=0.5000, PREDICTIONS=348.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8421
[RTN] fl/ckpt > sem melhora: AP atual=0.8755, melhor=0.8819 (rodada 10)
[RTN] fl/srv > rodada 14/30 concluida em 45s; loss_treino=0.8065, F1_val=0.8287, AP_VOC_val=0.8755
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.7480 (classification=0.3846, bbox_regression=0.3634), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7244, LOSS_CLASSIFICATION=0.3511, LOSS_BBOX_REGRESSION=0.3733, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2550 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5799 MiB, energia GPU=1346 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.8042 (classification=0.4508, bbox_regression=0.3535), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8532, LOSS_CLASSIFICATION=0.4742, LOSS_BBOX_REGRESSION=0.3790, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2589 MiB
[RTN] tracker > rodada 15 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2589 MiB, RAM pico=5804 MiB, energia GPU=1222 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=0.8054 (classification=0.4130, bbox_regression=0.3925), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=0.8106 (classification=0.4325, bbox_regression=0.3780), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.9112, LOSS_CLASSIFICATION=0.5149, LOSS_BBOX_REGRESSION=0.3963, BOXES=5723.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2637 MiB
[RTN] tracker > rodada 15 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2637 MiB, RAM pico=5794 MiB, energia GPU=2233 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=0.8063 (classification=0.4226, bbox_regression=0.3836), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.8039 (classification=0.4320, bbox_regression=0.3719), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8267, LOSS_CLASSIFICATION=0.4916, LOSS_BBOX_REGRESSION=0.3351, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2517 MiB
[RTN] tracker > rodada 15 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2517 MiB, RAM pico=5781 MiB, energia GPU=2050 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.5950 (classification=0.2558, bbox_regression=0.3392), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.7492 (classification=0.3556, bbox_regression=0.3936), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7592, LOSS_CLASSIFICATION=0.3993, LOSS_BBOX_REGRESSION=0.3600, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2640 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2640 MiB, RAM pico=5784 MiB, energia GPU=1861 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.09s, RAM pico=5403 MiB (+12; modelos em memoria=972 MiB), comunicacao acumulada=21.84 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=26
[RTN] fl/valid > rodada 15: PRECISION=0.7542, RECALL=0.8824, F1=0.8133, AP_TESE=0.7992, AP_VOC=0.8708, AP50=0.6039, F1_IOU50=0.6717, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8364
[RTN] fl/ckpt > sem melhora: AP atual=0.8708, melhor=0.8819 (rodada 10)
[RTN] fl/srv > rodada 15/30 concluida em 45s; loss_treino=0.8211, F1_val=0.8133, AP_VOC_val=0.8708
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.7262 (classification=0.3520, bbox_regression=0.3742), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7270, LOSS_CLASSIFICATION=0.3566, LOSS_BBOX_REGRESSION=0.3704, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2550 MiB, RAM pico=5842 MiB, energia GPU=1321 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.8168 (classification=0.4377, bbox_regression=0.3791), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8625, LOSS_CLASSIFICATION=0.4864, LOSS_BBOX_REGRESSION=0.3761, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2594 MiB
[RTN] tracker > rodada 16 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2594 MiB, RAM pico=5788 MiB, energia GPU=1226 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=1.1240 (classification=0.7004, bbox_regression=0.4236), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8553 (classification=0.4914, bbox_regression=0.3639), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.9872, LOSS_CLASSIFICATION=0.5979, LOSS_BBOX_REGRESSION=0.3892, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2637 MiB
[RTN] tracker > rodada 16 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2637 MiB, RAM pico=5815 MiB, energia GPU=2247 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=0.6391 (classification=0.3119, bbox_regression=0.3272), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.6250 (classification=0.2965, bbox_regression=0.3284), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7254, LOSS_CLASSIFICATION=0.3935, LOSS_BBOX_REGRESSION=0.3319, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 16 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5800 MiB, energia GPU=2079 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.5945 (classification=0.2583, bbox_regression=0.3362), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.6137 (classification=0.2944, bbox_regression=0.3193), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7364, LOSS_CLASSIFICATION=0.3716, LOSS_BBOX_REGRESSION=0.3649, BOXES=3224.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2643 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2643 MiB, RAM pico=5822 MiB, energia GPU=1926 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.10s, RAM pico=5404 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=23.30 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=47, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 16: PRECISION=0.7493, RECALL=0.8987, F1=0.8172, AP_TESE=0.8222, AP_VOC=0.8776, AP50=0.6142, F1_IOU50=0.6657, THRESHOLD=0.5000, PREDICTIONS=367.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8401
[RTN] fl/ckpt > sem melhora: AP atual=0.8776, melhor=0.8819 (rodada 10)
[RTN] fl/srv > rodada 16/30 concluida em 46s; loss_treino=0.8128, F1_val=0.8172, AP_VOC_val=0.8776
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.6940 (classification=0.3252, bbox_regression=0.3688), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7125, LOSS_CLASSIFICATION=0.3442, LOSS_BBOX_REGRESSION=0.3683, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 17 cliente 0: treino=6.8s (6.7s/epoca), VRAM pico=2547 MiB, RAM pico=5797 MiB, energia GPU=1385 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=1.0249 (classification=0.6458, bbox_regression=0.3790), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8546, LOSS_CLASSIFICATION=0.4803, LOSS_BBOX_REGRESSION=0.3743, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2589 MiB
[RTN] tracker > rodada 17 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5772 MiB, energia GPU=1260 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.8350 (classification=0.4359, bbox_regression=0.3991), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=0.8911 (classification=0.4831, bbox_regression=0.4080), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8705, LOSS_CLASSIFICATION=0.4814, LOSS_BBOX_REGRESSION=0.3891, BOXES=5747.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2635 MiB
[RTN] tracker > rodada 17 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2635 MiB, RAM pico=5793 MiB, energia GPU=2212 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.7733 (classification=0.4242, bbox_regression=0.3491), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=0.6203 (classification=0.2704, bbox_regression=0.3500), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7788, LOSS_CLASSIFICATION=0.4429, LOSS_BBOX_REGRESSION=0.3359, BOXES=841.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2520 MiB
[RTN] tracker > rodada 17 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2520 MiB, RAM pico=5760 MiB, energia GPU=2066 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.7430 (classification=0.3846, bbox_regression=0.3584), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.7282 (classification=0.3535, bbox_regression=0.3747), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7410, LOSS_CLASSIFICATION=0.3805, LOSS_BBOX_REGRESSION=0.3605, BOXES=3200.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2649 MiB
[RTN] tracker > rodada 17 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2649 MiB, RAM pico=5756 MiB, energia GPU=1933 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.11s, RAM pico=5402 MiB (+35; modelos em memoria=972 MiB), comunicacao acumulada=24.76 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=46, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 17: PRECISION=0.7534, RECALL=0.8987, F1=0.8197, AP_TESE=0.8162, AP_VOC=0.8846, AP50=0.6356, F1_IOU50=0.6826, THRESHOLD=0.5000, PREDICTIONS=365.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8392
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8819 -> 0.8846 na rodada 17; limiar escolhido=0.60
[RTN] fl/srv > rodada 17/30 concluida em 46s; loss_treino=0.7938, F1_val=0.8197, AP_VOC_val=0.8846
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.7797 (classification=0.3788, bbox_regression=0.4009), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7102, LOSS_CLASSIFICATION=0.3445, LOSS_BBOX_REGRESSION=0.3656, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2549 MiB
[RTN] tracker > rodada 18 cliente 0: treino=6.9s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5819 MiB, energia GPU=1397 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=0.8298 (classification=0.4537, bbox_regression=0.3761), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8341, LOSS_CLASSIFICATION=0.4652, LOSS_BBOX_REGRESSION=0.3689, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2594 MiB
[RTN] tracker > rodada 18 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2594 MiB, RAM pico=5808 MiB, energia GPU=1236 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.8348 (classification=0.4281, bbox_regression=0.4067), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.8500 (classification=0.4535, bbox_regression=0.3964), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8793, LOSS_CLASSIFICATION=0.4936, LOSS_BBOX_REGRESSION=0.3857, BOXES=5765.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 18 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2639 MiB, RAM pico=5814 MiB, energia GPU=2146 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.5691 (classification=0.2426, bbox_regression=0.3265), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.6890 (classification=0.3469, bbox_regression=0.3421), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7396, LOSS_CLASSIFICATION=0.4032, LOSS_BBOX_REGRESSION=0.3364, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 18 cliente 3: treino=9.4s (9.4s/epoca), VRAM pico=2522 MiB, RAM pico=5787 MiB, energia GPU=1978 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=0.9892 (classification=0.5470, bbox_regression=0.4422), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.8057 (classification=0.4333, bbox_regression=0.3724), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7637, LOSS_CLASSIFICATION=0.4052, LOSS_BBOX_REGRESSION=0.3585, BOXES=3248.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2650 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.0s (9.0s/epoca), VRAM pico=2650 MiB, RAM pico=5820 MiB, energia GPU=1907 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.09s, RAM pico=5415 MiB (+16; modelos em memoria=972 MiB), comunicacao acumulada=26.21 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 18: PRECISION=0.7647, RECALL=0.8922, F1=0.8235, AP_TESE=0.8151, AP_VOC=0.8873, AP50=0.6375, F1_IOU50=0.6787, THRESHOLD=0.5000, PREDICTIONS=357.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8370
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8846 -> 0.8873 na rodada 18; limiar escolhido=0.55
[RTN] fl/srv > rodada 18/30 concluida em 45s; loss_treino=0.7886, F1_val=0.8235, AP_VOC_val=0.8873
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.6503 (classification=0.2933, bbox_regression=0.3570), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7074, LOSS_CLASSIFICATION=0.3417, LOSS_BBOX_REGRESSION=0.3657, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2549 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5848 MiB, energia GPU=1360 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=0.7509 (classification=0.3909, bbox_regression=0.3600), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8332, LOSS_CLASSIFICATION=0.4668, LOSS_BBOX_REGRESSION=0.3665, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2588 MiB
[RTN] tracker > rodada 19 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2588 MiB, RAM pico=5824 MiB, energia GPU=1230 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=1.0436 (classification=0.6670, bbox_regression=0.3766), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.9750 (classification=0.5980, bbox_regression=0.3770), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8808, LOSS_CLASSIFICATION=0.4942, LOSS_BBOX_REGRESSION=0.3866, BOXES=5775.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2640 MiB
[RTN] tracker > rodada 19 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2640 MiB, RAM pico=5845 MiB, energia GPU=2205 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=0.8657 (classification=0.4834, bbox_regression=0.3823), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.4778 (classification=0.2243, bbox_regression=0.2535), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7139, LOSS_CLASSIFICATION=0.4019, LOSS_BBOX_REGRESSION=0.3120, BOXES=752.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2523 MiB
[RTN] tracker > rodada 19 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2523 MiB, RAM pico=5795 MiB, energia GPU=2045 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.6359 (classification=0.2802, bbox_regression=0.3557), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.6818 (classification=0.3135, bbox_regression=0.3683), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7273, LOSS_CLASSIFICATION=0.3794, LOSS_BBOX_REGRESSION=0.3478, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2648 MiB
[RTN] tracker > rodada 19 cliente 4: treino=9.6s (9.5s/epoca), VRAM pico=2648 MiB, RAM pico=5832 MiB, energia GPU=1971 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.10s, RAM pico=5413 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=27.67 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=45, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 19: PRECISION=0.7392, RECALL=0.8987, F1=0.8112, AP_TESE=0.8275, AP_VOC=0.8941, AP50=0.6271, F1_IOU50=0.6667, THRESHOLD=0.5000, PREDICTIONS=372.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8419
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8873 -> 0.8941 na rodada 19; limiar escolhido=0.60
[RTN] fl/srv > rodada 19/30 concluida em 46s; loss_treino=0.7742, F1_val=0.8112, AP_VOC_val=0.8941
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.7369 (classification=0.3553, bbox_regression=0.3816), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7033, LOSS_CLASSIFICATION=0.3402, LOSS_BBOX_REGRESSION=0.3631, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2548 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5823 MiB, energia GPU=1318 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.9425 (classification=0.5442, bbox_regression=0.3983), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8247, LOSS_CLASSIFICATION=0.4598, LOSS_BBOX_REGRESSION=0.3650, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2591 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2591 MiB, RAM pico=5821 MiB, energia GPU=1215 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.7167 (classification=0.3410, bbox_regression=0.3757), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.9404 (classification=0.5400, bbox_regression=0.4004), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8288, LOSS_CLASSIFICATION=0.4488, LOSS_BBOX_REGRESSION=0.3800, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2636 MiB
[RTN] tracker > rodada 20 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2636 MiB, RAM pico=5824 MiB, energia GPU=2197 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.6278 (classification=0.3177, bbox_regression=0.3101), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.6157 (classification=0.3143, bbox_regression=0.3014), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7283, LOSS_CLASSIFICATION=0.3989, LOSS_BBOX_REGRESSION=0.3295, BOXES=806.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 20 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2522 MiB, RAM pico=5809 MiB, energia GPU=2028 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.8332 (classification=0.4566, bbox_regression=0.3765), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.6447 (classification=0.3120, bbox_regression=0.3326), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7495, LOSS_CLASSIFICATION=0.3992, LOSS_BBOX_REGRESSION=0.3502, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2644 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2644 MiB, RAM pico=5795 MiB, energia GPU=1969 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.09s, RAM pico=5414 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=29.12 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=45, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 20: PRECISION=0.7520, RECALL=0.9020, F1=0.8202, AP_TESE=0.8327, AP_VOC=0.8939, AP50=0.6468, F1_IOU50=0.6805, THRESHOLD=0.5000, PREDICTIONS=367.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8445
[RTN] fl/ckpt > sem melhora: AP atual=0.8939, melhor=0.8941 (rodada 19)
[RTN] fl/srv > rodada 20/30 concluida em 45s; loss_treino=0.7677, F1_val=0.8202, AP_VOC_val=0.8939
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.6502 (classification=0.3097, bbox_regression=0.3405), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7023, LOSS_CLASSIFICATION=0.3390, LOSS_BBOX_REGRESSION=0.3633, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2550 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.3s (6.3s/epoca), VRAM pico=2550 MiB, RAM pico=5848 MiB, energia GPU=1223 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=0.7707 (classification=0.4234, bbox_regression=0.3473), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8081, LOSS_CLASSIFICATION=0.4447, LOSS_BBOX_REGRESSION=0.3633, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2589 MiB
[RTN] tracker > rodada 21 cliente 1: treino=5.7s (5.7s/epoca), VRAM pico=2589 MiB, RAM pico=5819 MiB, energia GPU=969 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.8499 (classification=0.4556, bbox_regression=0.3943), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=1.1043 (classification=0.6971, bbox_regression=0.4072), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8870, LOSS_CLASSIFICATION=0.5105, LOSS_BBOX_REGRESSION=0.3765, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2637 MiB
[RTN] tracker > rodada 21 cliente 2: treino=10.0s (10.0s/epoca), VRAM pico=2637 MiB, RAM pico=5836 MiB, energia GPU=1703 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.5334 (classification=0.1768, bbox_regression=0.3566), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=0.4728 (classification=0.1517, bbox_regression=0.3211), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7496, LOSS_CLASSIFICATION=0.4261, LOSS_BBOX_REGRESSION=0.3235, BOXES=853.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2520 MiB
[RTN] tracker > rodada 21 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2520 MiB, RAM pico=5825 MiB, energia GPU=1927 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.6800 (classification=0.3325, bbox_regression=0.3475), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=0.7016 (classification=0.3302, bbox_regression=0.3714), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7735, LOSS_CLASSIFICATION=0.4205, LOSS_BBOX_REGRESSION=0.3530, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2647 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2647 MiB, RAM pico=5815 MiB, energia GPU=1947 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.09s, RAM pico=5412 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=30.58 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 21: PRECISION=0.7562, RECALL=0.9020, F1=0.8227, AP_TESE=0.8358, AP_VOC=0.8980, AP50=0.6384, F1_IOU50=0.6826, THRESHOLD=0.5000, PREDICTIONS=365.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8506
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8941 -> 0.8980 na rodada 21; limiar escolhido=0.60
[RTN] fl/srv > rodada 21/30 concluida em 43s; loss_treino=0.7904, F1_val=0.8227, AP_VOC_val=0.8980
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.6716 (classification=0.3406, bbox_regression=0.3310), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7004, LOSS_CLASSIFICATION=0.3383, LOSS_BBOX_REGRESSION=0.3620, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2547 MiB
[RTN] tracker > rodada 22 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2547 MiB, RAM pico=5862 MiB, energia GPU=1346 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.7713 (classification=0.4272, bbox_regression=0.3442), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8162, LOSS_CLASSIFICATION=0.4540, LOSS_BBOX_REGRESSION=0.3622, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2594 MiB
[RTN] tracker > rodada 22 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2594 MiB, RAM pico=5835 MiB, energia GPU=1258 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.8619 (classification=0.4628, bbox_regression=0.3991), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.7830 (classification=0.3970, bbox_regression=0.3860), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8388, LOSS_CLASSIFICATION=0.4558, LOSS_BBOX_REGRESSION=0.3830, BOXES=5778.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 22 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2639 MiB, RAM pico=5826 MiB, energia GPU=2186 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.5921 (classification=0.2515, bbox_regression=0.3406), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=0.5007 (classification=0.2212, bbox_regression=0.2796), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6314, LOSS_CLASSIFICATION=0.3217, LOSS_BBOX_REGRESSION=0.3097, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2518 MiB
[RTN] tracker > rodada 22 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2518 MiB, RAM pico=5812 MiB, energia GPU=1966 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.7229 (classification=0.4038, bbox_regression=0.3191), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=0.6467 (classification=0.3261, bbox_regression=0.3206), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7640, LOSS_CLASSIFICATION=0.4164, LOSS_BBOX_REGRESSION=0.3476, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2641 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2641 MiB, RAM pico=5845 MiB, energia GPU=2002 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.09s, RAM pico=5412 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=32.04 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=50, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 22: PRECISION=0.7289, RECALL=0.9052, F1=0.8076, AP_TESE=0.8337, AP_VOC=0.8952, AP50=0.6685, F1_IOU50=0.6880, THRESHOLD=0.5000, PREDICTIONS=380.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8458
[RTN] fl/ckpt > sem melhora: AP atual=0.8952, melhor=0.8980 (rodada 21)
[RTN] fl/srv > rodada 22/30 concluida em 45s; loss_treino=0.7489, F1_val=0.8076, AP_VOC_val=0.8952
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.7251 (classification=0.3480, bbox_regression=0.3770), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7063, LOSS_CLASSIFICATION=0.3430, LOSS_BBOX_REGRESSION=0.3633, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2549 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5856 MiB, energia GPU=1327 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.7381 (classification=0.3893, bbox_regression=0.3487), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8211, LOSS_CLASSIFICATION=0.4577, LOSS_BBOX_REGRESSION=0.3634, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2587 MiB
[RTN] tracker > rodada 23 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2587 MiB, RAM pico=5817 MiB, energia GPU=1261 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.9052 (classification=0.5272, bbox_regression=0.3780), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.8921 (classification=0.5040, bbox_regression=0.3881), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.9270, LOSS_CLASSIFICATION=0.5493, LOSS_BBOX_REGRESSION=0.3777, BOXES=5847.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 23 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2641 MiB, RAM pico=5841 MiB, energia GPU=2271 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.6860 (classification=0.3165, bbox_regression=0.3696), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.8875 (classification=0.5385, bbox_regression=0.3489), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6731, LOSS_CLASSIFICATION=0.3468, LOSS_BBOX_REGRESSION=0.3263, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 23 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5815 MiB, energia GPU=2018 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.5908 (classification=0.2575, bbox_regression=0.3333), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.7420 (classification=0.3824, bbox_regression=0.3596), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6995, LOSS_CLASSIFICATION=0.3494, LOSS_BBOX_REGRESSION=0.3501, BOXES=3233.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2647 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2647 MiB, RAM pico=5814 MiB, energia GPU=1945 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.09s, RAM pico=5412 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=33.49 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=49, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=52, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 23: PRECISION=0.7349, RECALL=0.9150, F1=0.8151, AP_TESE=0.8442, AP_VOC=0.8972, AP50=0.6403, F1_IOU50=0.6812, THRESHOLD=0.5000, PREDICTIONS=381.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8428
[RTN] fl/ckpt > sem melhora: AP atual=0.8972, melhor=0.8980 (rodada 21)
[RTN] fl/srv > rodada 23/30 concluida em 45s; loss_treino=0.7682, F1_val=0.8151, AP_VOC_val=0.8972
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.6968 (classification=0.3481, bbox_regression=0.3487), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6992, LOSS_CLASSIFICATION=0.3369, LOSS_BBOX_REGRESSION=0.3624, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2548 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5824 MiB, energia GPU=1373 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.7141 (classification=0.3609, bbox_regression=0.3532), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8377, LOSS_CLASSIFICATION=0.4741, LOSS_BBOX_REGRESSION=0.3636, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2593 MiB
[RTN] tracker > rodada 24 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2593 MiB, RAM pico=5818 MiB, energia GPU=1232 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.9224 (classification=0.5199, bbox_regression=0.4026), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.8179 (classification=0.4308, bbox_regression=0.3871), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8532, LOSS_CLASSIFICATION=0.4718, LOSS_BBOX_REGRESSION=0.3814, BOXES=5739.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 24 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2638 MiB, RAM pico=5816 MiB, energia GPU=2239 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=0.5513 (classification=0.2337, bbox_regression=0.3176), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.6702 (classification=0.3324, bbox_regression=0.3378), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7116, LOSS_CLASSIFICATION=0.3843, LOSS_BBOX_REGRESSION=0.3273, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 24 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5803 MiB, energia GPU=2011 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.7210 (classification=0.3419, bbox_regression=0.3791), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.7130 (classification=0.3187, bbox_regression=0.3943), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7368, LOSS_CLASSIFICATION=0.3872, LOSS_BBOX_REGRESSION=0.3495, BOXES=3240.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2642 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2642 MiB, RAM pico=5828 MiB, energia GPU=1933 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.10s, RAM pico=5411 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=34.95 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 24: PRECISION=0.7794, RECALL=0.8889, F1=0.8305, AP_TESE=0.8254, AP_VOC=0.8945, AP50=0.6433, F1_IOU50=0.6901, THRESHOLD=0.5000, PREDICTIONS=349.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8463
[RTN] fl/ckpt > sem melhora: AP atual=0.8945, melhor=0.8980 (rodada 21)
[RTN] fl/srv > rodada 24/30 concluida em 45s; loss_treino=0.7682, F1_val=0.8305, AP_VOC_val=0.8945
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.7316 (classification=0.3626, bbox_regression=0.3690), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7023, LOSS_CLASSIFICATION=0.3418, LOSS_BBOX_REGRESSION=0.3605, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2552 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2552 MiB, RAM pico=5864 MiB, energia GPU=1413 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7474 (classification=0.3912, bbox_regression=0.3562), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8135, LOSS_CLASSIFICATION=0.4501, LOSS_BBOX_REGRESSION=0.3635, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2588 MiB
[RTN] tracker > rodada 25 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5824 MiB, energia GPU=1266 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.9640 (classification=0.5687, bbox_regression=0.3953), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8373 (classification=0.4331, bbox_regression=0.4042), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8717, LOSS_CLASSIFICATION=0.4909, LOSS_BBOX_REGRESSION=0.3809, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2634 MiB
[RTN] tracker > rodada 25 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2634 MiB, RAM pico=5844 MiB, energia GPU=2187 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.5362 (classification=0.2036, bbox_regression=0.3326), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.6677 (classification=0.2960, bbox_regression=0.3717), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6445, LOSS_CLASSIFICATION=0.3187, LOSS_BBOX_REGRESSION=0.3258, BOXES=857.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2525 MiB
[RTN] tracker > rodada 25 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2525 MiB, RAM pico=5809 MiB, energia GPU=1939 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.7142 (classification=0.3684, bbox_regression=0.3458), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.6336 (classification=0.2943, bbox_regression=0.3393), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7348, LOSS_CLASSIFICATION=0.3904, LOSS_BBOX_REGRESSION=0.3444, BOXES=3218.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2649 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2649 MiB, RAM pico=5822 MiB, energia GPU=1898 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.09s, RAM pico=5410 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=36.41 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 25: PRECISION=0.7493, RECALL=0.8987, F1=0.8172, AP_TESE=0.8325, AP_VOC=0.8951, AP50=0.6345, F1_IOU50=0.6746, THRESHOLD=0.5000, PREDICTIONS=367.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8493
[RTN] fl/ckpt > sem melhora: AP atual=0.8951, melhor=0.8980 (rodada 21)
[RTN] fl/srv > rodada 25/30 concluida em 45s; loss_treino=0.7537, F1_val=0.8172, AP_VOC_val=0.8951
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.6236 (classification=0.2993, bbox_regression=0.3242), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7019, LOSS_CLASSIFICATION=0.3403, LOSS_BBOX_REGRESSION=0.3616, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2547 MiB
[RTN] tracker > rodada 26 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2547 MiB, RAM pico=5840 MiB, energia GPU=1375 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.7419 (classification=0.3875, bbox_regression=0.3544), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8148, LOSS_CLASSIFICATION=0.4513, LOSS_BBOX_REGRESSION=0.3634, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2590 MiB
[RTN] tracker > rodada 26 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2590 MiB, RAM pico=5825 MiB, energia GPU=1207 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.7516 (classification=0.3989, bbox_regression=0.3528), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.7827 (classification=0.4177, bbox_regression=0.3650), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8456, LOSS_CLASSIFICATION=0.4649, LOSS_BBOX_REGRESSION=0.3807, BOXES=5754.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 26 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2638 MiB, RAM pico=5829 MiB, energia GPU=2149 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.5536 (classification=0.2198, bbox_regression=0.3338), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.6197 (classification=0.2809, bbox_regression=0.3388), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6184, LOSS_CLASSIFICATION=0.3023, LOSS_BBOX_REGRESSION=0.3161, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2525 MiB
[RTN] tracker > rodada 26 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2525 MiB, RAM pico=5805 MiB, energia GPU=1971 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.9192 (classification=0.5370, bbox_regression=0.3822), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.5636 (classification=0.2286, bbox_regression=0.3350), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6990, LOSS_CLASSIFICATION=0.3474, LOSS_BBOX_REGRESSION=0.3516, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2645 MiB
[RTN] tracker > rodada 26 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2645 MiB, RAM pico=5826 MiB, energia GPU=1915 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.09s, RAM pico=5411 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=37.86 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 26: PRECISION=0.7654, RECALL=0.8954, F1=0.8253, AP_TESE=0.8288, AP_VOC=0.8972, AP50=0.6418, F1_IOU50=0.6837, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8391
[RTN] fl/ckpt > sem melhora: AP atual=0.8972, melhor=0.8980 (rodada 21)
[RTN] fl/srv > rodada 26/30 concluida em 44s; loss_treino=0.7330, F1_val=0.8253, AP_VOC_val=0.8972
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6217 (classification=0.2789, bbox_regression=0.3428), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6945, LOSS_CLASSIFICATION=0.3338, LOSS_BBOX_REGRESSION=0.3607, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2549 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5801 MiB, energia GPU=1345 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8467 (classification=0.4785, bbox_regression=0.3682), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8190, LOSS_CLASSIFICATION=0.4539, LOSS_BBOX_REGRESSION=0.3650, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2589 MiB
[RTN] tracker > rodada 27 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5778 MiB, energia GPU=1237 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.8232 (classification=0.4547, bbox_regression=0.3686), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=0.7046 (classification=0.3731, bbox_regression=0.3315), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8459, LOSS_CLASSIFICATION=0.4655, LOSS_BBOX_REGRESSION=0.3804, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2639 MiB
[RTN] tracker > rodada 27 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2639 MiB, RAM pico=5796 MiB, energia GPU=2227 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.4870 (classification=0.2218, bbox_regression=0.2652), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.6849 (classification=0.3365, bbox_regression=0.3484), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6545, LOSS_CLASSIFICATION=0.3326, LOSS_BBOX_REGRESSION=0.3219, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2522 MiB
[RTN] tracker > rodada 27 cliente 3: treino=9.9s (9.8s/epoca), VRAM pico=2522 MiB, RAM pico=5779 MiB, energia GPU=2063 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.6008 (classification=0.2709, bbox_regression=0.3299), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.7322 (classification=0.3774, bbox_regression=0.3549), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7370, LOSS_CLASSIFICATION=0.3890, LOSS_BBOX_REGRESSION=0.3480, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2651 MiB
[RTN] tracker > rodada 27 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2651 MiB, RAM pico=5774 MiB, energia GPU=1892 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.15s, RAM pico=5388 MiB (+14; modelos em memoria=972 MiB), comunicacao acumulada=39.32 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 27: PRECISION=0.7682, RECALL=0.8987, F1=0.8283, AP_TESE=0.8322, AP_VOC=0.8951, AP50=0.6331, F1_IOU50=0.6867, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8396
[RTN] fl/ckpt > sem melhora: AP atual=0.8951, melhor=0.8980 (rodada 21)
[RTN] fl/srv > rodada 27/30 concluida em 45s; loss_treino=0.7496, F1_val=0.8283, AP_VOC_val=0.8951
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7439 (classification=0.3550, bbox_regression=0.3889), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7024, LOSS_CLASSIFICATION=0.3414, LOSS_BBOX_REGRESSION=0.3610, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2547 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.3s (6.3s/epoca), VRAM pico=2547 MiB, RAM pico=5831 MiB, energia GPU=1323 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.8350 (classification=0.4733, bbox_regression=0.3617), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8318, LOSS_CLASSIFICATION=0.4676, LOSS_BBOX_REGRESSION=0.3642, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2594 MiB
[RTN] tracker > rodada 28 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2594 MiB, RAM pico=5794 MiB, energia GPU=1264 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.8197 (classification=0.4345, bbox_regression=0.3852), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.7105 (classification=0.3141, bbox_regression=0.3964), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8419, LOSS_CLASSIFICATION=0.4585, LOSS_BBOX_REGRESSION=0.3834, BOXES=5826.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2634 MiB
[RTN] tracker > rodada 28 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2634 MiB, RAM pico=5808 MiB, energia GPU=2222 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.6495 (classification=0.3193, bbox_regression=0.3302), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.6812 (classification=0.3510, bbox_regression=0.3302), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6624, LOSS_CLASSIFICATION=0.3337, LOSS_BBOX_REGRESSION=0.3287, BOXES=875.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2525 MiB
[RTN] tracker > rodada 28 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2525 MiB, RAM pico=5799 MiB, energia GPU=2062 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=3.9304 (classification=3.6714, bbox_regression=0.2590), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.5764 (classification=0.2559, bbox_regression=0.3205), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7236, LOSS_CLASSIFICATION=0.3764, LOSS_BBOX_REGRESSION=0.3472, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2647 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2647 MiB, RAM pico=5795 MiB, energia GPU=1925 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.09s, RAM pico=5387 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=40.77 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 28: PRECISION=0.7756, RECALL=0.8922, F1=0.8298, AP_TESE=0.8300, AP_VOC=0.8968, AP50=0.6365, F1_IOU50=0.6809, THRESHOLD=0.5000, PREDICTIONS=352.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8413
[RTN] fl/ckpt > sem melhora: AP atual=0.8968, melhor=0.8980 (rodada 21)
[RTN] fl/srv > rodada 28/30 concluida em 45s; loss_treino=0.7505, F1_val=0.8298, AP_VOC_val=0.8968
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.6494 (classification=0.3074, bbox_regression=0.3420), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7076, LOSS_CLASSIFICATION=0.3462, LOSS_BBOX_REGRESSION=0.3614, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2550 MiB
[RTN] tracker > rodada 29 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5843 MiB, energia GPU=1374 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=0.9887 (classification=0.5704, bbox_regression=0.4184), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8223, LOSS_CLASSIFICATION=0.4545, LOSS_BBOX_REGRESSION=0.3678, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2592 MiB
[RTN] tracker > rodada 29 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2592 MiB, RAM pico=5838 MiB, energia GPU=1299 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.6896 (classification=0.3245, bbox_regression=0.3651), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.9373 (classification=0.5443, bbox_regression=0.3930), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8420, LOSS_CLASSIFICATION=0.4618, LOSS_BBOX_REGRESSION=0.3802, BOXES=5770.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2638 MiB
[RTN] tracker > rodada 29 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2638 MiB, RAM pico=5833 MiB, energia GPU=2268 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=1.0373 (classification=0.6391, bbox_regression=0.3983), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.8049 (classification=0.4137, bbox_regression=0.3912), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6851, LOSS_CLASSIFICATION=0.3649, LOSS_BBOX_REGRESSION=0.3203, BOXES=846.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2522 MiB
[RTN] tracker > rodada 29 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2522 MiB, RAM pico=5801 MiB, energia GPU=2032 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.6044 (classification=0.2620, bbox_regression=0.3424), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.8477 (classification=0.4910, bbox_regression=0.3567), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7027, LOSS_CLASSIFICATION=0.3559, LOSS_BBOX_REGRESSION=0.3468, BOXES=3197.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2644 MiB
[RTN] tracker > rodada 29 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2644 MiB, RAM pico=5809 MiB, energia GPU=1904 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.09s, RAM pico=5388 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=42.23 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 29: PRECISION=0.7569, RECALL=0.8954, F1=0.8204, AP_TESE=0.8306, AP_VOC=0.8896, AP50=0.6336, F1_IOU50=0.6796, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8399
[RTN] fl/ckpt > sem melhora: AP atual=0.8896, melhor=0.8980 (rodada 21)
[RTN] fl/srv > rodada 29/30 concluida em 45s; loss_treino=0.7507, F1_val=0.8204, AP_VOC_val=0.8896
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.7072 (classification=0.3644, bbox_regression=0.3428), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7101, LOSS_CLASSIFICATION=0.3483, LOSS_BBOX_REGRESSION=0.3618, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2547 MiB
[RTN] tracker > rodada 30 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5816 MiB, energia GPU=1364 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9065 (classification=0.5275, bbox_regression=0.3790), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8355, LOSS_CLASSIFICATION=0.4695, LOSS_BBOX_REGRESSION=0.3660, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2590 MiB
[RTN] tracker > rodada 30 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2590 MiB, RAM pico=5794 MiB, energia GPU=1271 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.7941 (classification=0.4160, bbox_regression=0.3781), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.8181 (classification=0.4660, bbox_regression=0.3521), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.9161, LOSS_CLASSIFICATION=0.5407, LOSS_BBOX_REGRESSION=0.3754, BOXES=5760.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2635 MiB
[RTN] tracker > rodada 30 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2635 MiB, RAM pico=5789 MiB, energia GPU=2174 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.6210 (classification=0.2940, bbox_regression=0.3270), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.6600 (classification=0.3184, bbox_regression=0.3415), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6974, LOSS_CLASSIFICATION=0.3758, LOSS_BBOX_REGRESSION=0.3216, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 30 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2522 MiB, RAM pico=5774 MiB, energia GPU=2021 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.6680 (classification=0.3110, bbox_regression=0.3570), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.6679 (classification=0.3270, bbox_regression=0.3409), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6769, LOSS_CLASSIFICATION=0.3316, LOSS_BBOX_REGRESSION=0.3453, BOXES=3236.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2651 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2651 MiB, RAM pico=5804 MiB, energia GPU=1862 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.10s, RAM pico=5405 MiB (+18; modelos em memoria=972 MiB), comunicacao acumulada=43.69 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 30: PRECISION=0.7582, RECALL=0.9020, F1=0.8239, AP_TESE=0.8326, AP_VOC=0.8897, AP50=0.6348, F1_IOU50=0.6776, THRESHOLD=0.5000, PREDICTIONS=364.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8399
[RTN] fl/ckpt > sem melhora: AP atual=0.8897, melhor=0.8980 (rodada 21)
[RTN] fl/srv > rodada 30/30 concluida em 45s; loss_treino=0.7687, F1_val=0.8239, AP_VOC_val=0.8897
[RTN] OK: treino federado (fednova) | 1353.2s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 21 com limiar 0.60
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=43, acertos(IoU 0.1)=33
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=21, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=51, acertos(IoU 0.1)=35
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=23, acertos(IoU 0.1)=18
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=28
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=16, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=26, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=56, acertos(IoU 0.1)=39
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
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
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=14, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=29, acertos(IoU 0.1)=24
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=24, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8298, RECALL=0.8974, F1=0.8623, AP_TESE=0.8562, AP_VOC=0.9240, AP50=0.6928, F1_IOU50=0.7324, THRESHOLD=0.5000, PREDICTIONS=664.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.60 (escolhido na validacao): PRECISION=0.8771, RECALL=0.8371, F1=0.8567, AP_TESE=0.8052, AP_VOC=0.9240, AP50=0.6928, F1_IOU50=0.7350, THRESHOLD=0.6000, PREDICTIONS=586.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.075s +- 0.005s, RAM +0 MiB (modelos em memoria=972 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.146s +- 0.008s, RAM +172 MiB (modelos em memoria=1667 MiB)
[RTN] OK: escalabilidade da agregacao | 1.2s
[codecarbon WARNING @ 09:53:51] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.69 GB (download 21.84 + upload 21.84) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.4 s |
[RTN] tracker > | tempo medio por epoca local | 8.4 s |
[RTN] tracker > | pico de VRAM num cliente | 2654 MiB |
[RTN] tracker > | pico de RAM (processo) | 5877 MiB |
[RTN] tracker > | energia da GPU nos clientes | 72.7 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.10 s |
[RTN] tracker > | pico de RAM na agregacao | +189 MiB medidos; 972 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.075, 10: 0.146 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 44: ok em 0.38 h
[RTN] sementes > ===== semente 45 (4/5) =====
[RTN] rtn/run > experimento federado: retinanet-fednova
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fednova-3/input codigo=/nfs/tmp/bernardozschaber/fednova-3/input output=/output/seed_45
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fednova', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_45', 'RETINA_SEED': '45', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=45, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fednova-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 59 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fednova-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fednova-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fednova-3/input/Dataset/Annotation.csv (113694 bytes)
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
[RTN] OK: validar e carregar as imagens anotadas | 5.6s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.1s
[RTN] OK: construcao do Dataset | 5.7s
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
[RTN] fl/srv > estrategia=fednova; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.6 MB (362/362 tensores; BatchNorm: 265 tensores, agregados)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.4s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 09:54:02] offline tracker init
[codecarbon WARNING @ 09:54:02] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fednova-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_45/tracker
[RTN] OK: montar servidor e clientes | 2.8s
[RTN] INICIO: treino federado (fednova)
[RTN] fl/srv > INICIO: fednova, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[17, 10, 6, 16]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fednova-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.3423 (classification=1.7417, bbox_regression=0.6006), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.4752, LOSS_CLASSIFICATION=1.8617, LOSS_BBOX_REGRESSION=0.6135, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2551 MiB
[RTN] tracker > rodada 1 cliente 0: treino=7.2s (7.2s/epoca), VRAM pico=2551 MiB, RAM pico=3357 MiB, energia GPU=1450 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[34, 15, 11, 12]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=2.9952 (classification=2.3863, bbox_regression=0.6089), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.7223, LOSS_CLASSIFICATION=2.1248, LOSS_BBOX_REGRESSION=0.5975, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2590 MiB
[RTN] tracker > rodada 1 cliente 1: treino=5.6s (5.6s/epoca), VRAM pico=2590 MiB, RAM pico=3343 MiB, energia GPU=1157 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[2, 48, 8, 6]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.3811 (classification=1.7799, bbox_regression=0.6012), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=2.1605 (classification=1.5724, bbox_regression=0.5881), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.5945, LOSS_CLASSIFICATION=1.9994, LOSS_BBOX_REGRESSION=0.5951, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2636 MiB
[RTN] tracker > rodada 1 cliente 2: treino=10.0s (10.0s/epoca), VRAM pico=2636 MiB, RAM pico=3511 MiB, energia GPU=2086 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[1, 13, 2, 6]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=2.7536 (classification=2.1126, bbox_regression=0.6410), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.5033 (classification=1.9130, bbox_regression=0.5903), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.9561, LOSS_CLASSIFICATION=2.3570, LOSS_BBOX_REGRESSION=0.5991, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2519 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.2s (9.2s/epoca), VRAM pico=2519 MiB, RAM pico=3660 MiB, energia GPU=1946 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[10, 1, 4, 7]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=2.5647 (classification=1.9521, bbox_regression=0.6127), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=1.9330 (classification=1.3255, bbox_regression=0.6074), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.8150, LOSS_CLASSIFICATION=2.2064, LOSS_BBOX_REGRESSION=0.6086, BOXES=3207.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2645 MiB
[RTN] tracker > rodada 1 cliente 4: treino=8.9s (8.9s/epoca), VRAM pico=2645 MiB, RAM pico=3800 MiB, energia GPU=1891 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.09s, RAM pico=3953 MiB (+187; modelos em memoria=972 MiB), comunicacao acumulada=1.46 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=8, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=2, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=5, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=7, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=14, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=8, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] fl/valid > rodada 1: PRECISION=0.3210, RECALL=0.0850, F1=0.1344, AP_TESE=0.0296, AP_VOC=0.1867, AP50=0.0109, F1_IOU50=0.0103, THRESHOLD=0.5000, PREDICTIONS=81.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.3000, F1_BEST_THRESHOLD=0.2845
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.1867 na rodada 1; limiar escolhido=0.30
[RTN] fl/srv > rodada 1/30 concluida em 44s; loss_treino=2.7290, F1_val=0.1344, AP_VOC_val=0.1867
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.3984 (classification=0.8049, bbox_regression=0.5935), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.3764, LOSS_CLASSIFICATION=0.7810, LOSS_BBOX_REGRESSION=0.5954, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.3s (6.3s/epoca), VRAM pico=2547 MiB, RAM pico=4660 MiB, energia GPU=1317 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.4181 (classification=0.8336, bbox_regression=0.5846), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.6748, LOSS_CLASSIFICATION=1.0904, LOSS_BBOX_REGRESSION=0.5844, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2587 MiB
[RTN] tracker > rodada 2 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2587 MiB, RAM pico=4576 MiB, energia GPU=1229 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.7376 (classification=1.1759, bbox_regression=0.5617), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=1.5454 (classification=0.9438, bbox_regression=0.6016), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.8782, LOSS_CLASSIFICATION=1.3070, LOSS_BBOX_REGRESSION=0.5712, BOXES=5745.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2635 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2635 MiB, RAM pico=4792 MiB, energia GPU=2184 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
/nfs/tmp/bernardozschaber/fednova-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=2.2857 (classification=1.7108, bbox_regression=0.5749), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=1.6616 (classification=1.0779, bbox_regression=0.5837), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=3.1767, LOSS_CLASSIFICATION=2.6195, LOSS_BBOX_REGRESSION=0.5571, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 2 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2523 MiB, RAM pico=4855 MiB, energia GPU=1987 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=1.6774 (classification=1.0788, bbox_regression=0.5987), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=1.6507 (classification=1.0725, bbox_regression=0.5783), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.9693, LOSS_CLASSIFICATION=1.3803, LOSS_BBOX_REGRESSION=0.5890, BOXES=3187.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2646 MiB
[RTN] tracker > rodada 2 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2646 MiB, RAM pico=4949 MiB, energia GPU=1935 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.15s, RAM pico=5137 MiB (+187; modelos em memoria=972 MiB), comunicacao acumulada=2.91 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=47, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=26, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=9, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=38, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=87, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=21, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=30, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=45, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=28, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=20, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=86, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=47, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=53, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=61, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=64, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=54, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=28, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=107, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=24, acertos(IoU 0.1)=16
[RTN] fl/valid > rodada 2: PRECISION=0.2500, RECALL=0.7222, F1=0.3714, AP_TESE=0.3850, AP_VOC=0.5127, AP50=0.1263, F1_IOU50=0.1613, THRESHOLD=0.5000, PREDICTIONS=884.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.8500, F1_BEST_THRESHOLD=0.5000
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.1867 -> 0.5127 na rodada 2; limiar escolhido=0.85
[RTN] fl/srv > rodada 2/30 concluida em 45s; loss_treino=2.1032, F1_val=0.3714, AP_VOC_val=0.5127
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.1180 (classification=0.5707, bbox_regression=0.5473), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1166, LOSS_CLASSIFICATION=0.5529, LOSS_BBOX_REGRESSION=0.5636, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2550 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5524 MiB, energia GPU=1357 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.2455 (classification=0.6893, bbox_regression=0.5562), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.3644, LOSS_CLASSIFICATION=0.8013, LOSS_BBOX_REGRESSION=0.5631, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 3 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5480 MiB, energia GPU=1274 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=1.3093 (classification=0.7545, bbox_regression=0.5548), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.3112 (classification=0.7663, bbox_regression=0.5450), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4571, LOSS_CLASSIFICATION=0.9120, LOSS_BBOX_REGRESSION=0.5452, BOXES=5762.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2634 MiB, RAM pico=5489 MiB, energia GPU=2186 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=7.8704 (classification=7.4471, bbox_regression=0.4233), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=1.3410 (classification=0.7548, bbox_regression=0.5862), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=2.0357, LOSS_CLASSIFICATION=1.4876, LOSS_BBOX_REGRESSION=0.5482, BOXES=887.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2529 MiB
[RTN] tracker > rodada 3 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2529 MiB, RAM pico=5485 MiB, energia GPU=1959 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.4227 (classification=0.8500, bbox_regression=0.5727), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.0724 (classification=0.5284, bbox_regression=0.5440), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4960, LOSS_CLASSIFICATION=0.9377, LOSS_BBOX_REGRESSION=0.5583, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 3 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2648 MiB, RAM pico=5435 MiB, energia GPU=1919 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.10s, RAM pico=5466 MiB (+172; modelos em memoria=972 MiB), comunicacao acumulada=4.37 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=28, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=16, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=33, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=18, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=17, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=27, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=25, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=46, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=19, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=23, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=29, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=42, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=21, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=24, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=56, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=22, acertos(IoU 0.1)=19
[RTN] fl/valid > rodada 3: PRECISION=0.4715, RECALL=0.7582, F1=0.5815, AP_TESE=0.5849, AP_VOC=0.6801, AP50=0.2621, F1_IOU50=0.3233, THRESHOLD=0.5000, PREDICTIONS=492.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.7000, F1_BEST_THRESHOLD=0.6324
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.5127 -> 0.6801 na rodada 3; limiar escolhido=0.70
[RTN] fl/srv > rodada 3/30 concluida em 45s; loss_treino=1.5391, F1_val=0.5815, AP_VOC_val=0.6801
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=1.0281 (classification=0.5044, bbox_regression=0.5237), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0551, LOSS_CLASSIFICATION=0.5252, LOSS_BBOX_REGRESSION=0.5299, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5796 MiB, energia GPU=1320 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.2227 (classification=0.6885, bbox_regression=0.5342), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2061, LOSS_CLASSIFICATION=0.6680, LOSS_BBOX_REGRESSION=0.5381, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 4 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2593 MiB, RAM pico=5730 MiB, energia GPU=1226 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.3584 (classification=0.8249, bbox_regression=0.5335), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.1463 (classification=0.6226, bbox_regression=0.5237), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2872, LOSS_CLASSIFICATION=0.7618, LOSS_BBOX_REGRESSION=0.5255, BOXES=5796.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 4 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2640 MiB, RAM pico=5839 MiB, energia GPU=2173 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=5.2760 (classification=4.8756, bbox_regression=0.4005), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=1.0393 (classification=0.5208, bbox_regression=0.5185), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.3399, LOSS_CLASSIFICATION=0.8380, LOSS_BBOX_REGRESSION=0.5020, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 4 cliente 3: treino=9.4s (9.4s/epoca), VRAM pico=2522 MiB, RAM pico=5753 MiB, energia GPU=1948 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.0412 (classification=0.4977, bbox_regression=0.5435), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=1.2287 (classification=0.7158, bbox_regression=0.5129), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2551, LOSS_CLASSIFICATION=0.7300, LOSS_BBOX_REGRESSION=0.5251, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2650 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2650 MiB, RAM pico=5764 MiB, energia GPU=1935 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.12s, RAM pico=5485 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=5.82 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=14, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=26, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=27, acertos(IoU 0.1)=16
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=10, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=30, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=38, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=8, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=21, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=34, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=14, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=47, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=23
[RTN] fl/valid > rodada 4: PRECISION=0.5942, RECALL=0.8039, F1=0.6833, AP_TESE=0.6737, AP_VOC=0.7772, AP50=0.3130, F1_IOU50=0.4000, THRESHOLD=0.5000, PREDICTIONS=414.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.7086
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6801 -> 0.7772 na rodada 4; limiar escolhido=0.60
[RTN] fl/srv > rodada 4/30 concluida em 45s; loss_treino=1.2464, F1_val=0.6833, AP_VOC_val=0.7772
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=0.9674 (classification=0.4738, bbox_regression=0.4935), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9390, LOSS_CLASSIFICATION=0.4390, LOSS_BBOX_REGRESSION=0.5000, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2552 MiB
[RTN] tracker > rodada 5 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2552 MiB, RAM pico=5830 MiB, energia GPU=1370 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=1.0395 (classification=0.5358, bbox_regression=0.5037), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1204, LOSS_CLASSIFICATION=0.6029, LOSS_BBOX_REGRESSION=0.5175, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2590 MiB
[RTN] tracker > rodada 5 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5785 MiB, energia GPU=1278 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.5511 (classification=1.0437, bbox_regression=0.5074), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.0564 (classification=0.5515, bbox_regression=0.5049), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.2996, LOSS_CLASSIFICATION=0.7930, LOSS_BBOX_REGRESSION=0.5066, BOXES=5723.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2637 MiB
[RTN] tracker > rodada 5 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2637 MiB, RAM pico=5808 MiB, energia GPU=2249 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=1.4950 (classification=0.9784, bbox_regression=0.5166), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=1.1702 (classification=0.6716, bbox_regression=0.4986), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.4664, LOSS_CLASSIFICATION=0.9959, LOSS_BBOX_REGRESSION=0.4705, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 5 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2522 MiB, RAM pico=5788 MiB, energia GPU=1960 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=1.1060 (classification=0.5992, bbox_regression=0.5068), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=1.0125 (classification=0.4910, bbox_regression=0.5215), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.3815, LOSS_CLASSIFICATION=0.8865, LOSS_BBOX_REGRESSION=0.4950, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 5 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2642 MiB, RAM pico=5748 MiB, energia GPU=1894 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.09s, RAM pico=5514 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=7.28 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=25, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=33, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=38, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=31, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=43, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=24
[RTN] fl/valid > rodada 5: PRECISION=0.6992, RECALL=0.8431, F1=0.7644, AP_TESE=0.7480, AP_VOC=0.8272, AP50=0.3936, F1_IOU50=0.5126, THRESHOLD=0.5000, PREDICTIONS=369.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.7750
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7772 -> 0.8272 na rodada 5; limiar escolhido=0.60
[RTN] fl/srv > rodada 5/30 concluida em 45s; loss_treino=1.2785, F1_val=0.7644, AP_VOC_val=0.8272
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=0.8907 (classification=0.4104, bbox_regression=0.4803), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.8935, LOSS_CLASSIFICATION=0.4175, LOSS_BBOX_REGRESSION=0.4759, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 6 cliente 0: treino=7.0s (7.0s/epoca), VRAM pico=2547 MiB, RAM pico=5798 MiB, energia GPU=1437 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=0.9897 (classification=0.4874, bbox_regression=0.5023), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0997, LOSS_CLASSIFICATION=0.6019, LOSS_BBOX_REGRESSION=0.4978, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2590 MiB
[RTN] tracker > rodada 6 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5746 MiB, energia GPU=1298 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=1.3466 (classification=0.8460, bbox_regression=0.5006), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.1998 (classification=0.7262, bbox_regression=0.4736), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.5600, LOSS_CLASSIFICATION=1.0786, LOSS_BBOX_REGRESSION=0.4814, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2636 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2636 MiB, RAM pico=5748 MiB, energia GPU=2248 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=0.9067 (classification=0.4333, bbox_regression=0.4734), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=0.8175 (classification=0.3720, bbox_regression=0.4455), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1076, LOSS_CLASSIFICATION=0.6627, LOSS_BBOX_REGRESSION=0.4449, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 6 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2524 MiB, RAM pico=5713 MiB, energia GPU=1998 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=0.9735 (classification=0.5122, bbox_regression=0.4613), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=0.8208 (classification=0.3818, bbox_regression=0.4391), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0557, LOSS_CLASSIFICATION=0.5788, LOSS_BBOX_REGRESSION=0.4769, BOXES=3224.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2645 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2645 MiB, RAM pico=5820 MiB, energia GPU=1980 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.10s, RAM pico=5481 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=8.74 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=29, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=33, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=24, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=27, acertos(IoU 0.1)=24
[RTN] fl/valid > rodada 6: PRECISION=0.7918, RECALL=0.8203, F1=0.8058, AP_TESE=0.7459, AP_VOC=0.8469, AP50=0.4419, F1_IOU50=0.5586, THRESHOLD=0.5000, PREDICTIONS=317.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8058
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8272 -> 0.8469 na rodada 6; limiar escolhido=0.50
[RTN] fl/srv > rodada 6/30 concluida em 47s; loss_treino=1.1765, F1_val=0.8058, AP_VOC_val=0.8469
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.8405 (classification=0.3723, bbox_regression=0.4682), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8495, LOSS_CLASSIFICATION=0.3959, LOSS_BBOX_REGRESSION=0.4536, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5777 MiB, energia GPU=1392 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=1.1722 (classification=0.6894, bbox_regression=0.4828), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0312, LOSS_CLASSIFICATION=0.5533, LOSS_BBOX_REGRESSION=0.4779, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2587 MiB
[RTN] tracker > rodada 7 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2587 MiB, RAM pico=5749 MiB, energia GPU=1309 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=0.9923 (classification=0.5124, bbox_regression=0.4799), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=1.1187 (classification=0.6269, bbox_regression=0.4918), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0830, LOSS_CLASSIFICATION=0.6125, LOSS_BBOX_REGRESSION=0.4705, BOXES=5747.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2637 MiB
[RTN] tracker > rodada 7 cliente 2: treino=11.0s (10.9s/epoca), VRAM pico=2637 MiB, RAM pico=5733 MiB, energia GPU=2243 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=1.0520 (classification=0.5909, bbox_regression=0.4611), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=0.7404 (classification=0.3230, bbox_regression=0.4174), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0466, LOSS_CLASSIFICATION=0.6181, LOSS_BBOX_REGRESSION=0.4285, BOXES=841.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2523 MiB
[RTN] tracker > rodada 7 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2523 MiB, RAM pico=5719 MiB, energia GPU=1996 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=0.9148 (classification=0.4474, bbox_regression=0.4674), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=0.8600 (classification=0.4188, bbox_regression=0.4412), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9500, LOSS_CLASSIFICATION=0.4979, LOSS_BBOX_REGRESSION=0.4521, BOXES=3200.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2646 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2646 MiB, RAM pico=5745 MiB, energia GPU=1967 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.10s, RAM pico=5499 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=10.19 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=53, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=42, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 7: PRECISION=0.7154, RECALL=0.8954, F1=0.7954, AP_TESE=0.8138, AP_VOC=0.8701, AP50=0.4785, F1_IOU50=0.5776, THRESHOLD=0.5000, PREDICTIONS=383.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8288
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8469 -> 0.8701 na rodada 7; limiar escolhido=0.60
[RTN] fl/srv > rodada 7/30 concluida em 47s; loss_treino=1.0023, F1_val=0.7954, AP_VOC_val=0.8701
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.8609 (classification=0.4100, bbox_regression=0.4510), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8082, LOSS_CLASSIFICATION=0.3778, LOSS_BBOX_REGRESSION=0.4304, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2550 MiB
[RTN] tracker > rodada 8 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5800 MiB, energia GPU=1385 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=0.9755 (classification=0.5174, bbox_regression=0.4581), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9910, LOSS_CLASSIFICATION=0.5371, LOSS_BBOX_REGRESSION=0.4539, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2594 MiB
[RTN] tracker > rodada 8 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2594 MiB, RAM pico=5781 MiB, energia GPU=1286 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=1.0186 (classification=0.5447, bbox_regression=0.4739), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=0.9767 (classification=0.5110, bbox_regression=0.4657), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0760, LOSS_CLASSIFICATION=0.6251, LOSS_BBOX_REGRESSION=0.4509, BOXES=5765.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 8 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2640 MiB, RAM pico=5720 MiB, energia GPU=2146 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=0.7114 (classification=0.3032, bbox_regression=0.4082), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.7060 (classification=0.3058, bbox_regression=0.4002), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9294, LOSS_CLASSIFICATION=0.5289, LOSS_BBOX_REGRESSION=0.4005, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 8 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5704 MiB, energia GPU=2012 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=1.0571 (classification=0.5581, bbox_regression=0.4991), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=0.9554 (classification=0.5263, bbox_regression=0.4291), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8946, LOSS_CLASSIFICATION=0.4647, LOSS_BBOX_REGRESSION=0.4299, BOXES=3248.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 8 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2652 MiB, RAM pico=5730 MiB, energia GPU=1995 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.10s, RAM pico=5511 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=11.65 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=32, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=29, acertos(IoU 0.1)=24
[RTN] fl/valid > rodada 8: PRECISION=0.8211, RECALL=0.8399, F1=0.8304, AP_TESE=0.7653, AP_VOC=0.8661, AP50=0.4668, F1_IOU50=0.5977, THRESHOLD=0.5000, PREDICTIONS=313.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8304
[RTN] fl/ckpt > sem melhora: AP atual=0.8661, melhor=0.8701 (rodada 7)
[RTN] fl/srv > rodada 8/30 concluida em 46s; loss_treino=0.9487, F1_val=0.8304, AP_VOC_val=0.8661
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.7412 (classification=0.3360, bbox_regression=0.4052), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.7920, LOSS_CLASSIFICATION=0.3787, LOSS_BBOX_REGRESSION=0.4133, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5809 MiB, energia GPU=1317 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=0.8764 (classification=0.4460, bbox_regression=0.4304), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9363, LOSS_CLASSIFICATION=0.5039, LOSS_BBOX_REGRESSION=0.4324, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 9 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2588 MiB, RAM pico=5747 MiB, energia GPU=1277 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=1.0345 (classification=0.6294, bbox_regression=0.4051), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=1.2985 (classification=0.8629, bbox_regression=0.4356), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=1.0588, LOSS_CLASSIFICATION=0.6182, LOSS_BBOX_REGRESSION=0.4406, BOXES=5775.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 9 cliente 2: treino=10.9s (10.8s/epoca), VRAM pico=2639 MiB, RAM pico=5749 MiB, energia GPU=2256 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=1.0973 (classification=0.6796, bbox_regression=0.4177), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=0.6117 (classification=0.3185, bbox_regression=0.2932), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9001, LOSS_CLASSIFICATION=0.5385, LOSS_BBOX_REGRESSION=0.3615, BOXES=752.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 9 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2524 MiB, RAM pico=5716 MiB, energia GPU=1967 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=0.8290 (classification=0.4134, bbox_regression=0.4156), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=0.9683 (classification=0.5440, bbox_regression=0.4243), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=1.0357, LOSS_CLASSIFICATION=0.6303, LOSS_BBOX_REGRESSION=0.4054, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2648 MiB, RAM pico=5747 MiB, energia GPU=1903 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.11s, RAM pico=5551 MiB (+30; modelos em memoria=972 MiB), comunicacao acumulada=13.11 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 9: PRECISION=0.7677, RECALL=0.8856, F1=0.8225, AP_TESE=0.8234, AP_VOC=0.8843, AP50=0.5202, F1_IOU50=0.6161, THRESHOLD=0.5000, PREDICTIONS=353.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8381
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8701 -> 0.8843 na rodada 9; limiar escolhido=0.60
[RTN] fl/srv > rodada 9/30 concluida em 46s; loss_treino=0.9589, F1_val=0.8225, AP_VOC_val=0.8843
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.8834 (classification=0.4594, bbox_regression=0.4240), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7757, LOSS_CLASSIFICATION=0.3744, LOSS_BBOX_REGRESSION=0.4013, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5829 MiB, energia GPU=1390 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=1.0644 (classification=0.6176, bbox_regression=0.4468), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9428, LOSS_CLASSIFICATION=0.5236, LOSS_BBOX_REGRESSION=0.4192, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 10 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2589 MiB, RAM pico=5910 MiB, energia GPU=1318 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=0.8551 (classification=0.4199, bbox_regression=0.4352), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=1.0421 (classification=0.5996, bbox_regression=0.4424), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9524, LOSS_CLASSIFICATION=0.5266, LOSS_BBOX_REGRESSION=0.4259, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 10 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2638 MiB, RAM pico=5785 MiB, energia GPU=2180 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.6780 (classification=0.3239, bbox_regression=0.3542), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.7659 (classification=0.4234, bbox_regression=0.3424), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=1.0552, LOSS_CLASSIFICATION=0.6853, LOSS_BBOX_REGRESSION=0.3700, BOXES=806.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 10 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2520 MiB, RAM pico=5701 MiB, energia GPU=1923 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=1.0722 (classification=0.6520, bbox_regression=0.4202), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.6596 (classification=0.2841, bbox_regression=0.3756), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8474, LOSS_CLASSIFICATION=0.4489, LOSS_BBOX_REGRESSION=0.3985, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2645 MiB, RAM pico=5775 MiB, energia GPU=1865 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.10s, RAM pico=5554 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=14.56 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=30, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 10: PRECISION=0.8000, RECALL=0.8497, F1=0.8241, AP_TESE=0.7972, AP_VOC=0.8878, AP50=0.5643, F1_IOU50=0.6434, THRESHOLD=0.5000, PREDICTIONS=325.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8322
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8843 -> 0.8878 na rodada 10; limiar escolhido=0.55
[RTN] fl/srv > rodada 10/30 concluida em 45s; loss_treino=0.9254, F1_val=0.8241, AP_VOC_val=0.8878
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.6788 (classification=0.2989, bbox_regression=0.3799), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7632, LOSS_CLASSIFICATION=0.3697, LOSS_BBOX_REGRESSION=0.3935, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5821 MiB, energia GPU=1411 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=0.8295 (classification=0.4395, bbox_regression=0.3900), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9068, LOSS_CLASSIFICATION=0.5004, LOSS_BBOX_REGRESSION=0.4064, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 11 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2590 MiB, RAM pico=5817 MiB, energia GPU=1225 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.9579 (classification=0.5260, bbox_regression=0.4319), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=1.4969 (classification=1.0484, bbox_regression=0.4485), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=1.0231, LOSS_CLASSIFICATION=0.6084, LOSS_BBOX_REGRESSION=0.4147, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 11 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2636 MiB, RAM pico=5794 MiB, energia GPU=2169 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.6034 (classification=0.2179, bbox_regression=0.3855), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=0.5905 (classification=0.2349, bbox_regression=0.3556), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8022, LOSS_CLASSIFICATION=0.4496, LOSS_BBOX_REGRESSION=0.3525, BOXES=853.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 11 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2522 MiB, RAM pico=5762 MiB, energia GPU=1929 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=0.9164 (classification=0.5545, bbox_regression=0.3619), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=0.9124 (classification=0.5079, bbox_regression=0.4044), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8754, LOSS_CLASSIFICATION=0.4862, LOSS_BBOX_REGRESSION=0.3892, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2647 MiB, RAM pico=5787 MiB, energia GPU=1920 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.09s, RAM pico=5559 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=16.02 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 11: PRECISION=0.7626, RECALL=0.8922, F1=0.8223, AP_TESE=0.8322, AP_VOC=0.8908, AP50=0.5550, F1_IOU50=0.6416, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8444
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8878 -> 0.8908 na rodada 11; limiar escolhido=0.65
[RTN] fl/srv > rodada 11/30 concluida em 44s; loss_treino=0.8825, F1_val=0.8223, AP_VOC_val=0.8908
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.7277 (classification=0.3728, bbox_regression=0.3549), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7501, LOSS_CLASSIFICATION=0.3637, LOSS_BBOX_REGRESSION=0.3864, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 12 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5782 MiB, energia GPU=1410 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.9184 (classification=0.5298, bbox_regression=0.3886), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9208, LOSS_CLASSIFICATION=0.5236, LOSS_BBOX_REGRESSION=0.3972, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 12 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2593 MiB, RAM pico=5753 MiB, energia GPU=1258 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=0.9596 (classification=0.5289, bbox_regression=0.4307), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=0.8200 (classification=0.4033, bbox_regression=0.4167), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9343, LOSS_CLASSIFICATION=0.5210, LOSS_BBOX_REGRESSION=0.4133, BOXES=5778.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 12 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2640 MiB, RAM pico=5733 MiB, energia GPU=2259 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.5716 (classification=0.2104, bbox_regression=0.3612), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=0.6712 (classification=0.3877, bbox_regression=0.2835), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7661, LOSS_CLASSIFICATION=0.4306, LOSS_BBOX_REGRESSION=0.3355, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2519 MiB
[RTN] tracker > rodada 12 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2519 MiB, RAM pico=5706 MiB, energia GPU=2001 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.8783 (classification=0.5378, bbox_regression=0.3405), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=0.7117 (classification=0.3683, bbox_regression=0.3434), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.8538, LOSS_CLASSIFICATION=0.4768, LOSS_BBOX_REGRESSION=0.3770, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2642 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2642 MiB, RAM pico=5698 MiB, energia GPU=2000 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.10s, RAM pico=5511 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=17.47 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 12: PRECISION=0.7675, RECALL=0.8954, F1=0.8265, AP_TESE=0.8377, AP_VOC=0.8963, AP50=0.5823, F1_IOU50=0.6576, THRESHOLD=0.5000, PREDICTIONS=357.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8481
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8908 -> 0.8963 na rodada 12; limiar escolhido=0.60
[RTN] fl/srv > rodada 12/30 concluida em 47s; loss_treino=0.8467, F1_val=0.8265, AP_VOC_val=0.8963
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.8011 (classification=0.4029, bbox_regression=0.3982), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7461, LOSS_CLASSIFICATION=0.3635, LOSS_BBOX_REGRESSION=0.3827, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 13 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5736 MiB, energia GPU=1406 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=0.7633 (classification=0.3874, bbox_regression=0.3759), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8793, LOSS_CLASSIFICATION=0.4899, LOSS_BBOX_REGRESSION=0.3894, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 13 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5788 MiB, energia GPU=1229 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.9752 (classification=0.5685, bbox_regression=0.4067), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.9517 (classification=0.5361, bbox_regression=0.4156), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=1.0512, LOSS_CLASSIFICATION=0.6467, LOSS_BBOX_REGRESSION=0.4044, BOXES=5847.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 13 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2640 MiB, RAM pico=5753 MiB, energia GPU=2233 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=0.7810 (classification=0.3859, bbox_regression=0.3951), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.9677 (classification=0.6024, bbox_regression=0.3652), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7358, LOSS_CLASSIFICATION=0.3895, LOSS_BBOX_REGRESSION=0.3463, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 13 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2525 MiB, RAM pico=5708 MiB, energia GPU=2086 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.6310 (classification=0.2689, bbox_regression=0.3621), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.7827 (classification=0.3985, bbox_regression=0.3843), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7647, LOSS_CLASSIFICATION=0.3886, LOSS_BBOX_REGRESSION=0.3761, BOXES=3233.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2647 MiB, RAM pico=5720 MiB, energia GPU=1963 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.09s, RAM pico=5563 MiB (+42; modelos em memoria=972 MiB), comunicacao acumulada=18.93 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 13: PRECISION=0.8012, RECALL=0.8954, F1=0.8457, AP_TESE=0.8326, AP_VOC=0.8946, AP50=0.6096, F1_IOU50=0.6914, THRESHOLD=0.5000, PREDICTIONS=342.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8457
[RTN] fl/ckpt > sem melhora: AP atual=0.8946, melhor=0.8963 (rodada 12)
[RTN] fl/srv > rodada 13/30 concluida em 46s; loss_treino=0.8429, F1_val=0.8457, AP_VOC_val=0.8946
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.7343 (classification=0.3744, bbox_regression=0.3598), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7301, LOSS_CLASSIFICATION=0.3526, LOSS_BBOX_REGRESSION=0.3775, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 14 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5829 MiB, energia GPU=1423 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=0.8059 (classification=0.4267, bbox_regression=0.3792), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8840, LOSS_CLASSIFICATION=0.4990, LOSS_BBOX_REGRESSION=0.3849, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2592 MiB
[RTN] tracker > rodada 14 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2592 MiB, RAM pico=5833 MiB, energia GPU=1265 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.9743 (classification=0.5539, bbox_regression=0.4203), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=0.7882 (classification=0.3856, bbox_regression=0.4025), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9103, LOSS_CLASSIFICATION=0.5082, LOSS_BBOX_REGRESSION=0.4022, BOXES=5739.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 14 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2640 MiB, RAM pico=5768 MiB, energia GPU=2239 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=0.6340 (classification=0.3053, bbox_regression=0.3287), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.9136 (classification=0.5524, bbox_regression=0.3612), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7688, LOSS_CLASSIFICATION=0.4246, LOSS_BBOX_REGRESSION=0.3442, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 14 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2522 MiB, RAM pico=5747 MiB, energia GPU=1979 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.7781 (classification=0.3730, bbox_regression=0.4051), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.8326 (classification=0.4215, bbox_regression=0.4111), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8563, LOSS_CLASSIFICATION=0.4847, LOSS_BBOX_REGRESSION=0.3717, BOXES=3240.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2643 MiB, RAM pico=5759 MiB, energia GPU=1984 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.11s, RAM pico=5620 MiB (+54; modelos em memoria=972 MiB), comunicacao acumulada=20.39 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=17, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 14: PRECISION=0.7432, RECALL=0.8987, F1=0.8136, AP_TESE=0.8331, AP_VOC=0.8956, AP50=0.6301, F1_IOU50=0.6746, THRESHOLD=0.5000, PREDICTIONS=370.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8339
[RTN] fl/ckpt > sem melhora: AP atual=0.8956, melhor=0.8963 (rodada 12)
[RTN] fl/srv > rodada 14/30 concluida em 46s; loss_treino=0.8339, F1_val=0.8136, AP_VOC_val=0.8956
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.7509 (classification=0.3758, bbox_regression=0.3751), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7248, LOSS_CLASSIFICATION=0.3520, LOSS_BBOX_REGRESSION=0.3729, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5855 MiB, energia GPU=1414 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.7032 (classification=0.3477, bbox_regression=0.3556), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8459, LOSS_CLASSIFICATION=0.4664, LOSS_BBOX_REGRESSION=0.3795, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 15 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5865 MiB, energia GPU=1264 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=1.0605 (classification=0.6407, bbox_regression=0.4198), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=0.9050 (classification=0.4915, bbox_regression=0.4135), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.9324, LOSS_CLASSIFICATION=0.5342, LOSS_BBOX_REGRESSION=0.3982, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 15 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2635 MiB, RAM pico=5842 MiB, energia GPU=2208 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=0.6004 (classification=0.2577, bbox_regression=0.3428), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.8075 (classification=0.4230, bbox_regression=0.3845), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7068, LOSS_CLASSIFICATION=0.3671, LOSS_BBOX_REGRESSION=0.3397, BOXES=857.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 15 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2524 MiB, RAM pico=5799 MiB, energia GPU=2015 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.8648 (classification=0.4888, bbox_regression=0.3759), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.6765 (classification=0.3213, bbox_regression=0.3552), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7884, LOSS_CLASSIFICATION=0.4281, LOSS_BBOX_REGRESSION=0.3603, BOXES=3218.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2649 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2649 MiB, RAM pico=5834 MiB, energia GPU=1920 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.10s, RAM pico=5619 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=21.84 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 15: PRECISION=0.7816, RECALL=0.8889, F1=0.8318, AP_TESE=0.8260, AP_VOC=0.8878, AP50=0.6272, F1_IOU50=0.6911, THRESHOLD=0.5000, PREDICTIONS=348.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8318
[RTN] fl/ckpt > sem melhora: AP atual=0.8878, melhor=0.8963 (rodada 12)
[RTN] fl/srv > rodada 15/30 concluida em 45s; loss_treino=0.8035, F1_val=0.8318, AP_VOC_val=0.8878
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.6231 (classification=0.2966, bbox_regression=0.3265), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7157, LOSS_CLASSIFICATION=0.3447, LOSS_BBOX_REGRESSION=0.3710, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5842 MiB, energia GPU=1367 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.7750 (classification=0.4069, bbox_regression=0.3681), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8624, LOSS_CLASSIFICATION=0.4875, LOSS_BBOX_REGRESSION=0.3749, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 16 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5831 MiB, energia GPU=1262 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=0.8493 (classification=0.4815, bbox_regression=0.3678), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8955 (classification=0.5090, bbox_regression=0.3864), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8935, LOSS_CLASSIFICATION=0.4988, LOSS_BBOX_REGRESSION=0.3948, BOXES=5754.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 16 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2639 MiB, RAM pico=5795 MiB, energia GPU=2208 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=0.5941 (classification=0.2618, bbox_regression=0.3323), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.6604 (classification=0.3046, bbox_regression=0.3558), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.6898, LOSS_CLASSIFICATION=0.3623, LOSS_BBOX_REGRESSION=0.3275, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 16 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2524 MiB, RAM pico=5774 MiB, energia GPU=1996 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.9988 (classification=0.5967, bbox_regression=0.4021), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.6339 (classification=0.2894, bbox_regression=0.3445), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7490, LOSS_CLASSIFICATION=0.3839, LOSS_BBOX_REGRESSION=0.3651, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2646 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2646 MiB, RAM pico=5769 MiB, energia GPU=1953 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.10s, RAM pico=5608 MiB (+33; modelos em memoria=972 MiB), comunicacao acumulada=23.30 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 16: PRECISION=0.7797, RECALL=0.8791, F1=0.8264, AP_TESE=0.8232, AP_VOC=0.8997, AP50=0.6251, F1_IOU50=0.6790, THRESHOLD=0.5000, PREDICTIONS=345.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8368
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8963 -> 0.8997 na rodada 16; limiar escolhido=0.55
[RTN] fl/srv > rodada 16/30 concluida em 45s; loss_treino=0.7818, F1_val=0.8264, AP_VOC_val=0.8997
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.6418 (classification=0.2941, bbox_regression=0.3476), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7142, LOSS_CLASSIFICATION=0.3458, LOSS_BBOX_REGRESSION=0.3683, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 17 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5838 MiB, energia GPU=1384 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=0.8559 (classification=0.4761, bbox_regression=0.3798), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8514, LOSS_CLASSIFICATION=0.4791, LOSS_BBOX_REGRESSION=0.3724, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 17 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2590 MiB, RAM pico=5838 MiB, energia GPU=1234 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.8627 (classification=0.4835, bbox_regression=0.3792), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=0.7259 (classification=0.3793, bbox_regression=0.3465), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8850, LOSS_CLASSIFICATION=0.4945, LOSS_BBOX_REGRESSION=0.3905, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 17 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5871 MiB, energia GPU=2221 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.4715 (classification=0.1906, bbox_regression=0.2809), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=0.7276 (classification=0.3800, bbox_regression=0.3476), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7048, LOSS_CLASSIFICATION=0.3734, LOSS_BBOX_REGRESSION=0.3314, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 17 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2524 MiB, RAM pico=5780 MiB, energia GPU=1958 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.6577 (classification=0.3243, bbox_regression=0.3334), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.7967 (classification=0.4331, bbox_regression=0.3637), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8127, LOSS_CLASSIFICATION=0.4546, LOSS_BBOX_REGRESSION=0.3581, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 17 cliente 4: treino=9.1s (9.0s/epoca), VRAM pico=2651 MiB, RAM pico=5813 MiB, energia GPU=1931 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.12s, RAM pico=5609 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=24.76 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=32, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=40, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 17: PRECISION=0.8193, RECALL=0.8595, F1=0.8389, AP_TESE=0.8059, AP_VOC=0.8906, AP50=0.6127, F1_IOU50=0.6922, THRESHOLD=0.5000, PREDICTIONS=321.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8423
[RTN] fl/ckpt > sem melhora: AP atual=0.8906, melhor=0.8997 (rodada 16)
[RTN] fl/srv > rodada 17/30 concluida em 44s; loss_treino=0.7957, F1_val=0.8389, AP_VOC_val=0.8906
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.7717 (classification=0.3731, bbox_regression=0.3985), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7172, LOSS_CLASSIFICATION=0.3493, LOSS_BBOX_REGRESSION=0.3679, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 18 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5889 MiB, energia GPU=1392 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=0.8464 (classification=0.4812, bbox_regression=0.3652), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8447, LOSS_CLASSIFICATION=0.4758, LOSS_BBOX_REGRESSION=0.3688, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 18 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5861 MiB, energia GPU=1260 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.8345 (classification=0.4402, bbox_regression=0.3943), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.8771 (classification=0.4604, bbox_regression=0.4167), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8883, LOSS_CLASSIFICATION=0.4953, LOSS_BBOX_REGRESSION=0.3929, BOXES=5826.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 18 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2635 MiB, RAM pico=5842 MiB, energia GPU=2190 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.6731 (classification=0.3441, bbox_regression=0.3290), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.6913 (classification=0.3575, bbox_regression=0.3338), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.6989, LOSS_CLASSIFICATION=0.3622, LOSS_BBOX_REGRESSION=0.3367, BOXES=875.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 18 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5798 MiB, energia GPU=2025 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=6.2119 (classification=5.9475, bbox_regression=0.2644), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.6055 (classification=0.2722, bbox_regression=0.3332), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7868, LOSS_CLASSIFICATION=0.4309, LOSS_BBOX_REGRESSION=0.3559, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2648 MiB, RAM pico=5808 MiB, energia GPU=2004 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.16s, RAM pico=5607 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=26.21 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 18: PRECISION=0.7682, RECALL=0.8987, F1=0.8283, AP_TESE=0.8406, AP_VOC=0.8989, AP50=0.6678, F1_IOU50=0.7018, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8455
[RTN] fl/ckpt > sem melhora: AP atual=0.8989, melhor=0.8997 (rodada 16)
[RTN] fl/srv > rodada 18/30 concluida em 45s; loss_treino=0.7889, F1_val=0.8283, AP_VOC_val=0.8989
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.6596 (classification=0.3101, bbox_regression=0.3495), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7064, LOSS_CLASSIFICATION=0.3409, LOSS_BBOX_REGRESSION=0.3655, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5833 MiB, energia GPU=1396 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=0.9760 (classification=0.5580, bbox_regression=0.4180), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8158, LOSS_CLASSIFICATION=0.4485, LOSS_BBOX_REGRESSION=0.3673, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2594 MiB
[RTN] tracker > rodada 19 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2594 MiB, RAM pico=5790 MiB, energia GPU=1264 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=0.7133 (classification=0.3413, bbox_regression=0.3720), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.9270 (classification=0.5258, bbox_regression=0.4012), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8665, LOSS_CLASSIFICATION=0.4798, LOSS_BBOX_REGRESSION=0.3867, BOXES=5770.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 19 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2639 MiB, RAM pico=5809 MiB, energia GPU=2241 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=1.0751 (classification=0.6770, bbox_regression=0.3981), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.8258 (classification=0.4121, bbox_regression=0.4137), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7410, LOSS_CLASSIFICATION=0.4141, LOSS_BBOX_REGRESSION=0.3269, BOXES=846.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 19 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2524 MiB, RAM pico=5802 MiB, energia GPU=2054 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.6215 (classification=0.2647, bbox_regression=0.3568), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.8465 (classification=0.4823, bbox_regression=0.3643), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7200, LOSS_CLASSIFICATION=0.3667, LOSS_BBOX_REGRESSION=0.3533, BOXES=3197.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 19 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2645 MiB, RAM pico=5794 MiB, energia GPU=1999 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.16s, RAM pico=5611 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=27.67 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 19: PRECISION=0.7548, RECALL=0.8954, F1=0.8191, AP_TESE=0.8346, AP_VOC=0.8947, AP50=0.6570, F1_IOU50=0.6996, THRESHOLD=0.5000, PREDICTIONS=363.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8365
[RTN] fl/ckpt > sem melhora: AP atual=0.8947, melhor=0.8997 (rodada 16)
[RTN] fl/srv > rodada 19/30 concluida em 46s; loss_treino=0.7729, F1_val=0.8191, AP_VOC_val=0.8947
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.6834 (classification=0.3362, bbox_regression=0.3473), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7042, LOSS_CLASSIFICATION=0.3397, LOSS_BBOX_REGRESSION=0.3645, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5821 MiB, energia GPU=1403 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.8618 (classification=0.4883, bbox_regression=0.3735), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8332, LOSS_CLASSIFICATION=0.4684, LOSS_BBOX_REGRESSION=0.3648, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.0s (5.9s/epoca), VRAM pico=2589 MiB, RAM pico=5801 MiB, energia GPU=1239 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.8393 (classification=0.4593, bbox_regression=0.3799), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.8093 (classification=0.4586, bbox_regression=0.3507), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.9239, LOSS_CLASSIFICATION=0.5433, LOSS_BBOX_REGRESSION=0.3806, BOXES=5760.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 20 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2637 MiB, RAM pico=5760 MiB, energia GPU=2187 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.5942 (classification=0.2661, bbox_regression=0.3281), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.6408 (classification=0.2953, bbox_regression=0.3454), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7127, LOSS_CLASSIFICATION=0.3845, LOSS_BBOX_REGRESSION=0.3282, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 20 cliente 3: treino=9.4s (9.4s/epoca), VRAM pico=2522 MiB, RAM pico=5747 MiB, energia GPU=1926 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.6735 (classification=0.3123, bbox_regression=0.3612), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.7018 (classification=0.3452, bbox_regression=0.3566), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7031, LOSS_CLASSIFICATION=0.3526, LOSS_BBOX_REGRESSION=0.3506, BOXES=3236.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2653 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.0s (9.0s/epoca), VRAM pico=2653 MiB, RAM pico=5761 MiB, energia GPU=1891 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.09s, RAM pico=5604 MiB (+32; modelos em memoria=972 MiB), comunicacao acumulada=29.12 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 20: PRECISION=0.7439, RECALL=0.9020, F1=0.8154, AP_TESE=0.8438, AP_VOC=0.9044, AP50=0.6558, F1_IOU50=0.6854, THRESHOLD=0.5000, PREDICTIONS=371.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8389
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8997 -> 0.9044 na rodada 20; limiar escolhido=0.60
[RTN] fl/srv > rodada 20/30 concluida em 44s; loss_treino=0.7789, F1_val=0.8154, AP_VOC_val=0.9044
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.7246 (classification=0.3522, bbox_regression=0.3724), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7014, LOSS_CLASSIFICATION=0.3375, LOSS_BBOX_REGRESSION=0.3640, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5827 MiB, energia GPU=1335 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=0.8412 (classification=0.4748, bbox_regression=0.3663), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8270, LOSS_CLASSIFICATION=0.4618, LOSS_BBOX_REGRESSION=0.3652, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 21 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2588 MiB, RAM pico=5774 MiB, energia GPU=1243 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.7318 (classification=0.3563, bbox_regression=0.3755), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=0.8378 (classification=0.4463, bbox_regression=0.3915), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8404, LOSS_CLASSIFICATION=0.4574, LOSS_BBOX_REGRESSION=0.3830, BOXES=5823.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 21 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2640 MiB, RAM pico=5788 MiB, energia GPU=2275 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.5494 (classification=0.2254, bbox_regression=0.3240), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=0.7727 (classification=0.4077, bbox_regression=0.3649), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8659, LOSS_CLASSIFICATION=0.5479, LOSS_BBOX_REGRESSION=0.3180, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 21 cliente 3: treino=10.1s (10.0s/epoca), VRAM pico=2521 MiB, RAM pico=5782 MiB, energia GPU=2066 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.6490 (classification=0.2874, bbox_regression=0.3616), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=1.9427 (classification=1.6674, bbox_regression=0.2753), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7466, LOSS_CLASSIFICATION=0.4038, LOSS_BBOX_REGRESSION=0.3428, BOXES=3249.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2641 MiB, RAM pico=5819 MiB, energia GPU=1681 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.09s, RAM pico=5609 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=30.58 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 21: PRECISION=0.7589, RECALL=0.9052, F1=0.8256, AP_TESE=0.8419, AP_VOC=0.9014, AP50=0.6616, F1_IOU50=0.7064, THRESHOLD=0.5000, PREDICTIONS=365.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8385
[RTN] fl/ckpt > sem melhora: AP atual=0.9014, melhor=0.9044 (rodada 20)
[RTN] fl/srv > rodada 21/30 concluida em 45s; loss_treino=0.8027, F1_val=0.8256, AP_VOC_val=0.9014
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.7469 (classification=0.3735, bbox_regression=0.3734), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7028, LOSS_CLASSIFICATION=0.3397, LOSS_BBOX_REGRESSION=0.3630, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 22 cliente 0: treino=6.9s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5868 MiB, energia GPU=1107 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.8122 (classification=0.4422, bbox_regression=0.3700), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8255, LOSS_CLASSIFICATION=0.4603, LOSS_BBOX_REGRESSION=0.3652, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2594 MiB
[RTN] tracker > rodada 22 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2594 MiB, RAM pico=5859 MiB, energia GPU=1221 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.9101 (classification=0.5161, bbox_regression=0.3940), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.9283 (classification=0.5209, bbox_regression=0.4074), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8520, LOSS_CLASSIFICATION=0.4695, LOSS_BBOX_REGRESSION=0.3825, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2636 MiB
[RTN] tracker > rodada 22 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2636 MiB, RAM pico=5813 MiB, energia GPU=2225 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.6578 (classification=0.3202, bbox_regression=0.3377), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=0.5179 (classification=0.2099, bbox_regression=0.3080), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7094, LOSS_CLASSIFICATION=0.3951, LOSS_BBOX_REGRESSION=0.3143, BOXES=824.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2528 MiB
[RTN] tracker > rodada 22 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2528 MiB, RAM pico=5800 MiB, energia GPU=2086 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.9005 (classification=0.5040, bbox_regression=0.3965), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=1.2442 (classification=0.9850, bbox_regression=0.2592), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7188, LOSS_CLASSIFICATION=0.3657, LOSS_BBOX_REGRESSION=0.3531, BOXES=3191.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2647 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2647 MiB, RAM pico=5768 MiB, energia GPU=1941 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.09s, RAM pico=5612 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=32.04 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 22: PRECISION=0.7768, RECALL=0.8987, F1=0.8333, AP_TESE=0.8364, AP_VOC=0.9016, AP50=0.6670, F1_IOU50=0.7121, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8433
[RTN] fl/ckpt > sem melhora: AP atual=0.9016, melhor=0.9044 (rodada 20)
[RTN] fl/srv > rodada 22/30 concluida em 45s; loss_treino=0.7623, F1_val=0.8333, AP_VOC_val=0.9016
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.8762 (classification=0.4934, bbox_regression=0.3829), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7003, LOSS_CLASSIFICATION=0.3395, LOSS_BBOX_REGRESSION=0.3608, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2549 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5768 MiB, energia GPU=1377 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.7129 (classification=0.3614, bbox_regression=0.3515), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8056, LOSS_CLASSIFICATION=0.4419, LOSS_BBOX_REGRESSION=0.3637, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 23 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2593 MiB, RAM pico=5742 MiB, energia GPU=1209 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.7569 (classification=0.3860, bbox_regression=0.3710), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.7996 (classification=0.4099, bbox_regression=0.3897), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8612, LOSS_CLASSIFICATION=0.4824, LOSS_BBOX_REGRESSION=0.3788, BOXES=5777.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 23 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2635 MiB, RAM pico=5757 MiB, energia GPU=2203 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.5399 (classification=0.2476, bbox_regression=0.2923), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.6850 (classification=0.3514, bbox_regression=0.3336), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6662, LOSS_CLASSIFICATION=0.3457, LOSS_BBOX_REGRESSION=0.3206, BOXES=832.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 23 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2522 MiB, RAM pico=5728 MiB, energia GPU=2029 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.7205 (classification=0.3815, bbox_regression=0.3390), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.6265 (classification=0.2959, bbox_regression=0.3306), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7188, LOSS_CLASSIFICATION=0.3652, LOSS_BBOX_REGRESSION=0.3535, BOXES=3212.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2652 MiB, RAM pico=5737 MiB, energia GPU=1999 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.12s, RAM pico=5623 MiB (+52; modelos em memoria=972 MiB), comunicacao acumulada=33.49 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 23: PRECISION=0.7709, RECALL=0.9020, F1=0.8313, AP_TESE=0.8435, AP_VOC=0.8989, AP50=0.6527, F1_IOU50=0.7078, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8491
[RTN] fl/ckpt > sem melhora: AP atual=0.8989, melhor=0.9044 (rodada 20)
[RTN] fl/srv > rodada 23/30 concluida em 45s; loss_treino=0.7512, F1_val=0.8313, AP_VOC_val=0.8989
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.5961 (classification=0.2578, bbox_regression=0.3383), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6999, LOSS_CLASSIFICATION=0.3386, LOSS_BBOX_REGRESSION=0.3613, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5875 MiB, energia GPU=1401 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.7560 (classification=0.3954, bbox_regression=0.3606), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8215, LOSS_CLASSIFICATION=0.4568, LOSS_BBOX_REGRESSION=0.3647, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 24 cliente 1: treino=6.0s (5.9s/epoca), VRAM pico=2588 MiB, RAM pico=5848 MiB, energia GPU=1185 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.7816 (classification=0.4006, bbox_regression=0.3810), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=1.2528 (classification=0.8395, bbox_regression=0.4133), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8495, LOSS_CLASSIFICATION=0.4654, LOSS_BBOX_REGRESSION=0.3841, BOXES=5767.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 24 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2636 MiB, RAM pico=5856 MiB, energia GPU=2194 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=0.6937 (classification=0.3229, bbox_regression=0.3708), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.4680 (classification=0.1796, bbox_regression=0.2884), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7093, LOSS_CLASSIFICATION=0.3807, LOSS_BBOX_REGRESSION=0.3286, BOXES=864.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2529 MiB
[RTN] tracker > rodada 24 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2529 MiB, RAM pico=5795 MiB, energia GPU=2085 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.7924 (classification=0.4094, bbox_regression=0.3830), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.8903 (classification=0.4829, bbox_regression=0.4073), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6938, LOSS_CLASSIFICATION=0.3425, LOSS_BBOX_REGRESSION=0.3513, BOXES=3249.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2648 MiB, RAM pico=5804 MiB, energia GPU=1953 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.09s, RAM pico=5629 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=34.95 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 24: PRECISION=0.7426, RECALL=0.9052, F1=0.8159, AP_TESE=0.8381, AP_VOC=0.9016, AP50=0.6675, F1_IOU50=0.6981, THRESHOLD=0.5000, PREDICTIONS=373.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8384
[RTN] fl/ckpt > sem melhora: AP atual=0.9016, melhor=0.9044 (rodada 20)
[RTN] fl/srv > rodada 24/30 concluida em 45s; loss_treino=0.7551, F1_val=0.8159, AP_VOC_val=0.9016
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.6594 (classification=0.3037, bbox_regression=0.3557), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6983, LOSS_CLASSIFICATION=0.3363, LOSS_BBOX_REGRESSION=0.3620, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2550 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2550 MiB, RAM pico=5856 MiB, energia GPU=1367 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.6938 (classification=0.3616, bbox_regression=0.3322), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8333, LOSS_CLASSIFICATION=0.4673, LOSS_BBOX_REGRESSION=0.3660, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2592 MiB
[RTN] tracker > rodada 25 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2592 MiB, RAM pico=5808 MiB, energia GPU=1179 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.6488 (classification=0.3135, bbox_regression=0.3353), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8508 (classification=0.4584, bbox_regression=0.3924), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8428, LOSS_CLASSIFICATION=0.4592, LOSS_BBOX_REGRESSION=0.3836, BOXES=5742.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 25 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2640 MiB, RAM pico=5820 MiB, energia GPU=2220 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.5167 (classification=0.1796, bbox_regression=0.3371), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.6817 (classification=0.3545, bbox_regression=0.3272), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6526, LOSS_CLASSIFICATION=0.3337, LOSS_BBOX_REGRESSION=0.3189, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2529 MiB
[RTN] tracker > rodada 25 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2529 MiB, RAM pico=5782 MiB, energia GPU=2090 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.7601 (classification=0.4050, bbox_regression=0.3551), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.6109 (classification=0.2494, bbox_regression=0.3615), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7706, LOSS_CLASSIFICATION=0.4186, LOSS_BBOX_REGRESSION=0.3520, BOXES=3225.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2652 MiB, RAM pico=5821 MiB, energia GPU=2018 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.10s, RAM pico=5623 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=36.41 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 25: PRECISION=0.7669, RECALL=0.8922, F1=0.8248, AP_TESE=0.8307, AP_VOC=0.8987, AP50=0.6722, F1_IOU50=0.7160, THRESHOLD=0.5000, PREDICTIONS=356.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8369
[RTN] fl/ckpt > sem melhora: AP atual=0.8987, melhor=0.9044 (rodada 20)
[RTN] fl/srv > rodada 25/30 concluida em 46s; loss_treino=0.7584, F1_val=0.8248, AP_VOC_val=0.8987
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.6622 (classification=0.3268, bbox_regression=0.3354), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6985, LOSS_CLASSIFICATION=0.3381, LOSS_BBOX_REGRESSION=0.3603, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2547 MiB
[RTN] tracker > rodada 26 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2547 MiB, RAM pico=5868 MiB, energia GPU=1411 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.7057 (classification=0.3674, bbox_regression=0.3383), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8264, LOSS_CLASSIFICATION=0.4611, LOSS_BBOX_REGRESSION=0.3653, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 26 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2588 MiB, RAM pico=5839 MiB, energia GPU=1141 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.8202 (classification=0.4468, bbox_regression=0.3733), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.8179 (classification=0.4202, bbox_regression=0.3976), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8407, LOSS_CLASSIFICATION=0.4654, LOSS_BBOX_REGRESSION=0.3752, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 26 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2635 MiB, RAM pico=5851 MiB, energia GPU=2229 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.8289 (classification=0.3968, bbox_regression=0.4322), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.5561 (classification=0.2481, bbox_regression=0.3079), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6756, LOSS_CLASSIFICATION=0.3466, LOSS_BBOX_REGRESSION=0.3290, BOXES=869.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 26 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2525 MiB, RAM pico=5837 MiB, energia GPU=2149 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.6733 (classification=0.3355, bbox_regression=0.3379), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.7364 (classification=0.3379, bbox_regression=0.3986), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6706, LOSS_CLASSIFICATION=0.3302, LOSS_BBOX_REGRESSION=0.3404, BOXES=3242.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 26 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2645 MiB, RAM pico=5811 MiB, energia GPU=1981 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.10s, RAM pico=5627 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=37.86 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 26: PRECISION=0.7576, RECALL=0.8987, F1=0.8221, AP_TESE=0.8316, AP_VOC=0.8972, AP50=0.6630, F1_IOU50=0.7055, THRESHOLD=0.5000, PREDICTIONS=363.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8366
[RTN] fl/ckpt > sem melhora: AP atual=0.8972, melhor=0.9044 (rodada 20)
[RTN] fl/srv > rodada 26/30 concluida em 46s; loss_treino=0.7401, F1_val=0.8221, AP_VOC_val=0.8972
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6687 (classification=0.3176, bbox_regression=0.3511), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7022, LOSS_CLASSIFICATION=0.3408, LOSS_BBOX_REGRESSION=0.3614, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5839 MiB, energia GPU=1363 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.7573 (classification=0.4071, bbox_regression=0.3502), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8313, LOSS_CLASSIFICATION=0.4671, LOSS_BBOX_REGRESSION=0.3643, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 27 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2590 MiB, RAM pico=5827 MiB, energia GPU=1167 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.8106 (classification=0.4144, bbox_regression=0.3962), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=1.0840 (classification=0.7469, bbox_regression=0.3371), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8427, LOSS_CLASSIFICATION=0.4627, LOSS_BBOX_REGRESSION=0.3800, BOXES=5757.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 27 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2639 MiB, RAM pico=5816 MiB, energia GPU=2147 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.5806 (classification=0.2712, bbox_regression=0.3094), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.6778 (classification=0.3378, bbox_regression=0.3400), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6761, LOSS_CLASSIFICATION=0.3645, LOSS_BBOX_REGRESSION=0.3116, BOXES=828.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2527 MiB
[RTN] tracker > rodada 27 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2527 MiB, RAM pico=5830 MiB, energia GPU=2035 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.6414 (classification=0.2940, bbox_regression=0.3474), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.6590 (classification=0.3045, bbox_regression=0.3545), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7756, LOSS_CLASSIFICATION=0.4287, LOSS_BBOX_REGRESSION=0.3469, BOXES=3235.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 27 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2645 MiB, RAM pico=5807 MiB, energia GPU=1904 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.09s, RAM pico=5643 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=39.32 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 27: PRECISION=0.7624, RECALL=0.9020, F1=0.8263, AP_TESE=0.8388, AP_VOC=0.8992, AP50=0.6844, F1_IOU50=0.7216, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8341
[RTN] fl/ckpt > sem melhora: AP atual=0.8992, melhor=0.9044 (rodada 20)
[RTN] fl/srv > rodada 27/30 concluida em 44s; loss_treino=0.7654, F1_val=0.8263, AP_VOC_val=0.8992
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.6474 (classification=0.3114, bbox_regression=0.3359), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6955, LOSS_CLASSIFICATION=0.3343, LOSS_BBOX_REGRESSION=0.3612, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5813 MiB, energia GPU=1348 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=1.0293 (classification=0.6440, bbox_regression=0.3853), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8256, LOSS_CLASSIFICATION=0.4609, LOSS_BBOX_REGRESSION=0.3647, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 28 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2589 MiB, RAM pico=5827 MiB, energia GPU=1180 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.8495 (classification=0.4501, bbox_regression=0.3994), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.7861 (classification=0.4147, bbox_regression=0.3714), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8366, LOSS_CLASSIFICATION=0.4533, LOSS_BBOX_REGRESSION=0.3833, BOXES=5799.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 28 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2639 MiB, RAM pico=5778 MiB, energia GPU=2130 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.5793 (classification=0.2588, bbox_regression=0.3204), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.7014 (classification=0.3389, bbox_regression=0.3624), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7436, LOSS_CLASSIFICATION=0.4167, LOSS_BBOX_REGRESSION=0.3269, BOXES=837.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2527 MiB
[RTN] tracker > rodada 28 cliente 3: treino=10.1s (10.0s/epoca), VRAM pico=2527 MiB, RAM pico=5742 MiB, energia GPU=2074 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=4.6771 (classification=4.4524, bbox_regression=0.2247), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.6627 (classification=0.3154, bbox_regression=0.3472), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8031, LOSS_CLASSIFICATION=0.4540, LOSS_BBOX_REGRESSION=0.3491, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2645 MiB, RAM pico=5763 MiB, energia GPU=1920 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.09s, RAM pico=5630 MiB (+35; modelos em memoria=972 MiB), comunicacao acumulada=40.77 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 28: PRECISION=0.7756, RECALL=0.8922, F1=0.8298, AP_TESE=0.8306, AP_VOC=0.8961, AP50=0.6639, F1_IOU50=0.7143, THRESHOLD=0.5000, PREDICTIONS=352.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8397
[RTN] fl/ckpt > sem melhora: AP atual=0.8961, melhor=0.9044 (rodada 20)
[RTN] fl/srv > rodada 28/30 concluida em 45s; loss_treino=0.7842, F1_val=0.8298, AP_VOC_val=0.8961
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.6212 (classification=0.2926, bbox_regression=0.3286), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7092, LOSS_CLASSIFICATION=0.3472, LOSS_BBOX_REGRESSION=0.3620, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 29 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5839 MiB, energia GPU=1326 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=0.7837 (classification=0.4282, bbox_regression=0.3555), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8366, LOSS_CLASSIFICATION=0.4694, LOSS_BBOX_REGRESSION=0.3672, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2594 MiB
[RTN] tracker > rodada 29 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2594 MiB, RAM pico=5783 MiB, energia GPU=1237 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.6957 (classification=0.3456, bbox_regression=0.3501), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.8627 (classification=0.4672, bbox_regression=0.3955), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8361, LOSS_CLASSIFICATION=0.4578, LOSS_BBOX_REGRESSION=0.3783, BOXES=5777.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 29 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2637 MiB, RAM pico=5809 MiB, energia GPU=2069 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=1.1898 (classification=0.9166, bbox_regression=0.2732), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.4777 (classification=0.2628, bbox_regression=0.2149), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7321, LOSS_CLASSIFICATION=0.4090, LOSS_BBOX_REGRESSION=0.3231, BOXES=830.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 29 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2524 MiB, RAM pico=5793 MiB, energia GPU=2026 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.7152 (classification=0.3361, bbox_regression=0.3791), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.5660 (classification=0.2459, bbox_regression=0.3200), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6789, LOSS_CLASSIFICATION=0.3262, LOSS_BBOX_REGRESSION=0.3526, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2649 MiB
[RTN] tracker > rodada 29 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2649 MiB, RAM pico=5786 MiB, energia GPU=1895 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.09s, RAM pico=5631 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=42.23 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 29: PRECISION=0.7822, RECALL=0.8922, F1=0.8336, AP_TESE=0.8311, AP_VOC=0.8995, AP50=0.6531, F1_IOU50=0.7084, THRESHOLD=0.5000, PREDICTIONS=349.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8428
[RTN] fl/ckpt > sem melhora: AP atual=0.8995, melhor=0.9044 (rodada 20)
[RTN] fl/srv > rodada 29/30 concluida em 44s; loss_treino=0.7573, F1_val=0.8336, AP_VOC_val=0.8995
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.6823 (classification=0.3258, bbox_regression=0.3565), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7029, LOSS_CLASSIFICATION=0.3416, LOSS_BBOX_REGRESSION=0.3613, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 30 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5816 MiB, energia GPU=1323 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9240 (classification=0.5321, bbox_regression=0.3918), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8295, LOSS_CLASSIFICATION=0.4621, LOSS_BBOX_REGRESSION=0.3673, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 30 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5790 MiB, energia GPU=1278 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.7537 (classification=0.3761, bbox_regression=0.3776), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.6478 (classification=0.3068, bbox_regression=0.3409), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8476, LOSS_CLASSIFICATION=0.4650, LOSS_BBOX_REGRESSION=0.3827, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 30 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2636 MiB, RAM pico=5811 MiB, energia GPU=2083 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.5092 (classification=0.2214, bbox_regression=0.2878), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.5950 (classification=0.2698, bbox_regression=0.3252), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6407, LOSS_CLASSIFICATION=0.3163, LOSS_BBOX_REGRESSION=0.3243, BOXES=822.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 30 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2522 MiB, RAM pico=5755 MiB, energia GPU=1944 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.7914 (classification=0.4324, bbox_regression=0.3589), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.7271 (classification=0.3495, bbox_regression=0.3776), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6657, LOSS_CLASSIFICATION=0.3171, LOSS_BBOX_REGRESSION=0.3485, BOXES=3242.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2646 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2646 MiB, RAM pico=5750 MiB, energia GPU=1981 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.10s, RAM pico=5635 MiB (+37; modelos em memoria=972 MiB), comunicacao acumulada=43.69 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=52, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 30: PRECISION=0.7639, RECALL=0.8987, F1=0.8258, AP_TESE=0.8368, AP_VOC=0.8992, AP50=0.6744, F1_IOU50=0.7147, THRESHOLD=0.5000, PREDICTIONS=360.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8369
[RTN] fl/ckpt > sem melhora: AP atual=0.8992, melhor=0.9044 (rodada 20)
[RTN] fl/srv > rodada 30/30 concluida em 44s; loss_treino=0.7336, F1_val=0.8258, AP_VOC_val=0.8992
[RTN] OK: treino federado (fednova) | 1356.4s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 20 com limiar 0.60
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=46, acertos(IoU 0.1)=33
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=23, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=35, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=52, acertos(IoU 0.1)=36
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=28, acertos(IoU 0.1)=20
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=28
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=17, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=26, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=57, acertos(IoU 0.1)=40
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 18/40: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=19, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste 19/40: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 20/40: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 21/40: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste 22/40: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 23/40: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste 24/40: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 25/40: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 26/40: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 27/40: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=14, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=29, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=26, acertos(IoU 0.1)=24
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8150, RECALL=0.9186, F1=0.8637, AP_TESE=0.8714, AP_VOC=0.9235, AP50=0.7070, F1_IOU50=0.7458, THRESHOLD=0.5000, PREDICTIONS=692.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.60 (escolhido na validacao): PRECISION=0.8638, RECALL=0.8469, F1=0.8553, AP_TESE=0.8124, AP_VOC=0.9235, AP50=0.7070, F1_IOU50=0.7368, THRESHOLD=0.6000, PREDICTIONS=602.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.086s +- 0.009s, RAM +54 MiB (modelos em memoria=972 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.155s +- 0.006s, RAM +170 MiB (modelos em memoria=1667 MiB)
[RTN] OK: escalabilidade da agregacao | 1.3s
[codecarbon WARNING @ 10:16:45] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.69 GB (download 21.84 + upload 21.84) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.5 s |
[RTN] tracker > | tempo medio por epoca local | 8.4 s |
[RTN] tracker > | pico de VRAM num cliente | 2653 MiB |
[RTN] tracker > | pico de RAM (processo) | 5910 MiB |
[RTN] tracker > | energia da GPU nos clientes | 72.9 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.10 s |
[RTN] tracker > | pico de RAM na agregacao | +187 MiB medidos; 972 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.086, 10: 0.155 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 45: ok em 0.38 h
[RTN] sementes > ===== semente 46 (5/5) =====
[RTN] rtn/run > experimento federado: retinanet-fednova
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fednova-3/input codigo=/nfs/tmp/bernardozschaber/fednova-3/input output=/output/seed_46
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fednova', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_46', 'RETINA_SEED': '46', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=46, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fednova-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 59 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fednova-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fednova-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fednova-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fednova-3/input/Dataset/Annotation.csv (113694 bytes)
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
[RTN] OK: validar e carregar as imagens anotadas | 6.1s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.1s
[RTN] OK: construcao do Dataset | 6.2s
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
[RTN] fl/srv > estrategia=fednova; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.6 MB (362/362 tensores; BatchNorm: 265 tensores, agregados)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.5s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 10:16:57] offline tracker init
[codecarbon WARNING @ 10:16:57] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fednova-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_46/tracker
[RTN] OK: montar servidor e clientes | 2.8s
[RTN] INICIO: treino federado (fednova)
[RTN] fl/srv > INICIO: fednova, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[13, 7, 6, 14]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fednova-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.4827 (classification=1.8458, bbox_regression=0.6370), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.6677, LOSS_CLASSIFICATION=2.0559, LOSS_BBOX_REGRESSION=0.6118, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2545 MiB
[RTN] tracker > rodada 1 cliente 0: treino=7.4s (7.4s/epoca), VRAM pico=2545 MiB, RAM pico=3431 MiB, energia GPU=1468 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[10, 11, 4, 14]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=2.2474 (classification=1.6660, bbox_regression=0.5814), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.8665, LOSS_CLASSIFICATION=2.2699, LOSS_BBOX_REGRESSION=0.5967, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2588 MiB
[RTN] tracker > rodada 1 cliente 1: treino=5.6s (5.6s/epoca), VRAM pico=2588 MiB, RAM pico=3372 MiB, energia GPU=1151 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[50, 23, 32, 3]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.2908 (classification=1.7102, bbox_regression=0.5805), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=2.5525 (classification=1.9399, bbox_regression=0.6126), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=4.2315, LOSS_CLASSIFICATION=3.6532, LOSS_BBOX_REGRESSION=0.5783, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2634 MiB
[RTN] tracker > rodada 1 cliente 2: treino=9.7s (9.7s/epoca), VRAM pico=2634 MiB, RAM pico=3538 MiB, energia GPU=2081 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[1, 6, 1, 5]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=2.7134 (classification=2.1189, bbox_regression=0.5945), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.4234 (classification=1.8428, bbox_regression=0.5806), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.9548, LOSS_CLASSIFICATION=2.3734, LOSS_BBOX_REGRESSION=0.5814, BOXES=853.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2518 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.3s (9.3s/epoca), VRAM pico=2518 MiB, RAM pico=3699 MiB, energia GPU=1966 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[7, 7, 36, 1]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=3.3294 (classification=2.6941, bbox_regression=0.6353), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=2.2981 (classification=1.6844, bbox_regression=0.6137), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=3.1837, LOSS_CLASSIFICATION=2.5753, LOSS_BBOX_REGRESSION=0.6083, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2647 MiB
[RTN] tracker > rodada 1 cliente 4: treino=8.9s (8.9s/epoca), VRAM pico=2647 MiB, RAM pico=3817 MiB, energia GPU=1872 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.09s, RAM pico=3951 MiB (+187; modelos em memoria=972 MiB), comunicacao acumulada=1.46 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=6, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=11, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] fl/valid > rodada 1: PRECISION=0.5410, RECALL=0.1078, F1=0.1798, AP_TESE=0.0647, AP_VOC=0.2666, AP50=0.0267, F1_IOU50=0.0436, THRESHOLD=0.5000, PREDICTIONS=61.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.3000, F1_BEST_THRESHOLD=0.3184
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.2666 na rodada 1; limiar escolhido=0.30
[RTN] fl/srv > rodada 1/30 concluida em 44s; loss_treino=3.2719, F1_val=0.1798, AP_VOC_val=0.2666
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.4236 (classification=0.8239, bbox_regression=0.5997), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.3875, LOSS_CLASSIFICATION=0.7898, LOSS_BBOX_REGRESSION=0.5976, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=4670 MiB, energia GPU=1244 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.5414 (classification=0.9743, bbox_regression=0.5670), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.6747, LOSS_CLASSIFICATION=1.0932, LOSS_BBOX_REGRESSION=0.5815, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 2 cliente 1: treino=6.0s (5.9s/epoca), VRAM pico=2593 MiB, RAM pico=4561 MiB, energia GPU=1240 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.8366 (classification=1.2677, bbox_regression=0.5689), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=1.3941 (classification=0.8335, bbox_regression=0.5605), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.7539, LOSS_CLASSIFICATION=1.1839, LOSS_BBOX_REGRESSION=0.5700, BOXES=5778.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2639 MiB, RAM pico=4721 MiB, energia GPU=2158 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=2.6495 (classification=2.0401, bbox_regression=0.6095), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=2.2094 (classification=1.7613, bbox_regression=0.4481), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.9269, LOSS_CLASSIFICATION=2.3716, LOSS_BBOX_REGRESSION=0.5552, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2519 MiB
[RTN] tracker > rodada 2 cliente 3: treino=9.3s (9.3s/epoca), VRAM pico=2519 MiB, RAM pico=4855 MiB, energia GPU=1976 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=2.1514 (classification=1.5263, bbox_regression=0.6251), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=1.4959 (classification=0.9113, bbox_regression=0.5846), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.2988, LOSS_CLASSIFICATION=1.7174, LOSS_BBOX_REGRESSION=0.5813, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2644 MiB
[RTN] tracker > rodada 2 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2644 MiB, RAM pico=5053 MiB, energia GPU=1991 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.16s, RAM pico=5113 MiB (+189; modelos em memoria=972 MiB), comunicacao acumulada=2.91 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=32, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=22, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=54, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=7, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=24, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=59, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=23, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=29, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=31, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=54, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=34, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=22, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=76, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=15, acertos(IoU 0.1)=10
[RTN] fl/valid > rodada 2: PRECISION=0.3426, RECALL=0.6046, F1=0.4374, AP_TESE=0.3917, AP_VOC=0.5079, AP50=0.1556, F1_IOU50=0.2128, THRESHOLD=0.5000, PREDICTIONS=540.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.7000, F1_BEST_THRESHOLD=0.5174
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.2666 -> 0.5079 na rodada 2; limiar escolhido=0.70
[RTN] fl/srv > rodada 2/30 concluida em 45s; loss_treino=2.0877, F1_val=0.4374, AP_VOC_val=0.5079
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.2450 (classification=0.6713, bbox_regression=0.5738), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1736, LOSS_CLASSIFICATION=0.6065, LOSS_BBOX_REGRESSION=0.5671, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5490 MiB, energia GPU=1308 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.1811 (classification=0.6140, bbox_regression=0.5671), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4469, LOSS_CLASSIFICATION=0.8828, LOSS_BBOX_REGRESSION=0.5642, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2587 MiB
[RTN] tracker > rodada 3 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2587 MiB, RAM pico=5519 MiB, energia GPU=1183 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=1.3795 (classification=0.8239, bbox_regression=0.5555), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.4106 (classification=0.8668, bbox_regression=0.5438), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.8053, LOSS_CLASSIFICATION=1.2625, LOSS_BBOX_REGRESSION=0.5428, BOXES=5847.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2640 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2640 MiB, RAM pico=5520 MiB, energia GPU=2192 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=1.4807 (classification=0.9089, bbox_regression=0.5718), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=2.1686 (classification=1.6231, bbox_regression=0.5455), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.7669, LOSS_CLASSIFICATION=1.2218, LOSS_BBOX_REGRESSION=0.5451, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2524 MiB
[RTN] tracker > rodada 3 cliente 3: treino=9.2s (9.2s/epoca), VRAM pico=2524 MiB, RAM pico=5506 MiB, energia GPU=1955 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
/nfs/tmp/bernardozschaber/fednova-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.2074 (classification=0.6374, bbox_regression=0.5700), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.1761 (classification=0.6192, bbox_regression=0.5568), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.3901, LOSS_CLASSIFICATION=0.8326, LOSS_BBOX_REGRESSION=0.5575, BOXES=3233.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 3 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2645 MiB, RAM pico=5456 MiB, energia GPU=1953 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.16s, RAM pico=5415 MiB (+170; modelos em memoria=972 MiB), comunicacao acumulada=4.37 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=23, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=22, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=15, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=29, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=14, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=22, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=18, acertos(IoU 0.1)=15
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=39, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=11, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=19, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=25, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=36, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=19, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=24, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=54, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=18, acertos(IoU 0.1)=16
[RTN] fl/valid > rodada 3: PRECISION=0.5256, RECALL=0.7386, F1=0.6141, AP_TESE=0.5944, AP_VOC=0.7053, AP50=0.2790, F1_IOU50=0.3451, THRESHOLD=0.5000, PREDICTIONS=430.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.6371
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.5079 -> 0.7053 na rodada 3; limiar escolhido=0.60
[RTN] fl/srv > rodada 3/30 concluida em 45s; loss_treino=1.5592, F1_val=0.6141, AP_VOC_val=0.7053
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=1.0734 (classification=0.5534, bbox_regression=0.5200), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0185, LOSS_CLASSIFICATION=0.4878, LOSS_BBOX_REGRESSION=0.5307, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2547 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.3s (6.3s/epoca), VRAM pico=2547 MiB, RAM pico=5803 MiB, energia GPU=1248 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.0973 (classification=0.5525, bbox_regression=0.5448), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2913, LOSS_CLASSIFICATION=0.7473, LOSS_BBOX_REGRESSION=0.5440, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2591 MiB
[RTN] tracker > rodada 4 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2591 MiB, RAM pico=5748 MiB, energia GPU=1260 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.1757 (classification=0.6353, bbox_regression=0.5404), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.3749 (classification=0.8469, bbox_regression=0.5279), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.3021, LOSS_CLASSIFICATION=0.7765, LOSS_BBOX_REGRESSION=0.5256, BOXES=5739.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2644 MiB
[RTN] tracker > rodada 4 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2644 MiB, RAM pico=5773 MiB, energia GPU=2187 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=1.3712 (classification=0.8312, bbox_regression=0.5400), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=1.1766 (classification=0.6777, bbox_regression=0.4988), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.4313, LOSS_CLASSIFICATION=0.9178, LOSS_BBOX_REGRESSION=0.5135, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2521 MiB
[RTN] tracker > rodada 4 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2521 MiB, RAM pico=5737 MiB, energia GPU=2094 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.1487 (classification=0.5698, bbox_regression=0.5788), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=1.2560 (classification=0.7380, bbox_regression=0.5180), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2796, LOSS_CLASSIFICATION=0.7519, LOSS_BBOX_REGRESSION=0.5277, BOXES=3240.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2638 MiB, RAM pico=5761 MiB, energia GPU=1966 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.09s, RAM pico=5415 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=5.82 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=14, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=30, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=22, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=9, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=22, acertos(IoU 0.1)=16
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=34, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=19, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=21, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=34, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=13, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=44, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=20, acertos(IoU 0.1)=17
[RTN] fl/valid > rodada 4: PRECISION=0.5969, RECALL=0.7451, F1=0.6628, AP_TESE=0.6340, AP_VOC=0.7521, AP50=0.2982, F1_IOU50=0.4128, THRESHOLD=0.5000, PREDICTIONS=382.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.6895
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7053 -> 0.7521 na rodada 4; limiar escolhido=0.65
[RTN] fl/srv > rodada 4/30 concluida em 46s; loss_treino=1.2835, F1_val=0.6628, AP_VOC_val=0.7521
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=0.9269 (classification=0.4329, bbox_regression=0.4940), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9588, LOSS_CLASSIFICATION=0.4526, LOSS_BBOX_REGRESSION=0.5063, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2546 MiB
[RTN] tracker > rodada 5 cliente 0: treino=6.5s (6.4s/epoca), VRAM pico=2546 MiB, RAM pico=5825 MiB, energia GPU=1294 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=0.9971 (classification=0.4933, bbox_regression=0.5038), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1884, LOSS_CLASSIFICATION=0.6670, LOSS_BBOX_REGRESSION=0.5214, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2592 MiB
[RTN] tracker > rodada 5 cliente 1: treino=6.2s (6.1s/epoca), VRAM pico=2592 MiB, RAM pico=5801 MiB, energia GPU=1270 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.2095 (classification=0.7065, bbox_regression=0.5030), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.1244 (classification=0.6165, bbox_regression=0.5078), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.2106, LOSS_CLASSIFICATION=0.7039, LOSS_BBOX_REGRESSION=0.5067, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2632 MiB
[RTN] tracker > rodada 5 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2632 MiB, RAM pico=5789 MiB, energia GPU=2156 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=0.8713 (classification=0.3757, bbox_regression=0.4956), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=1.0674 (classification=0.5543, bbox_regression=0.5131), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1139, LOSS_CLASSIFICATION=0.6246, LOSS_BBOX_REGRESSION=0.4894, BOXES=857.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 5 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2521 MiB, RAM pico=5794 MiB, energia GPU=2061 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=1.1356 (classification=0.6125, bbox_regression=0.5231), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=1.0167 (classification=0.5080, bbox_regression=0.5087), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.2562, LOSS_CLASSIFICATION=0.7586, LOSS_BBOX_REGRESSION=0.4976, BOXES=3218.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 5 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2647 MiB, RAM pico=5807 MiB, energia GPU=1956 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.11s, RAM pico=5410 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=7.28 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=24, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=31, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=36, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=36, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=28, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=48, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=26, acertos(IoU 0.1)=23
[RTN] fl/valid > rodada 5: PRECISION=0.6811, RECALL=0.8235, F1=0.7456, AP_TESE=0.7357, AP_VOC=0.8220, AP50=0.3660, F1_IOU50=0.4763, THRESHOLD=0.5000, PREDICTIONS=370.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.7770
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7521 -> 0.8220 na rodada 5; limiar escolhido=0.60
[RTN] fl/srv > rodada 5/30 concluida em 46s; loss_treino=1.1568, F1_val=0.7456, AP_VOC_val=0.8220
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=1.0006 (classification=0.5348, bbox_regression=0.4658), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9041, LOSS_CLASSIFICATION=0.4243, LOSS_BBOX_REGRESSION=0.4798, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2551 MiB
[RTN] tracker > rodada 6 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2551 MiB, RAM pico=5740 MiB, energia GPU=1331 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=1.1227 (classification=0.6328, bbox_regression=0.4899), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1974, LOSS_CLASSIFICATION=0.6951, LOSS_BBOX_REGRESSION=0.5023, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 6 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5775 MiB, energia GPU=1226 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=1.0975 (classification=0.6125, bbox_regression=0.4850), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.0274 (classification=0.5349, bbox_regression=0.4925), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1036, LOSS_CLASSIFICATION=0.6129, LOSS_BBOX_REGRESSION=0.4908, BOXES=5754.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2639 MiB, RAM pico=5734 MiB, energia GPU=2171 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=0.9960 (classification=0.5199, bbox_regression=0.4761), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=0.9089 (classification=0.4284, bbox_regression=0.4805), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9968, LOSS_CLASSIFICATION=0.5500, LOSS_BBOX_REGRESSION=0.4468, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 6 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2521 MiB, RAM pico=5669 MiB, energia GPU=2057 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=1.3802 (classification=0.8850, bbox_regression=0.4953), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=0.8031 (classification=0.3514, bbox_regression=0.4516), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1359, LOSS_CLASSIFICATION=0.6551, LOSS_BBOX_REGRESSION=0.4808, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2647 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2647 MiB, RAM pico=5765 MiB, energia GPU=1957 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.10s, RAM pico=5358 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=8.74 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=23, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=30, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 6: PRECISION=0.7201, RECALL=0.8660, F1=0.7864, AP_TESE=0.7792, AP_VOC=0.8569, AP50=0.4085, F1_IOU50=0.5163, THRESHOLD=0.5000, PREDICTIONS=368.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8000
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8220 -> 0.8569 na rodada 6; limiar escolhido=0.60
[RTN] fl/srv > rodada 6/30 concluida em 46s; loss_treino=1.0681, F1_val=0.7864, AP_VOC_val=0.8569
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.7827 (classification=0.3423, bbox_regression=0.4403), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8429, LOSS_CLASSIFICATION=0.3882, LOSS_BBOX_REGRESSION=0.4547, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2546 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2546 MiB, RAM pico=5771 MiB, energia GPU=1337 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=1.1036 (classification=0.6139, bbox_regression=0.4896), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.1028, LOSS_CLASSIFICATION=0.6226, LOSS_BBOX_REGRESSION=0.4802, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2592 MiB
[RTN] tracker > rodada 7 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2592 MiB, RAM pico=5772 MiB, energia GPU=1208 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=1.0430 (classification=0.5787, bbox_regression=0.4643), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=0.8853 (classification=0.4487, bbox_regression=0.4366), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0679, LOSS_CLASSIFICATION=0.6008, LOSS_BBOX_REGRESSION=0.4671, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2639 MiB
[RTN] tracker > rodada 7 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2639 MiB, RAM pico=5753 MiB, energia GPU=2121 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=0.6681 (classification=0.2501, bbox_regression=0.4180), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=0.8197 (classification=0.3978, bbox_regression=0.4219), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9062, LOSS_CLASSIFICATION=0.4862, LOSS_BBOX_REGRESSION=0.4199, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 7 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2521 MiB, RAM pico=5724 MiB, energia GPU=2007 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=0.9228 (classification=0.4934, bbox_regression=0.4294), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=0.9122 (classification=0.4822, bbox_regression=0.4300), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9758, LOSS_CLASSIFICATION=0.5311, LOSS_BBOX_REGRESSION=0.4446, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2649 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2649 MiB, RAM pico=5703 MiB, energia GPU=1938 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.09s, RAM pico=5363 MiB (+5; modelos em memoria=972 MiB), comunicacao acumulada=10.19 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=23, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=26
[RTN] fl/valid > rodada 7: PRECISION=0.7444, RECALL=0.8758, F1=0.8048, AP_TESE=0.7902, AP_VOC=0.8591, AP50=0.4620, F1_IOU50=0.5646, THRESHOLD=0.5000, PREDICTIONS=360.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8153
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8569 -> 0.8591 na rodada 7; limiar escolhido=0.60
[RTN] fl/srv > rodada 7/30 concluida em 44s; loss_treino=0.9797, F1_val=0.8048, AP_VOC_val=0.8591
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.8578 (classification=0.3967, bbox_regression=0.4612), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8220, LOSS_CLASSIFICATION=0.3915, LOSS_BBOX_REGRESSION=0.4305, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2550 MiB
[RTN] tracker > rodada 8 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2550 MiB, RAM pico=5815 MiB, energia GPU=1360 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=1.0826 (classification=0.6345, bbox_regression=0.4481), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0286, LOSS_CLASSIFICATION=0.5743, LOSS_BBOX_REGRESSION=0.4543, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2591 MiB
[RTN] tracker > rodada 8 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2591 MiB, RAM pico=5747 MiB, energia GPU=1194 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=0.9717 (classification=0.5106, bbox_regression=0.4611), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=1.1926 (classification=0.7307, bbox_regression=0.4619), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0003, LOSS_CLASSIFICATION=0.5464, LOSS_BBOX_REGRESSION=0.4539, BOXES=5826.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 8 cliente 2: treino=10.4s (10.3s/epoca), VRAM pico=2635 MiB, RAM pico=5775 MiB, energia GPU=2168 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=0.7933 (classification=0.3931, bbox_regression=0.4002), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.9281 (classification=0.5145, bbox_regression=0.4135), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8724, LOSS_CLASSIFICATION=0.4698, LOSS_BBOX_REGRESSION=0.4026, BOXES=875.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 8 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5678 MiB, energia GPU=2085 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=4.9921 (classification=4.6869, bbox_regression=0.3052), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=0.8217 (classification=0.4375, bbox_regression=0.3842), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9055, LOSS_CLASSIFICATION=0.4814, LOSS_BBOX_REGRESSION=0.4241, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2648 MiB
[RTN] tracker > rodada 8 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2648 MiB, RAM pico=5792 MiB, energia GPU=1975 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.09s, RAM pico=5358 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=11.65 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 8: PRECISION=0.7446, RECALL=0.8954, F1=0.8131, AP_TESE=0.8002, AP_VOC=0.8624, AP50=0.4981, F1_IOU50=0.5905, THRESHOLD=0.5000, PREDICTIONS=368.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8151
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8591 -> 0.8624 na rodada 8; limiar escolhido=0.60
[RTN] fl/srv > rodada 8/30 concluida em 45s; loss_treino=0.9257, F1_val=0.8131, AP_VOC_val=0.8624
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.7508 (classification=0.3536, bbox_regression=0.3972), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.7924, LOSS_CLASSIFICATION=0.3798, LOSS_BBOX_REGRESSION=0.4127, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2545 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2545 MiB, RAM pico=5777 MiB, energia GPU=1344 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=1.1955 (classification=0.7188, bbox_regression=0.4766), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9598, LOSS_CLASSIFICATION=0.5248, LOSS_BBOX_REGRESSION=0.4349, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2594 MiB
[RTN] tracker > rodada 9 cliente 1: treino=6.2s (6.1s/epoca), VRAM pico=2594 MiB, RAM pico=5777 MiB, energia GPU=1197 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=0.8056 (classification=0.3742, bbox_regression=0.4315), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=1.1192 (classification=0.6686, bbox_regression=0.4506), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9923, LOSS_CLASSIFICATION=0.5555, LOSS_BBOX_REGRESSION=0.4368, BOXES=5770.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 9 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2638 MiB, RAM pico=5749 MiB, energia GPU=2199 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=1.1464 (classification=0.6964, bbox_regression=0.4500), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=0.9921 (classification=0.5463, bbox_regression=0.4458), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8694, LOSS_CLASSIFICATION=0.4915, LOSS_BBOX_REGRESSION=0.3780, BOXES=846.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 9 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2521 MiB, RAM pico=5841 MiB, energia GPU=2111 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=0.7714 (classification=0.3671, bbox_regression=0.4043), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=1.0367 (classification=0.6237, bbox_regression=0.4130), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8826, LOSS_CLASSIFICATION=0.4736, LOSS_BBOX_REGRESSION=0.4090, BOXES=3197.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2643 MiB, RAM pico=5747 MiB, energia GPU=1977 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.10s, RAM pico=5377 MiB (+18; modelos em memoria=972 MiB), comunicacao acumulada=13.11 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=33, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 9: PRECISION=0.7946, RECALL=0.8595, F1=0.8257, AP_TESE=0.7844, AP_VOC=0.8721, AP50=0.5174, F1_IOU50=0.6248, THRESHOLD=0.5000, PREDICTIONS=331.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8278
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8624 -> 0.8721 na rodada 9; limiar escolhido=0.55
[RTN] fl/srv > rodada 9/30 concluida em 46s; loss_treino=0.9040, F1_val=0.8257, AP_VOC_val=0.8721
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.7574 (classification=0.3701, bbox_regression=0.3874), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7899, LOSS_CLASSIFICATION=0.3888, LOSS_BBOX_REGRESSION=0.4011, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2549 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5814 MiB, energia GPU=1316 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=0.9738 (classification=0.5506, bbox_regression=0.4232), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9442, LOSS_CLASSIFICATION=0.5263, LOSS_BBOX_REGRESSION=0.4179, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2590 MiB
[RTN] tracker > rodada 10 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2590 MiB, RAM pico=5791 MiB, energia GPU=1189 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=0.9137 (classification=0.4789, bbox_regression=0.4349), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=0.8744 (classification=0.4880, bbox_regression=0.3864), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=1.1115, LOSS_CLASSIFICATION=0.6893, LOSS_BBOX_REGRESSION=0.4222, BOXES=5760.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 10 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2636 MiB, RAM pico=5791 MiB, energia GPU=2121 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.7265 (classification=0.3388, bbox_regression=0.3877), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.7819 (classification=0.3973, bbox_regression=0.3845), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8361, LOSS_CLASSIFICATION=0.4707, LOSS_BBOX_REGRESSION=0.3654, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2519 MiB
[RTN] tracker > rodada 10 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2519 MiB, RAM pico=5711 MiB, energia GPU=2040 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=0.9571 (classification=0.5388, bbox_regression=0.4182), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.7840 (classification=0.3989, bbox_regression=0.3852), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8038, LOSS_CLASSIFICATION=0.4114, LOSS_BBOX_REGRESSION=0.3924, BOXES=3236.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2653 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2653 MiB, RAM pico=5723 MiB, energia GPU=1980 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.09s, RAM pico=5375 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=14.56 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 10: PRECISION=0.7446, RECALL=0.8954, F1=0.8131, AP_TESE=0.8111, AP_VOC=0.8723, AP50=0.5449, F1_IOU50=0.6350, THRESHOLD=0.5000, PREDICTIONS=368.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8473
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8721 -> 0.8723 na rodada 10; limiar escolhido=0.60
[RTN] fl/srv > rodada 10/30 concluida em 45s; loss_treino=0.9060, F1_val=0.8131, AP_VOC_val=0.8723
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.7568 (classification=0.3654, bbox_regression=0.3914), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7558, LOSS_CLASSIFICATION=0.3648, LOSS_BBOX_REGRESSION=0.3910, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2547 MiB, RAM pico=5803 MiB, energia GPU=1332 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=1.0460 (classification=0.6438, bbox_regression=0.4022), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9305, LOSS_CLASSIFICATION=0.5234, LOSS_BBOX_REGRESSION=0.4071, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2589 MiB
[RTN] tracker > rodada 11 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2589 MiB, RAM pico=5760 MiB, energia GPU=1232 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.7799 (classification=0.3795, bbox_regression=0.4004), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=0.9630 (classification=0.5442, bbox_regression=0.4188), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9408, LOSS_CLASSIFICATION=0.5227, LOSS_BBOX_REGRESSION=0.4181, BOXES=5823.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2637 MiB
[RTN] tracker > rodada 11 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2637 MiB, RAM pico=5782 MiB, energia GPU=2087 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.6139 (classification=0.2518, bbox_regression=0.3621), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=0.8769 (classification=0.4783, bbox_regression=0.3986), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=1.0293, LOSS_CLASSIFICATION=0.6802, LOSS_BBOX_REGRESSION=0.3490, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2521 MiB
[RTN] tracker > rodada 11 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2521 MiB, RAM pico=5782 MiB, energia GPU=2002 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=0.7236 (classification=0.3336, bbox_regression=0.3900), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=2.9385 (classification=2.6452, bbox_regression=0.2933), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8553, LOSS_CLASSIFICATION=0.4776, LOSS_BBOX_REGRESSION=0.3778, BOXES=3249.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2640 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2640 MiB, RAM pico=5769 MiB, energia GPU=1904 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.09s, RAM pico=5377 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=16.02 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 11: PRECISION=0.7639, RECALL=0.8987, F1=0.8258, AP_TESE=0.8276, AP_VOC=0.8830, AP50=0.5543, F1_IOU50=0.6547, THRESHOLD=0.5000, PREDICTIONS=360.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8414
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8723 -> 0.8830 na rodada 11; limiar escolhido=0.55
[RTN] fl/srv > rodada 11/30 concluida em 44s; loss_treino=0.9134, F1_val=0.8258, AP_VOC_val=0.8830
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.8525 (classification=0.4552, bbox_regression=0.3973), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7507, LOSS_CLASSIFICATION=0.3652, LOSS_BBOX_REGRESSION=0.3855, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2550 MiB
[RTN] tracker > rodada 12 cliente 0: treino=6.5s (6.4s/epoca), VRAM pico=2550 MiB, RAM pico=5817 MiB, energia GPU=1349 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.8531 (classification=0.4566, bbox_regression=0.3965), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9151, LOSS_CLASSIFICATION=0.5163, LOSS_BBOX_REGRESSION=0.3989, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2589 MiB
[RTN] tracker > rodada 12 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5803 MiB, energia GPU=1255 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=1.0098 (classification=0.5772, bbox_regression=0.4326), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=1.0685 (classification=0.6331, bbox_regression=0.4353), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9414, LOSS_CLASSIFICATION=0.5296, LOSS_BBOX_REGRESSION=0.4118, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 12 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2638 MiB, RAM pico=5798 MiB, energia GPU=2106 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.7696 (classification=0.3957, bbox_regression=0.3740), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=0.5917 (classification=0.2652, bbox_regression=0.3264), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7513, LOSS_CLASSIFICATION=0.4141, LOSS_BBOX_REGRESSION=0.3372, BOXES=824.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 12 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2525 MiB, RAM pico=5774 MiB, energia GPU=2016 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.9519 (classification=0.5457, bbox_regression=0.4062), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=3.0033 (classification=2.7237, bbox_regression=0.2796), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.8634, LOSS_CLASSIFICATION=0.4808, LOSS_BBOX_REGRESSION=0.3826, BOXES=3191.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2648 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2648 MiB, RAM pico=5705 MiB, energia GPU=1966 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.09s, RAM pico=5378 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=17.47 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=45, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=54, acertos(IoU 0.1)=35
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=40, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 12: PRECISION=0.7414, RECALL=0.9183, F1=0.8204, AP_TESE=0.8471, AP_VOC=0.8907, AP50=0.5748, F1_IOU50=0.6569, THRESHOLD=0.5000, PREDICTIONS=379.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8404
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8830 -> 0.8907 na rodada 12; limiar escolhido=0.60
[RTN] fl/srv > rodada 12/30 concluida em 45s; loss_treino=0.8465, F1_val=0.8204, AP_VOC_val=0.8907
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.9108 (classification=0.5115, bbox_regression=0.3993), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7440, LOSS_CLASSIFICATION=0.3651, LOSS_BBOX_REGRESSION=0.3789, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2545 MiB
[RTN] tracker > rodada 13 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2545 MiB, RAM pico=5787 MiB, energia GPU=1392 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=0.7927 (classification=0.4139, bbox_regression=0.3787), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8925, LOSS_CLASSIFICATION=0.5030, LOSS_BBOX_REGRESSION=0.3895, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2593 MiB
[RTN] tracker > rodada 13 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5787 MiB, energia GPU=1223 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.7709 (classification=0.3806, bbox_regression=0.3903), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.8291 (classification=0.4276, bbox_regression=0.4015), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9174, LOSS_CLASSIFICATION=0.5148, LOSS_BBOX_REGRESSION=0.4026, BOXES=5777.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2633 MiB
[RTN] tracker > rodada 13 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2633 MiB, RAM pico=5769 MiB, energia GPU=2165 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=0.6282 (classification=0.2914, bbox_regression=0.3369), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.7248 (classification=0.3690, bbox_regression=0.3558), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7336, LOSS_CLASSIFICATION=0.3922, LOSS_BBOX_REGRESSION=0.3414, BOXES=832.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 13 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2521 MiB, RAM pico=5762 MiB, energia GPU=2045 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.7437 (classification=0.3849, bbox_regression=0.3588), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.6497 (classification=0.3043, bbox_regression=0.3454), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8422, LOSS_CLASSIFICATION=0.4661, LOSS_BBOX_REGRESSION=0.3760, BOXES=3212.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2649 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2649 MiB, RAM pico=5783 MiB, energia GPU=1950 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.10s, RAM pico=5397 MiB (+16; modelos em memoria=972 MiB), comunicacao acumulada=18.93 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 13: PRECISION=0.7816, RECALL=0.8889, F1=0.8318, AP_TESE=0.8195, AP_VOC=0.8853, AP50=0.5768, F1_IOU50=0.6667, THRESHOLD=0.5000, PREDICTIONS=348.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8349
[RTN] fl/ckpt > sem melhora: AP atual=0.8853, melhor=0.8907 (rodada 12)
[RTN] fl/srv > rodada 13/30 concluida em 45s; loss_treino=0.8274, F1_val=0.8318, AP_VOC_val=0.8853
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.6651 (classification=0.3035, bbox_regression=0.3616), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7342, LOSS_CLASSIFICATION=0.3585, LOSS_BBOX_REGRESSION=0.3757, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2551 MiB
[RTN] tracker > rodada 14 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2551 MiB, RAM pico=5816 MiB, energia GPU=1380 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=0.7915 (classification=0.4138, bbox_regression=0.3777), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8813, LOSS_CLASSIFICATION=0.4966, LOSS_BBOX_REGRESSION=0.3846, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2590 MiB
[RTN] tracker > rodada 14 cliente 1: treino=5.9s (5.8s/epoca), VRAM pico=2590 MiB, RAM pico=5811 MiB, energia GPU=1225 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.8573 (classification=0.4512, bbox_regression=0.4061), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=1.2263 (classification=0.8085, bbox_regression=0.4178), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8988, LOSS_CLASSIFICATION=0.4958, LOSS_BBOX_REGRESSION=0.4030, BOXES=5767.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2633 MiB
[RTN] tracker > rodada 14 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2633 MiB, RAM pico=5818 MiB, energia GPU=2131 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=0.8209 (classification=0.4252, bbox_regression=0.3958), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.5507 (classification=0.2457, bbox_regression=0.3050), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7840, LOSS_CLASSIFICATION=0.4385, LOSS_BBOX_REGRESSION=0.3455, BOXES=864.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2526 MiB
[RTN] tracker > rodada 14 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2526 MiB, RAM pico=5759 MiB, energia GPU=1986 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.8180 (classification=0.4232, bbox_regression=0.3948), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.9056 (classification=0.4861, bbox_regression=0.4195), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7497, LOSS_CLASSIFICATION=0.3789, LOSS_BBOX_REGRESSION=0.3708, BOXES=3249.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2649 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2649 MiB, RAM pico=5775 MiB, energia GPU=1948 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.10s, RAM pico=5396 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=20.39 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 14: PRECISION=0.7520, RECALL=0.9118, F1=0.8242, AP_TESE=0.8303, AP_VOC=0.8907, AP50=0.6303, F1_IOU50=0.6942, THRESHOLD=0.5000, PREDICTIONS=371.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8299
[RTN] fl/ckpt > sem melhora: AP atual=0.8907, melhor=0.8907 (rodada 12)
[RTN] fl/srv > rodada 14/30 concluida em 44s; loss_treino=0.8110, F1_val=0.8242, AP_VOC_val=0.8907
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.6795 (classification=0.3084, bbox_regression=0.3711), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7170, LOSS_CLASSIFICATION=0.3431, LOSS_BBOX_REGRESSION=0.3739, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2548 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5757 MiB, energia GPU=1318 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.7434 (classification=0.3940, bbox_regression=0.3495), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8734, LOSS_CLASSIFICATION=0.4921, LOSS_BBOX_REGRESSION=0.3813, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2593 MiB
[RTN] tracker > rodada 15 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2593 MiB, RAM pico=5732 MiB, energia GPU=1203 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=0.7045 (classification=0.3565, bbox_regression=0.3480), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=0.9215 (classification=0.5187, bbox_regression=0.4029), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8912, LOSS_CLASSIFICATION=0.4923, LOSS_BBOX_REGRESSION=0.3989, BOXES=5742.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2637 MiB
[RTN] tracker > rodada 15 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2637 MiB, RAM pico=5757 MiB, energia GPU=2194 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=0.5608 (classification=0.2024, bbox_regression=0.3584), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.7785 (classification=0.4190, bbox_regression=0.3595), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7197, LOSS_CLASSIFICATION=0.3883, LOSS_BBOX_REGRESSION=0.3313, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2529 MiB
[RTN] tracker > rodada 15 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2529 MiB, RAM pico=5710 MiB, energia GPU=2003 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.7498 (classification=0.3812, bbox_regression=0.3686), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.7130 (classification=0.3376, bbox_regression=0.3753), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8287, LOSS_CLASSIFICATION=0.4616, LOSS_BBOX_REGRESSION=0.3671, BOXES=3225.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2650 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2650 MiB, RAM pico=5741 MiB, energia GPU=1984 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.10s, RAM pico=5356 MiB (+19; modelos em memoria=972 MiB), comunicacao acumulada=21.84 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 15: PRECISION=0.7652, RECALL=0.9052, F1=0.8293, AP_TESE=0.8203, AP_VOC=0.8829, AP50=0.6151, F1_IOU50=0.6916, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8349
[RTN] fl/ckpt > sem melhora: AP atual=0.8829, melhor=0.8907 (rodada 12)
[RTN] fl/srv > rodada 15/30 concluida em 45s; loss_treino=0.8078, F1_val=0.8293, AP_VOC_val=0.8829
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.6615 (classification=0.3188, bbox_regression=0.3428), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7099, LOSS_CLASSIFICATION=0.3413, LOSS_BBOX_REGRESSION=0.3686, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2545 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2545 MiB, RAM pico=5806 MiB, energia GPU=1320 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.7947 (classification=0.4586, bbox_regression=0.3360), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8740, LOSS_CLASSIFICATION=0.4984, LOSS_BBOX_REGRESSION=0.3756, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2586 MiB
[RTN] tracker > rodada 16 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2586 MiB, RAM pico=5773 MiB, energia GPU=1254 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=0.8253 (classification=0.4497, bbox_regression=0.3756), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8249 (classification=0.4165, bbox_regression=0.4084), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8831, LOSS_CLASSIFICATION=0.4964, LOSS_BBOX_REGRESSION=0.3866, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2635 MiB
[RTN] tracker > rodada 16 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2635 MiB, RAM pico=5765 MiB, energia GPU=2207 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=0.9415 (classification=0.4865, bbox_regression=0.4550), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.6455 (classification=0.3269, bbox_regression=0.3186), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7267, LOSS_CLASSIFICATION=0.3850, LOSS_BBOX_REGRESSION=0.3417, BOXES=869.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 16 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2521 MiB, RAM pico=5758 MiB, energia GPU=1964 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.6904 (classification=0.3513, bbox_regression=0.3391), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.7342 (classification=0.3343, bbox_regression=0.3999), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7068, LOSS_CLASSIFICATION=0.3542, LOSS_BBOX_REGRESSION=0.3526, BOXES=3242.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2642 MiB, RAM pico=5756 MiB, energia GPU=1998 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.10s, RAM pico=5372 MiB (+14; modelos em memoria=972 MiB), comunicacao acumulada=23.30 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 16: PRECISION=0.7725, RECALL=0.8987, F1=0.8308, AP_TESE=0.8236, AP_VOC=0.8910, AP50=0.6341, F1_IOU50=0.6888, THRESHOLD=0.5000, PREDICTIONS=356.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8418
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8907 -> 0.8910 na rodada 16; limiar escolhido=0.55
[RTN] fl/srv > rodada 16/30 concluida em 46s; loss_treino=0.7792, F1_val=0.8308, AP_VOC_val=0.8910
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.6793 (classification=0.3167, bbox_regression=0.3627), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7135, LOSS_CLASSIFICATION=0.3461, LOSS_BBOX_REGRESSION=0.3674, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 17 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5782 MiB, energia GPU=1354 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=0.7708 (classification=0.4130, bbox_regression=0.3578), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8433, LOSS_CLASSIFICATION=0.4715, LOSS_BBOX_REGRESSION=0.3718, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2590 MiB
[RTN] tracker > rodada 17 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2590 MiB, RAM pico=5781 MiB, energia GPU=1330 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.8322 (classification=0.4309, bbox_regression=0.4014), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=0.9493 (classification=0.6035, bbox_regression=0.3458), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.9010, LOSS_CLASSIFICATION=0.5115, LOSS_BBOX_REGRESSION=0.3895, BOXES=5757.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2637 MiB
[RTN] tracker > rodada 17 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2637 MiB, RAM pico=5787 MiB, energia GPU=2149 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.6369 (classification=0.3217, bbox_regression=0.3152), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=0.7328 (classification=0.3663, bbox_regression=0.3664), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7455, LOSS_CLASSIFICATION=0.4263, LOSS_BBOX_REGRESSION=0.3192, BOXES=828.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2526 MiB
[RTN] tracker > rodada 17 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2526 MiB, RAM pico=5750 MiB, energia GPU=1999 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.6675 (classification=0.3069, bbox_regression=0.3607), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.6982 (classification=0.3349, bbox_regression=0.3633), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.9188, LOSS_CLASSIFICATION=0.5626, LOSS_BBOX_REGRESSION=0.3562, BOXES=3235.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2641 MiB
[RTN] tracker > rodada 17 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2641 MiB, RAM pico=5779 MiB, energia GPU=1975 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.09s, RAM pico=5373 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=24.76 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 17: PRECISION=0.7718, RECALL=0.8954, F1=0.8290, AP_TESE=0.8269, AP_VOC=0.8959, AP50=0.6589, F1_IOU50=0.7020, THRESHOLD=0.5000, PREDICTIONS=355.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8418
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8910 -> 0.8959 na rodada 17; limiar escolhido=0.55
[RTN] fl/srv > rodada 17/30 concluida em 46s; loss_treino=0.8319, F1_val=0.8290, AP_VOC_val=0.8959
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.6599 (classification=0.3156, bbox_regression=0.3443), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7042, LOSS_CLASSIFICATION=0.3381, LOSS_BBOX_REGRESSION=0.3660, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 18 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5793 MiB, energia GPU=1314 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=1.0933 (classification=0.7093, bbox_regression=0.3840), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8462, LOSS_CLASSIFICATION=0.4778, LOSS_BBOX_REGRESSION=0.3684, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 18 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5789 MiB, energia GPU=1284 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.8657 (classification=0.4598, bbox_regression=0.4059), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.7970 (classification=0.4217, bbox_regression=0.3754), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8586, LOSS_CLASSIFICATION=0.4678, LOSS_BBOX_REGRESSION=0.3908, BOXES=5799.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2638 MiB
[RTN] tracker > rodada 18 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2638 MiB, RAM pico=5804 MiB, energia GPU=2297 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.5814 (classification=0.2484, bbox_regression=0.3330), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.6681 (classification=0.3031, bbox_regression=0.3651), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7552, LOSS_CLASSIFICATION=0.4205, LOSS_BBOX_REGRESSION=0.3347, BOXES=837.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2524 MiB
[RTN] tracker > rodada 18 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2524 MiB, RAM pico=5755 MiB, energia GPU=2015 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=2.4335 (classification=2.1988, bbox_regression=0.2347), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.6803 (classification=0.3294, bbox_regression=0.3508), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7869, LOSS_CLASSIFICATION=0.4303, LOSS_BBOX_REGRESSION=0.3566, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2642 MiB, RAM pico=5750 MiB, energia GPU=1935 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.09s, RAM pico=5373 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=26.21 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 18: PRECISION=0.7500, RECALL=0.9118, F1=0.8230, AP_TESE=0.8382, AP_VOC=0.8973, AP50=0.6559, F1_IOU50=0.6991, THRESHOLD=0.5000, PREDICTIONS=372.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8371
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8959 -> 0.8973 na rodada 18; limiar escolhido=0.60
[RTN] fl/srv > rodada 18/30 concluida em 46s; loss_treino=0.7930, F1_val=0.8230, AP_VOC_val=0.8973
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.6249 (classification=0.2971, bbox_regression=0.3278), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7102, LOSS_CLASSIFICATION=0.3446, LOSS_BBOX_REGRESSION=0.3655, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2546 MiB, RAM pico=5831 MiB, energia GPU=1379 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=0.8311 (classification=0.4717, bbox_regression=0.3594), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8420, LOSS_CLASSIFICATION=0.4744, LOSS_BBOX_REGRESSION=0.3676, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2590 MiB
[RTN] tracker > rodada 19 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2590 MiB, RAM pico=5778 MiB, energia GPU=1259 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=0.7025 (classification=0.3505, bbox_regression=0.3520), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.8753 (classification=0.4730, bbox_regression=0.4022), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8619, LOSS_CLASSIFICATION=0.4788, LOSS_BBOX_REGRESSION=0.3832, BOXES=5777.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2635 MiB
[RTN] tracker > rodada 19 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2635 MiB, RAM pico=5772 MiB, energia GPU=2264 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=0.8367 (classification=0.5686, bbox_regression=0.2681), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.4581 (classification=0.2303, bbox_regression=0.2278), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7794, LOSS_CLASSIFICATION=0.4519, LOSS_BBOX_REGRESSION=0.3275, BOXES=830.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 19 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2520 MiB, RAM pico=5753 MiB, energia GPU=2004 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.7770 (classification=0.3933, bbox_regression=0.3837), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.5974 (classification=0.2729, bbox_regression=0.3246), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7044, LOSS_CLASSIFICATION=0.3460, LOSS_BBOX_REGRESSION=0.3584, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2646 MiB
[RTN] tracker > rodada 19 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2646 MiB, RAM pico=5756 MiB, energia GPU=1951 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.09s, RAM pico=5368 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=27.67 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 19: PRECISION=0.7749, RECALL=0.8889, F1=0.8280, AP_TESE=0.8287, AP_VOC=0.8971, AP50=0.6610, F1_IOU50=0.7002, THRESHOLD=0.5000, PREDICTIONS=351.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8386
[RTN] fl/ckpt > sem melhora: AP atual=0.8971, melhor=0.8973 (rodada 18)
[RTN] fl/srv > rodada 19/30 concluida em 45s; loss_treino=0.7816, F1_val=0.8280, AP_VOC_val=0.8971
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.6777 (classification=0.3169, bbox_regression=0.3608), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7019, LOSS_CLASSIFICATION=0.3380, LOSS_BBOX_REGRESSION=0.3639, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2548 MiB, RAM pico=5798 MiB, energia GPU=1417 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.8913 (classification=0.4922, bbox_regression=0.3991), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8122, LOSS_CLASSIFICATION=0.4473, LOSS_BBOX_REGRESSION=0.3649, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2588 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.3s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5797 MiB, energia GPU=1272 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.7987 (classification=0.4175, bbox_regression=0.3812), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.6839 (classification=0.3396, bbox_regression=0.3443), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8686, LOSS_CLASSIFICATION=0.4823, LOSS_BBOX_REGRESSION=0.3863, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2633 MiB
[RTN] tracker > rodada 20 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2633 MiB, RAM pico=5791 MiB, energia GPU=2252 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.4881 (classification=0.2019, bbox_regression=0.2862), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.7409 (classification=0.4223, bbox_regression=0.3185), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.6620, LOSS_CLASSIFICATION=0.3354, LOSS_BBOX_REGRESSION=0.3266, BOXES=822.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2522 MiB
[RTN] tracker > rodada 20 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5788 MiB, energia GPU=2030 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.8897 (classification=0.5162, bbox_regression=0.3735), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.7696 (classification=0.3913, bbox_regression=0.3784), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.6808, LOSS_CLASSIFICATION=0.3288, LOSS_BBOX_REGRESSION=0.3520, BOXES=3242.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2643 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2643 MiB, RAM pico=5814 MiB, energia GPU=1973 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.09s, RAM pico=5368 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=29.12 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] fl/valid > rodada 20: PRECISION=0.7616, RECALL=0.9085, F1=0.8286, AP_TESE=0.8394, AP_VOC=0.9023, AP50=0.6540, F1_IOU50=0.6885, THRESHOLD=0.5000, PREDICTIONS=365.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8377
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8973 -> 0.9023 na rodada 20; limiar escolhido=0.60
[RTN] fl/srv > rodada 20/30 concluida em 47s; loss_treino=0.7448, F1_val=0.8286, AP_VOC_val=0.9023
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.6348 (classification=0.2933, bbox_regression=0.3415), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.6946, LOSS_CLASSIFICATION=0.3327, LOSS_BBOX_REGRESSION=0.3619, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2550 MiB, RAM pico=5811 MiB, energia GPU=1428 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=0.7420 (classification=0.3874, bbox_regression=0.3546), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8218, LOSS_CLASSIFICATION=0.4574, LOSS_BBOX_REGRESSION=0.3644, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 21 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5762 MiB, energia GPU=1245 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.9585 (classification=0.5642, bbox_regression=0.3944), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=1.1990 (classification=0.7802, bbox_regression=0.4188), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8707, LOSS_CLASSIFICATION=0.4902, LOSS_BBOX_REGRESSION=0.3805, BOXES=5717.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2636 MiB
[RTN] tracker > rodada 21 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2636 MiB, RAM pico=5804 MiB, energia GPU=2253 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.6770 (classification=0.3384, bbox_regression=0.3386), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=0.5836 (classification=0.3424, bbox_regression=0.2412), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7256, LOSS_CLASSIFICATION=0.4016, LOSS_BBOX_REGRESSION=0.3240, BOXES=813.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2519 MiB
[RTN] tracker > rodada 21 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2519 MiB, RAM pico=5754 MiB, energia GPU=2046 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.6342 (classification=0.2772, bbox_regression=0.3570), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=0.7740 (classification=0.4186, bbox_regression=0.3554), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7494, LOSS_CLASSIFICATION=0.4011, LOSS_BBOX_REGRESSION=0.3484, BOXES=3220.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2647 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2647 MiB, RAM pico=5767 MiB, energia GPU=1920 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.10s, RAM pico=5366 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=30.58 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 21: PRECISION=0.7716, RECALL=0.9052, F1=0.8331, AP_TESE=0.8375, AP_VOC=0.8998, AP50=0.6634, F1_IOU50=0.6977, THRESHOLD=0.5000, PREDICTIONS=359.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8358
[RTN] fl/ckpt > sem melhora: AP atual=0.8998, melhor=0.9023 (rodada 20)
[RTN] fl/srv > rodada 21/30 concluida em 46s; loss_treino=0.7759, F1_val=0.8331, AP_VOC_val=0.8998
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.6555 (classification=0.2882, bbox_regression=0.3673), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6965, LOSS_CLASSIFICATION=0.3348, LOSS_BBOX_REGRESSION=0.3617, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 22 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2546 MiB, RAM pico=5816 MiB, energia GPU=1421 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.7337 (classification=0.3846, bbox_regression=0.3491), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8204, LOSS_CLASSIFICATION=0.4577, LOSS_BBOX_REGRESSION=0.3627, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 22 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2588 MiB, RAM pico=5779 MiB, energia GPU=1210 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.9011 (classification=0.4859, bbox_regression=0.4152), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.8108 (classification=0.4379, bbox_regression=0.3729), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8296, LOSS_CLASSIFICATION=0.4486, LOSS_BBOX_REGRESSION=0.3810, BOXES=5738.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2636 MiB
[RTN] tracker > rodada 22 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2636 MiB, RAM pico=5799 MiB, energia GPU=2246 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.7912 (classification=0.4390, bbox_regression=0.3522), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=0.6325 (classification=0.2906, bbox_regression=0.3419), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7397, LOSS_CLASSIFICATION=0.4144, LOSS_BBOX_REGRESSION=0.3253, BOXES=819.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2528 MiB
[RTN] tracker > rodada 22 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2528 MiB, RAM pico=5774 MiB, energia GPU=1975 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.6025 (classification=0.2818, bbox_regression=0.3207), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=0.7200 (classification=0.3483, bbox_regression=0.3717), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7495, LOSS_CLASSIFICATION=0.4037, LOSS_BBOX_REGRESSION=0.3458, BOXES=3238.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2650 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.3s (9.2s/epoca), VRAM pico=2650 MiB, RAM pico=5785 MiB, energia GPU=1577 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.09s, RAM pico=5385 MiB (+18; modelos em memoria=972 MiB), comunicacao acumulada=32.04 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 22: PRECISION=0.7936, RECALL=0.8922, F1=0.8400, AP_TESE=0.8277, AP_VOC=0.8993, AP50=0.6384, F1_IOU50=0.7015, THRESHOLD=0.5000, PREDICTIONS=344.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8400
[RTN] fl/ckpt > sem melhora: AP atual=0.8993, melhor=0.9023 (rodada 20)
[RTN] fl/srv > rodada 22/30 concluida em 45s; loss_treino=0.7690, F1_val=0.8400, AP_VOC_val=0.8993
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.7150 (classification=0.3444, bbox_regression=0.3706), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6999, LOSS_CLASSIFICATION=0.3389, LOSS_BBOX_REGRESSION=0.3611, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2549 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5826 MiB, energia GPU=1088 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.7490 (classification=0.4013, bbox_regression=0.3477), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8263, LOSS_CLASSIFICATION=0.4622, LOSS_BBOX_REGRESSION=0.3641, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2589 MiB
[RTN] tracker > rodada 23 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5785 MiB, energia GPU=1000 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=1.0110 (classification=0.6129, bbox_regression=0.3982), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.8448 (classification=0.4738, bbox_regression=0.3710), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8460, LOSS_CLASSIFICATION=0.4692, LOSS_BBOX_REGRESSION=0.3768, BOXES=5805.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2634 MiB
[RTN] tracker > rodada 23 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2634 MiB, RAM pico=5811 MiB, energia GPU=1775 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.5141 (classification=0.2317, bbox_regression=0.2823), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.5382 (classification=0.2206, bbox_regression=0.3176), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6608, LOSS_CLASSIFICATION=0.3383, LOSS_BBOX_REGRESSION=0.3225, BOXES=828.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2532 MiB
[RTN] tracker > rodada 23 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2532 MiB, RAM pico=5769 MiB, energia GPU=1655 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.6171 (classification=0.2703, bbox_regression=0.3468), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.7132 (classification=0.3383, bbox_regression=0.3748), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7182, LOSS_CLASSIFICATION=0.3667, LOSS_BBOX_REGRESSION=0.3515, BOXES=3200.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2645 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2645 MiB, RAM pico=5788 MiB, energia GPU=1583 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.10s, RAM pico=5385 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=33.49 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] fl/valid > rodada 23: PRECISION=0.7830, RECALL=0.8725, F1=0.8253, AP_TESE=0.8112, AP_VOC=0.8974, AP50=0.6387, F1_IOU50=0.6924, THRESHOLD=0.5000, PREDICTIONS=341.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8387
[RTN] fl/ckpt > sem melhora: AP atual=0.8974, melhor=0.9023 (rodada 20)
[RTN] fl/srv > rodada 23/30 concluida em 46s; loss_treino=0.7488, F1_val=0.8253, AP_VOC_val=0.8974
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.6707 (classification=0.3167, bbox_regression=0.3541), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6967, LOSS_CLASSIFICATION=0.3351, LOSS_BBOX_REGRESSION=0.3617, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2549 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5816 MiB, energia GPU=1060 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.9366 (classification=0.5627, bbox_regression=0.3740), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8327, LOSS_CLASSIFICATION=0.4676, LOSS_BBOX_REGRESSION=0.3650, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 24 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2589 MiB, RAM pico=5812 MiB, energia GPU=974 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.8358 (classification=0.4570, bbox_regression=0.3787), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.9227 (classification=0.5147, bbox_regression=0.4081), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8590, LOSS_CLASSIFICATION=0.4818, LOSS_BBOX_REGRESSION=0.3773, BOXES=5792.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2639 MiB
[RTN] tracker > rodada 24 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2639 MiB, RAM pico=5820 MiB, energia GPU=1714 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=0.6748 (classification=0.3346, bbox_regression=0.3402), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.6101 (classification=0.2862, bbox_regression=0.3239), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6503, LOSS_CLASSIFICATION=0.3310, LOSS_BBOX_REGRESSION=0.3193, BOXES=838.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2526 MiB
[RTN] tracker > rodada 24 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2526 MiB, RAM pico=5772 MiB, energia GPU=1603 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.5617 (classification=0.2629, bbox_regression=0.2988), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.6043 (classification=0.3071, bbox_regression=0.2972), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7221, LOSS_CLASSIFICATION=0.3737, LOSS_BBOX_REGRESSION=0.3485, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2645 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2645 MiB, RAM pico=5798 MiB, energia GPU=1536 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.09s, RAM pico=5386 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=34.95 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 24: PRECISION=0.7737, RECALL=0.9052, F1=0.8343, AP_TESE=0.8388, AP_VOC=0.8957, AP50=0.6357, F1_IOU50=0.6928, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8349
[RTN] fl/ckpt > sem melhora: AP atual=0.8957, melhor=0.9023 (rodada 20)
[RTN] fl/srv > rodada 24/30 concluida em 44s; loss_treino=0.7508, F1_val=0.8343, AP_VOC_val=0.8957
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.6309 (classification=0.3052, bbox_regression=0.3257), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7056, LOSS_CLASSIFICATION=0.3438, LOSS_BBOX_REGRESSION=0.3618, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5811 MiB, energia GPU=1050 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7967 (classification=0.4468, bbox_regression=0.3500), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8225, LOSS_CLASSIFICATION=0.4592, LOSS_BBOX_REGRESSION=0.3633, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2587 MiB
[RTN] tracker > rodada 25 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2587 MiB, RAM pico=5787 MiB, energia GPU=997 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.7048 (classification=0.3395, bbox_regression=0.3653), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8832 (classification=0.4907, bbox_regression=0.3925), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8204, LOSS_CLASSIFICATION=0.4432, LOSS_BBOX_REGRESSION=0.3772, BOXES=5800.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2637 MiB
[RTN] tracker > rodada 25 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2637 MiB, RAM pico=5816 MiB, energia GPU=1814 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.7166 (classification=0.3970, bbox_regression=0.3196), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.5609 (classification=0.2398, bbox_regression=0.3211), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6993, LOSS_CLASSIFICATION=0.3783, LOSS_BBOX_REGRESSION=0.3210, BOXES=823.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 25 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2522 MiB, RAM pico=5785 MiB, energia GPU=1641 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.6559 (classification=0.2995, bbox_regression=0.3564), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.9030 (classification=0.5679, bbox_regression=0.3351), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6869, LOSS_CLASSIFICATION=0.3368, LOSS_BBOX_REGRESSION=0.3500, BOXES=3236.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2647 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2647 MiB, RAM pico=5766 MiB, energia GPU=1562 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.11s, RAM pico=5388 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=36.41 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 25: PRECISION=0.7878, RECALL=0.8856, F1=0.8338, AP_TESE=0.8149, AP_VOC=0.8967, AP50=0.6396, F1_IOU50=0.6954, THRESHOLD=0.5000, PREDICTIONS=344.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8338
[RTN] fl/ckpt > sem melhora: AP atual=0.8967, melhor=0.9023 (rodada 20)
[RTN] fl/srv > rodada 25/30 concluida em 45s; loss_treino=0.7448, F1_val=0.8338, AP_VOC_val=0.8967
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.6175 (classification=0.2769, bbox_regression=0.3406), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7034, LOSS_CLASSIFICATION=0.3410, LOSS_BBOX_REGRESSION=0.3624, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 26 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2547 MiB, RAM pico=5818 MiB, energia GPU=1060 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.6972 (classification=0.3550, bbox_regression=0.3421), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8312, LOSS_CLASSIFICATION=0.4649, LOSS_BBOX_REGRESSION=0.3663, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2588 MiB
[RTN] tracker > rodada 26 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2588 MiB, RAM pico=5788 MiB, energia GPU=999 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.8049 (classification=0.4271, bbox_regression=0.3778), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.8103 (classification=0.4231, bbox_regression=0.3872), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8256, LOSS_CLASSIFICATION=0.4487, LOSS_BBOX_REGRESSION=0.3769, BOXES=5796.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2634 MiB
[RTN] tracker > rodada 26 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2634 MiB, RAM pico=5801 MiB, energia GPU=1765 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.6483 (classification=0.2902, bbox_regression=0.3580), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.6596 (classification=0.3002, bbox_regression=0.3594), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6209, LOSS_CLASSIFICATION=0.3007, LOSS_BBOX_REGRESSION=0.3202, BOXES=844.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 26 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2522 MiB, RAM pico=5822 MiB, energia GPU=1628 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.6776 (classification=0.3417, bbox_regression=0.3359), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.7092 (classification=0.3616, bbox_regression=0.3477), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6890, LOSS_CLASSIFICATION=0.3439, LOSS_BBOX_REGRESSION=0.3451, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2651 MiB
[RTN] tracker > rodada 26 cliente 4: treino=9.0s (9.0s/epoca), VRAM pico=2651 MiB, RAM pico=5785 MiB, energia GPU=1509 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.11s, RAM pico=5403 MiB (+16; modelos em memoria=972 MiB), comunicacao acumulada=37.86 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=39, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 26: PRECISION=0.7813, RECALL=0.8758, F1=0.8259, AP_TESE=0.8117, AP_VOC=0.8950, AP50=0.6397, F1_IOU50=0.6965, THRESHOLD=0.5000, PREDICTIONS=343.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8333
[RTN] fl/ckpt > sem melhora: AP atual=0.8950, melhor=0.9023 (rodada 20)
[RTN] fl/srv > rodada 26/30 concluida em 44s; loss_treino=0.7289, F1_val=0.8259, AP_VOC_val=0.8950
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6588 (classification=0.2923, bbox_regression=0.3665), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6948, LOSS_CLASSIFICATION=0.3353, LOSS_BBOX_REGRESSION=0.3594, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2551 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.9s (6.8s/epoca), VRAM pico=2551 MiB, RAM pico=5820 MiB, energia GPU=1124 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8258 (classification=0.4637, bbox_regression=0.3621), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8413, LOSS_CLASSIFICATION=0.4740, LOSS_BBOX_REGRESSION=0.3673, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 27 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2590 MiB, RAM pico=5798 MiB, energia GPU=1023 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.8851 (classification=0.4947, bbox_regression=0.3904), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=1.8283 (classification=1.5534, bbox_regression=0.2748), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8678, LOSS_CLASSIFICATION=0.4902, LOSS_BBOX_REGRESSION=0.3776, BOXES=5770.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2636 MiB
[RTN] tracker > rodada 27 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2636 MiB, RAM pico=5824 MiB, energia GPU=1798 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.5244 (classification=0.2453, bbox_regression=0.2791), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.4798 (classification=0.2226, bbox_regression=0.2572), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6814, LOSS_CLASSIFICATION=0.3652, LOSS_BBOX_REGRESSION=0.3162, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2523 MiB
[RTN] tracker > rodada 27 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2523 MiB, RAM pico=5799 MiB, energia GPU=1651 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.7288 (classification=0.3882, bbox_regression=0.3406), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.7553 (classification=0.3860, bbox_regression=0.3693), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6951, LOSS_CLASSIFICATION=0.3480, LOSS_BBOX_REGRESSION=0.3472, BOXES=3245.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 27 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2643 MiB, RAM pico=5808 MiB, energia GPU=1545 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.11s, RAM pico=5403 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=39.32 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 27: PRECISION=0.7712, RECALL=0.8922, F1=0.8273, AP_TESE=0.8290, AP_VOC=0.8965, AP50=0.6373, F1_IOU50=0.6879, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8352
[RTN] fl/ckpt > sem melhora: AP atual=0.8965, melhor=0.9023 (rodada 20)
[RTN] fl/srv > rodada 27/30 concluida em 46s; loss_treino=0.7553, F1_val=0.8273, AP_VOC_val=0.8965
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7344 (classification=0.3732, bbox_regression=0.3613), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7030, LOSS_CLASSIFICATION=0.3434, LOSS_BBOX_REGRESSION=0.3596, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2549 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5778 MiB, energia GPU=1074 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.7592 (classification=0.4044, bbox_regression=0.3548), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8245, LOSS_CLASSIFICATION=0.4583, LOSS_BBOX_REGRESSION=0.3662, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2588 MiB
[RTN] tracker > rodada 28 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2588 MiB, RAM pico=5773 MiB, energia GPU=999 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.7681 (classification=0.4055, bbox_regression=0.3627), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.8343 (classification=0.4386, bbox_regression=0.3957), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8278, LOSS_CLASSIFICATION=0.4481, LOSS_BBOX_REGRESSION=0.3796, BOXES=5800.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2639 MiB
[RTN] tracker > rodada 28 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5760 MiB, energia GPU=1765 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.5372 (classification=0.2273, bbox_regression=0.3099), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.5849 (classification=0.2581, bbox_regression=0.3268), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6669, LOSS_CLASSIFICATION=0.3484, LOSS_BBOX_REGRESSION=0.3186, BOXES=781.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 28 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2525 MiB, RAM pico=5745 MiB, energia GPU=1639 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=0.6249 (classification=0.2799, bbox_regression=0.3450), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.8098 (classification=0.4421, bbox_regression=0.3678), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7227, LOSS_CLASSIFICATION=0.3763, LOSS_BBOX_REGRESSION=0.3464, BOXES=3207.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2650 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2650 MiB, RAM pico=5755 MiB, energia GPU=1584 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.12s, RAM pico=5362 MiB (+14; modelos em memoria=972 MiB), comunicacao acumulada=40.77 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=35, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 28: PRECISION=0.7853, RECALL=0.8725, F1=0.8266, AP_TESE=0.8120, AP_VOC=0.8983, AP50=0.6456, F1_IOU50=0.6966, THRESHOLD=0.5000, PREDICTIONS=340.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8315
[RTN] fl/ckpt > sem melhora: AP atual=0.8983, melhor=0.9023 (rodada 20)
[RTN] fl/srv > rodada 28/30 concluida em 45s; loss_treino=0.7468, F1_val=0.8266, AP_VOC_val=0.8983
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.7565 (classification=0.3853, bbox_regression=0.3712), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7105, LOSS_CLASSIFICATION=0.3485, LOSS_BBOX_REGRESSION=0.3620, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2546 MiB
[RTN] tracker > rodada 29 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2546 MiB, RAM pico=5817 MiB, energia GPU=1086 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=1.2019 (classification=0.8148, bbox_regression=0.3872), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8432, LOSS_CLASSIFICATION=0.4765, LOSS_BBOX_REGRESSION=0.3667, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2588 MiB
[RTN] tracker > rodada 29 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5769 MiB, energia GPU=1008 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.7914 (classification=0.4284, bbox_regression=0.3631), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.6002 (classification=0.3334, bbox_regression=0.2668), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8314, LOSS_CLASSIFICATION=0.4553, LOSS_BBOX_REGRESSION=0.3761, BOXES=5729.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2638 MiB
[RTN] tracker > rodada 29 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2638 MiB, RAM pico=5801 MiB, energia GPU=1764 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=0.7321 (classification=0.3702, bbox_regression=0.3619), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.4813 (classification=0.1643, bbox_regression=0.3171), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7100, LOSS_CLASSIFICATION=0.3850, LOSS_BBOX_REGRESSION=0.3251, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2522 MiB
[RTN] tracker > rodada 29 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2522 MiB, RAM pico=5746 MiB, energia GPU=1613 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.6776 (classification=0.3160, bbox_regression=0.3616), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.7329 (classification=0.3875, bbox_regression=0.3454), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6803, LOSS_CLASSIFICATION=0.3336, LOSS_BBOX_REGRESSION=0.3467, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2643 MiB
[RTN] tracker > rodada 29 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2643 MiB, RAM pico=5757 MiB, energia GPU=1568 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.11s, RAM pico=5395 MiB (+35; modelos em memoria=972 MiB), comunicacao acumulada=42.23 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=35, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 29: PRECISION=0.7893, RECALL=0.8693, F1=0.8274, AP_TESE=0.8081, AP_VOC=0.8949, AP50=0.6430, F1_IOU50=0.6967, THRESHOLD=0.5000, PREDICTIONS=337.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8315
[RTN] fl/ckpt > sem melhora: AP atual=0.8949, melhor=0.9023 (rodada 20)
[RTN] fl/srv > rodada 29/30 concluida em 46s; loss_treino=0.7522, F1_val=0.8274, AP_VOC_val=0.8949
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.7396 (classification=0.3574, bbox_regression=0.3822), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7161, LOSS_CLASSIFICATION=0.3548, LOSS_BBOX_REGRESSION=0.3613, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 30 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5858 MiB, energia GPU=1069 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.8836 (classification=0.5115, bbox_regression=0.3721), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8368, LOSS_CLASSIFICATION=0.4716, LOSS_BBOX_REGRESSION=0.3652, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 30 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5813 MiB, energia GPU=998 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.6447 (classification=0.2874, bbox_regression=0.3573), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.7718 (classification=0.3594, bbox_regression=0.4124), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8350, LOSS_CLASSIFICATION=0.4545, LOSS_BBOX_REGRESSION=0.3805, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2636 MiB
[RTN] tracker > rodada 30 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2636 MiB, RAM pico=5839 MiB, energia GPU=1738 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.4787 (classification=0.1937, bbox_regression=0.2850), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.5422 (classification=0.2744, bbox_regression=0.2678), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7533, LOSS_CLASSIFICATION=0.4370, LOSS_BBOX_REGRESSION=0.3163, BOXES=853.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2525 MiB
[RTN] tracker > rodada 30 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2525 MiB, RAM pico=5790 MiB, energia GPU=1628 J, download=145.6 MB, upload=145.6 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.6589 (classification=0.3127, bbox_regression=0.3461), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.7522 (classification=0.3821, bbox_regression=0.3702), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7055, LOSS_CLASSIFICATION=0.3559, LOSS_BBOX_REGRESSION=0.3496, BOXES=3208.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2637 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2637 MiB, RAM pico=5820 MiB, energia GPU=1571 J, download=145.6 MB, upload=145.6 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.11s, RAM pico=5397 MiB (+0; modelos em memoria=972 MiB), comunicacao acumulada=43.69 GB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=35, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] fl/valid > rodada 30: PRECISION=0.7849, RECALL=0.8824, F1=0.8308, AP_TESE=0.8177, AP_VOC=0.8959, AP50=0.6346, F1_IOU50=0.6954, THRESHOLD=0.5000, PREDICTIONS=344.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8331
[RTN] fl/ckpt > sem melhora: AP atual=0.8959, melhor=0.9023 (rodada 20)
[RTN] fl/srv > rodada 30/30 concluida em 45s; loss_treino=0.7690, F1_val=0.8308, AP_VOC_val=0.8959
[RTN] OK: treino federado (fednova) | 1354.5s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 20 com limiar 0.60
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=43, acertos(IoU 0.1)=30
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=22, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=41, acertos(IoU 0.1)=32
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=17, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=24, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=59, acertos(IoU 0.1)=40
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 18/40: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=18, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste 19/40: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 20/40: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 21/40: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste 22/40: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 23/40: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste 24/40: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 25/40: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 26/40: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 27/40: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=14, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=29, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=28, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=26, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8328, RECALL=0.8925, F1=0.8616, AP_TESE=0.8543, AP_VOC=0.9222, AP50=0.6897, F1_IOU50=0.7343, THRESHOLD=0.5000, PREDICTIONS=658.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.60 (escolhido na validacao): PRECISION=0.8812, RECALL=0.8339, F1=0.8569, AP_TESE=0.8046, AP_VOC=0.9222, AP50=0.6897, F1_IOU50=0.7347, THRESHOLD=0.6000, PREDICTIONS=581.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.100s +- 0.008s, RAM +52 MiB (modelos em memoria=972 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.160s +- 0.002s, RAM +170 MiB (modelos em memoria=1667 MiB)
[RTN] OK: escalabilidade da agregacao | 1.4s
[codecarbon WARNING @ 10:39:38] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.69 GB (download 21.84 + upload 21.84) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.5 s |
[RTN] tracker > | tempo medio por epoca local | 8.4 s |
[RTN] tracker > | pico de VRAM num cliente | 2653 MiB |
[RTN] tracker > | pico de RAM (processo) | 5858 MiB |
[RTN] tracker > | energia da GPU nos clientes | 68.9 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.10 s |
[RTN] tracker > | pico de RAM na agregacao | +189 MiB medidos; 972 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.100, 10: 0.160 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 46: ok em 0.38 h
[RTN] sementes > fim: 5/5 ok
