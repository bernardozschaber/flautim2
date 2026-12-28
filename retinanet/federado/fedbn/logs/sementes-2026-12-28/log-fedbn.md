[RTN] sementes > 5 sementes [42, 43, 44, 45, 46], split fixo=42, saida=/output/seed_<s>
[RTN] sementes > ===== semente 42 (1/5) =====
[RTN] rtn/run > experimento federado: retinanet-fedbn
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fedbn-3/input codigo=/nfs/tmp/bernardozschaber/fedbn-3/input output=/output/seed_42
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fedbn', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_42', 'RETINA_SEED': '42', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=42, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 59 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/Annotation.csv (113694 bytes)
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
[RTN] OK: validar e carregar as imagens anotadas | 8.0s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.1s
[RTN] OK: construcao do Dataset | 8.2s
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
[RTN] OK: carregar o detector e o backbone ResNet-50 | 8.3s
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
[RTN] fl/srv > estrategia=fedbn; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.2 MB (97/362 tensores; BatchNorm: 265 tensores, locais)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.4s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 08:46:10] offline tracker init
[codecarbon WARNING @ 08:46:10] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fedbn-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_42/tracker
[RTN] OK: montar servidor e clientes | 11.3s
[RTN] INICIO: treino federado (fedbn)
[RTN] fl/srv > INICIO: fedbn, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[19, 18, 12, 14]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fedbn-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.5871 (classification=1.9732, bbox_regression=0.6139), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.4706, LOSS_CLASSIFICATION=1.8583, LOSS_BBOX_REGRESSION=0.6123, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2548 MiB
[RTN] tracker > rodada 1 cliente 0: treino=7.9s (7.8s/epoca), VRAM pico=2548 MiB, RAM pico=3282 MiB, energia GPU=1251 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[20, 20, 12, 4]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=3.0221 (classification=2.4319, bbox_regression=0.5902), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.7438, LOSS_CLASSIFICATION=2.1468, LOSS_BBOX_REGRESSION=0.5969, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2587 MiB
[RTN] tracker > rodada 1 cliente 1: treino=6.6s (6.6s/epoca), VRAM pico=2587 MiB, RAM pico=3404 MiB, energia GPU=1065 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[0, 3, 9, 26]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.4491 (classification=1.8689, bbox_regression=0.5802), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=1.9782 (classification=1.4149, bbox_regression=0.5633), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.5343, LOSS_CLASSIFICATION=1.9411, LOSS_BBOX_REGRESSION=0.5932, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2633 MiB
[RTN] tracker > rodada 1 cliente 2: treino=14.1s (14.1s/epoca), VRAM pico=2633 MiB, RAM pico=3548 MiB, energia GPU=2204 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[1, 2, 2, 13]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=2.6367 (classification=2.0337, bbox_regression=0.6030), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.4660 (classification=1.8578, bbox_regression=0.6082), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.9626, LOSS_CLASSIFICATION=2.3780, LOSS_BBOX_REGRESSION=0.5847, BOXES=850.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2533 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2533 MiB, RAM pico=3640 MiB, energia GPU=1633 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[28, 10, 4, 2]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=3.1310 (classification=2.5120, bbox_regression=0.6190), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=2.2839 (classification=1.6722, bbox_regression=0.6118), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.5806, LOSS_CLASSIFICATION=1.9706, LOSS_BBOX_REGRESSION=0.6100, BOXES=3209.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2646 MiB
[RTN] tracker > rodada 1 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2646 MiB, RAM pico=3907 MiB, energia GPU=1563 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.04s, RAM pico=3919 MiB (+135; modelos em memoria=969 MiB), comunicacao acumulada=1.45 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=7, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=5, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=4, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] fl/valid > rodada 1: PRECISION=0.4328, RECALL=0.0948, F1=0.1555, AP_TESE=0.0477, AP_VOC=0.2317, AP50=0.0303, F1_IOU50=0.0322, THRESHOLD=0.5000, PREDICTIONS=67.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.3500, F1_BEST_THRESHOLD=0.3156
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.2317 na rodada 1; limiar escolhido=0.35
[RTN] fl/srv > rodada 1/30 concluida em 52s; loss_treino=2.6653, F1_val=0.1555, AP_VOC_val=0.2317
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.3077 (classification=0.7009, bbox_regression=0.6068), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.3747, LOSS_CLASSIFICATION=0.7752, LOSS_BBOX_REGRESSION=0.5996, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2546 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2546 MiB, RAM pico=4622 MiB, energia GPU=1109 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.6109 (classification=1.0216, bbox_regression=0.5892), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.6052, LOSS_CLASSIFICATION=1.0189, LOSS_BBOX_REGRESSION=0.5862, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2585 MiB
[RTN] tracker > rodada 2 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2585 MiB, RAM pico=4622 MiB, energia GPU=1008 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.8306 (classification=1.2445, bbox_regression=0.5861), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=4.1158 (classification=3.6978, bbox_regression=0.4180), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.8330, LOSS_CLASSIFICATION=1.2675, LOSS_BBOX_REGRESSION=0.5655, BOXES=5752.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2640 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2640 MiB, RAM pico=4728 MiB, energia GPU=1817 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=2.0052 (classification=1.4132, bbox_regression=0.5920), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=1.6781 (classification=1.0475, bbox_regression=0.6306), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.0057, LOSS_CLASSIFICATION=1.4258, LOSS_BBOX_REGRESSION=0.5798, BOXES=863.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2519 MiB
[RTN] tracker > rodada 2 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2519 MiB, RAM pico=4918 MiB, energia GPU=1672 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=1.8180 (classification=1.2236, bbox_regression=0.5945), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=3.7258 (classification=3.3096, bbox_regression=0.4163), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.0229, LOSS_CLASSIFICATION=1.4374, LOSS_BBOX_REGRESSION=0.5855, BOXES=3202.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2645 MiB
[RTN] tracker > rodada 2 cliente 4: treino=10.9s (10.9s/epoca), VRAM pico=2645 MiB, RAM pico=5106 MiB, energia GPU=1760 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.05s, RAM pico=5067 MiB (+135; modelos em memoria=969 MiB), comunicacao acumulada=2.90 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=10, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=18, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=50, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=31, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=19, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=65, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=23, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=25, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=34, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=50, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=34, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=46, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] fl/valid > rodada 2: PRECISION=0.3738, RECALL=0.6242, F1=0.4676, AP_TESE=0.3793, AP_VOC=0.4899, AP50=0.1131, F1_IOU50=0.2326, THRESHOLD=0.5000, PREDICTIONS=511.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.4867
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.2317 -> 0.4899 na rodada 2; limiar escolhido=0.55
[RTN] fl/srv > rodada 2/30 concluida em 49s; loss_treino=1.8160, F1_val=0.4676, AP_VOC_val=0.4899
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.2227 (classification=0.6582, bbox_regression=0.5645), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1183, LOSS_CLASSIFICATION=0.5492, LOSS_BBOX_REGRESSION=0.5691, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2548 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2548 MiB, RAM pico=5446 MiB, energia GPU=1120 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.3379 (classification=0.7642, bbox_regression=0.5736), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.3954, LOSS_CLASSIFICATION=0.8277, LOSS_BBOX_REGRESSION=0.5677, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2589 MiB
[RTN] tracker > rodada 3 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5451 MiB, energia GPU=1000 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=1.5028 (classification=0.9375, bbox_regression=0.5653), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.2990 (classification=0.7657, bbox_regression=0.5333), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4739, LOSS_CLASSIFICATION=0.9272, LOSS_BBOX_REGRESSION=0.5467, BOXES=5798.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2638 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2638 MiB, RAM pico=5443 MiB, energia GPU=1809 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
/nfs/tmp/bernardozschaber/fedbn-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=1.5680 (classification=1.0056, bbox_regression=0.5624), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=1.1595 (classification=0.5736, bbox_regression=0.5859), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.6958, LOSS_CLASSIFICATION=1.1482, LOSS_BBOX_REGRESSION=0.5476, BOXES=863.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2526 MiB
[RTN] tracker > rodada 3 cliente 3: treino=10.4s (10.4s/epoca), VRAM pico=2526 MiB, RAM pico=5385 MiB, energia GPU=1722 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.3632 (classification=0.7896, bbox_regression=0.5736), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.0365 (classification=0.4815, bbox_regression=0.5550), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.3441, LOSS_CLASSIFICATION=0.7756, LOSS_BBOX_REGRESSION=0.5685, BOXES=3191.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2638 MiB
[RTN] tracker > rodada 3 cliente 4: treino=9.7s (9.6s/epoca), VRAM pico=2638 MiB, RAM pico=5442 MiB, energia GPU=1615 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.05s, RAM pico=5328 MiB (+114; modelos em memoria=969 MiB), comunicacao acumulada=4.36 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=14, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=38, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=24, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=22, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=49, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=22, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=21, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=15, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=45, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=24, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=25, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] fl/valid > rodada 3: PRECISION=0.4818, RECALL=0.6503, F1=0.5535, AP_TESE=0.5149, AP_VOC=0.6434, AP50=0.2259, F1_IOU50=0.3171, THRESHOLD=0.5000, PREDICTIONS=413.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.5927
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.4899 -> 0.6434 na rodada 3; limiar escolhido=0.65
[RTN] fl/srv > rodada 3/30 concluida em 47s; loss_treino=1.4332, F1_val=0.5535, AP_VOC_val=0.6434
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=1.0010 (classification=0.4629, bbox_regression=0.5381), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0767, LOSS_CLASSIFICATION=0.5394, LOSS_BBOX_REGRESSION=0.5374, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2546 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2546 MiB, RAM pico=5687 MiB, energia GPU=1121 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.0725 (classification=0.5282, bbox_regression=0.5443), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2278, LOSS_CLASSIFICATION=0.6839, LOSS_BBOX_REGRESSION=0.5439, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2588 MiB
[RTN] tracker > rodada 4 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5665 MiB, energia GPU=1023 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.4196 (classification=0.8858, bbox_regression=0.5338), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.2378 (classification=0.7079, bbox_regression=0.5300), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.3217, LOSS_CLASSIFICATION=0.7924, LOSS_BBOX_REGRESSION=0.5293, BOXES=5799.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 4 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2638 MiB, RAM pico=5779 MiB, energia GPU=1846 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=1.2009 (classification=0.6663, bbox_regression=0.5346), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=1.0810 (classification=0.5462, bbox_regression=0.5348), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.9499, LOSS_CLASSIFICATION=1.4418, LOSS_BBOX_REGRESSION=0.5081, BOXES=812.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2520 MiB
[RTN] tracker > rodada 4 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2520 MiB, RAM pico=5630 MiB, energia GPU=1676 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.3089 (classification=0.7755, bbox_regression=0.5334), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=1.4197 (classification=0.8938, bbox_regression=0.5259), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.4014, LOSS_CLASSIFICATION=0.8782, LOSS_BBOX_REGRESSION=0.5232, BOXES=3226.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2647 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2647 MiB, RAM pico=5657 MiB, energia GPU=1583 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.04s, RAM pico=5328 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=5.81 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=19, acertos(IoU 0.1)=15
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=27, acertos(IoU 0.1)=25
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] fl/valid > rodada 4: PRECISION=0.8602, RECALL=0.5229, F1=0.6504, AP_TESE=0.4939, AP_VOC=0.7771, AP50=0.2864, F1_IOU50=0.3699, THRESHOLD=0.5000, PREDICTIONS=186.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.4000, F1_BEST_THRESHOLD=0.6942
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6434 -> 0.7771 na rodada 4; limiar escolhido=0.40
[RTN] fl/srv > rodada 4/30 concluida em 47s; loss_treino=1.4388, F1_val=0.6504, AP_VOC_val=0.7771
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=1.0249 (classification=0.5141, bbox_regression=0.5108), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9912, LOSS_CLASSIFICATION=0.4804, LOSS_BBOX_REGRESSION=0.5108, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 5 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5629 MiB, energia GPU=1250 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=1.2213 (classification=0.6935, bbox_regression=0.5277), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.2255, LOSS_CLASSIFICATION=0.6985, LOSS_BBOX_REGRESSION=0.5270, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2590 MiB
[RTN] tracker > rodada 5 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2590 MiB, RAM pico=5462 MiB, energia GPU=1298 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.2661 (classification=0.7450, bbox_regression=0.5211), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.2325 (classification=0.7203, bbox_regression=0.5123), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1948, LOSS_CLASSIFICATION=0.6846, LOSS_BBOX_REGRESSION=0.5101, BOXES=5828.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2634 MiB
[RTN] tracker > rodada 5 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2634 MiB, RAM pico=5379 MiB, energia GPU=2335 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=1.2292 (classification=0.7258, bbox_regression=0.5034), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=1.8531 (classification=1.4310, bbox_regression=0.4221), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.0599, LOSS_CLASSIFICATION=0.5927, LOSS_BBOX_REGRESSION=0.4671, BOXES=828.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2527 MiB
[RTN] tracker > rodada 5 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2527 MiB, RAM pico=5347 MiB, energia GPU=2150 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=0.9150 (classification=0.4301, bbox_regression=0.4849), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=1.2563 (classification=0.7556, bbox_regression=0.5007), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1453, LOSS_CLASSIFICATION=0.6422, LOSS_BBOX_REGRESSION=0.5031, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2647 MiB
[RTN] tracker > rodada 5 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2647 MiB, RAM pico=5354 MiB, energia GPU=2044 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.04s, RAM pico=5209 MiB (+124; modelos em memoria=969 MiB), comunicacao acumulada=7.26 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=30, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=32, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=22, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=25
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=25, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=18, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=10, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=38, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=19, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=27, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 5: PRECISION=0.6198, RECALL=0.7778, F1=0.6899, AP_TESE=0.6883, AP_VOC=0.7889, AP50=0.3888, F1_IOU50=0.4725, THRESHOLD=0.5000, PREDICTIONS=384.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.7145
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7771 -> 0.7889 na rodada 5; limiar escolhido=0.60
[RTN] fl/srv > rodada 5/30 concluida em 46s; loss_treino=1.1251, F1_val=0.6899, AP_VOC_val=0.7889
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=0.9341 (classification=0.4425, bbox_regression=0.4916), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9505, LOSS_CLASSIFICATION=0.4646, LOSS_BBOX_REGRESSION=0.4858, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 6 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5600 MiB, energia GPU=1305 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=1.0378 (classification=0.5373, bbox_regression=0.5005), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1512, LOSS_CLASSIFICATION=0.6446, LOSS_BBOX_REGRESSION=0.5067, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 6 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5558 MiB, energia GPU=1341 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=0.8941 (classification=0.4141, bbox_regression=0.4800), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.1565 (classification=0.6689, bbox_regression=0.4876), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1716, LOSS_CLASSIFICATION=0.6833, LOSS_BBOX_REGRESSION=0.4883, BOXES=5805.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2639 MiB, RAM pico=5580 MiB, energia GPU=2460 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=1.0501 (classification=0.5541, bbox_regression=0.4960), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=0.9436 (classification=0.4608, bbox_regression=0.4828), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1112, LOSS_CLASSIFICATION=0.6641, LOSS_BBOX_REGRESSION=0.4471, BOXES=830.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2528 MiB
[RTN] tracker > rodada 6 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2528 MiB, RAM pico=5557 MiB, energia GPU=2201 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=0.9961 (classification=0.5242, bbox_regression=0.4719), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=0.9498 (classification=0.4744, bbox_regression=0.4754), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0524, LOSS_CLASSIFICATION=0.5684, LOSS_BBOX_REGRESSION=0.4840, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2652 MiB, RAM pico=5559 MiB, energia GPU=2148 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.04s, RAM pico=5213 MiB (+10; modelos em memoria=969 MiB), comunicacao acumulada=8.71 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=29, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=29, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=24, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=15, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=9, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=30, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=15, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=23, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 6: PRECISION=0.7470, RECALL=0.8007, F1=0.7729, AP_TESE=0.7216, AP_VOC=0.8387, AP50=0.4426, F1_IOU50=0.5268, THRESHOLD=0.5000, PREDICTIONS=328.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.7729
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7889 -> 0.8387 na rodada 6; limiar escolhido=0.50
[RTN] fl/srv > rodada 6/30 concluida em 47s; loss_treino=1.0945, F1_val=0.7729, AP_VOC_val=0.8387
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.8534 (classification=0.4051, bbox_regression=0.4483), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8723, LOSS_CLASSIFICATION=0.4147, LOSS_BBOX_REGRESSION=0.4577, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5582 MiB, energia GPU=1428 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=0.9678 (classification=0.4853, bbox_regression=0.4825), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0661, LOSS_CLASSIFICATION=0.5823, LOSS_BBOX_REGRESSION=0.4837, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 7 cliente 1: treino=6.3s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5600 MiB, energia GPU=1403 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=0.9943 (classification=0.5154, bbox_regression=0.4789), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=1.1113 (classification=0.6396, bbox_regression=0.4716), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0425, LOSS_CLASSIFICATION=0.5745, LOSS_BBOX_REGRESSION=0.4680, BOXES=5789.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 7 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2638 MiB, RAM pico=5585 MiB, energia GPU=2500 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=0.7424 (classification=0.2983, bbox_regression=0.4441), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=0.8360 (classification=0.3971, bbox_regression=0.4389), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9519, LOSS_CLASSIFICATION=0.5369, LOSS_BBOX_REGRESSION=0.4150, BOXES=837.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 7 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2524 MiB, RAM pico=5515 MiB, energia GPU=2337 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=0.8738 (classification=0.4104, bbox_regression=0.4634), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=1.3128 (classification=0.8703, bbox_regression=0.4425), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9234, LOSS_CLASSIFICATION=0.4682, LOSS_BBOX_REGRESSION=0.4552, BOXES=3235.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2645 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.9s (9.9s/epoca), VRAM pico=2645 MiB, RAM pico=5515 MiB, energia GPU=2312 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.04s, RAM pico=5235 MiB (+21; modelos em memoria=969 MiB), comunicacao acumulada=10.16 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=23, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=16, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=8, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=26, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=15, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=22, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 7: PRECISION=0.6716, RECALL=0.8824, F1=0.7627, AP_TESE=0.7900, AP_VOC=0.8635, AP50=0.4399, F1_IOU50=0.5226, THRESHOLD=0.5000, PREDICTIONS=402.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8220
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8387 -> 0.8635 na rodada 7; limiar escolhido=0.60
[RTN] fl/srv > rodada 7/30 concluida em 48s; loss_treino=0.9719, F1_val=0.7627, AP_VOC_val=0.8635
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.7950 (classification=0.3513, bbox_regression=0.4437), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8327, LOSS_CLASSIFICATION=0.3971, LOSS_BBOX_REGRESSION=0.4357, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 8 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2548 MiB, RAM pico=5616 MiB, energia GPU=1501 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=0.9249 (classification=0.4672, bbox_regression=0.4577), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0346, LOSS_CLASSIFICATION=0.5705, LOSS_BBOX_REGRESSION=0.4641, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 8 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2593 MiB, RAM pico=5604 MiB, energia GPU=1421 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=1.0311 (classification=0.5602, bbox_regression=0.4709), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=0.9936 (classification=0.5485, bbox_regression=0.4451), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0010, LOSS_CLASSIFICATION=0.5484, LOSS_BBOX_REGRESSION=0.4526, BOXES=5810.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2637 MiB
[RTN] tracker > rodada 8 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2637 MiB, RAM pico=5597 MiB, energia GPU=2539 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=0.9310 (classification=0.5023, bbox_regression=0.4287), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.8491 (classification=0.4338, bbox_regression=0.4153), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9724, LOSS_CLASSIFICATION=0.5749, LOSS_BBOX_REGRESSION=0.3974, BOXES=815.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2521 MiB
[RTN] tracker > rodada 8 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2521 MiB, RAM pico=5565 MiB, energia GPU=2329 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=0.8129 (classification=0.3820, bbox_regression=0.4309), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=0.8980 (classification=0.4885, bbox_regression=0.4096), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8532, LOSS_CLASSIFICATION=0.4289, LOSS_BBOX_REGRESSION=0.4243, BOXES=3239.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 8 cliente 4: treino=9.9s (9.9s/epoca), VRAM pico=2652 MiB, RAM pico=5588 MiB, energia GPU=2173 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.05s, RAM pico=5233 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=11.62 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=30, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=19, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=26, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=28, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=24, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=14, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=12, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=15, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 8: PRECISION=0.7462, RECALL=0.8072, F1=0.7755, AP_TESE=0.7243, AP_VOC=0.8357, AP50=0.5225, F1_IOU50=0.5965, THRESHOLD=0.5000, PREDICTIONS=331.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.7763
[RTN] fl/ckpt > sem melhora: AP atual=0.8357, melhor=0.8635 (rodada 7)
[RTN] fl/srv > rodada 8/30 concluida em 47s; loss_treino=0.9404, F1_val=0.7755, AP_VOC_val=0.8357
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.7788 (classification=0.3633, bbox_regression=0.4155), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8110, LOSS_CLASSIFICATION=0.3929, LOSS_BBOX_REGRESSION=0.4180, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5612 MiB, energia GPU=1600 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=1.0090 (classification=0.5662, bbox_regression=0.4428), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=1.0113, LOSS_CLASSIFICATION=0.5667, LOSS_BBOX_REGRESSION=0.4446, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 9 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5596 MiB, energia GPU=1431 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=1.0454 (classification=0.5849, bbox_regression=0.4605), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=0.9732 (classification=0.5342, bbox_regression=0.4390), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=1.0054, LOSS_CLASSIFICATION=0.5701, LOSS_BBOX_REGRESSION=0.4353, BOXES=5768.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 9 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5587 MiB, energia GPU=2453 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=0.7565 (classification=0.3759, bbox_regression=0.3807), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=3.3476 (classification=3.0508, bbox_regression=0.2969), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8930, LOSS_CLASSIFICATION=0.5155, LOSS_BBOX_REGRESSION=0.3776, BOXES=837.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2525 MiB
[RTN] tracker > rodada 9 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2525 MiB, RAM pico=5539 MiB, energia GPU=2349 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=0.7610 (classification=0.3576, bbox_regression=0.4034), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=0.7889 (classification=0.3725, bbox_regression=0.4164), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8616, LOSS_CLASSIFICATION=0.4548, LOSS_BBOX_REGRESSION=0.4068, BOXES=3206.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2641 MiB, RAM pico=5644 MiB, energia GPU=2173 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.03s, RAM pico=5236 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=13.07 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=23, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=14, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=9, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=15, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 9: PRECISION=0.7008, RECALL=0.8954, F1=0.7862, AP_TESE=0.8147, AP_VOC=0.8759, AP50=0.5225, F1_IOU50=0.5997, THRESHOLD=0.5000, PREDICTIONS=391.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8239
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8635 -> 0.8759 na rodada 9; limiar escolhido=0.60
[RTN] fl/srv > rodada 9/30 concluida em 47s; loss_treino=0.9181, F1_val=0.7862, AP_VOC_val=0.8759
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.7435 (classification=0.3526, bbox_regression=0.3909), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7800, LOSS_CLASSIFICATION=0.3755, LOSS_BBOX_REGRESSION=0.4045, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5629 MiB, energia GPU=1577 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=0.9545 (classification=0.5180, bbox_regression=0.4365), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9688, LOSS_CLASSIFICATION=0.5405, LOSS_BBOX_REGRESSION=0.4284, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2588 MiB
[RTN] tracker > rodada 10 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2588 MiB, RAM pico=5574 MiB, energia GPU=1442 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=0.8110 (classification=0.4355, bbox_regression=0.3756), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=0.8255 (classification=0.3995, bbox_regression=0.4260), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9862, LOSS_CLASSIFICATION=0.5595, LOSS_BBOX_REGRESSION=0.4267, BOXES=5783.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2642 MiB
[RTN] tracker > rodada 10 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2642 MiB, RAM pico=5659 MiB, energia GPU=2596 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.8247 (classification=0.4154, bbox_regression=0.4093), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.7025 (classification=0.4181, bbox_regression=0.2844), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7597, LOSS_CLASSIFICATION=0.3927, LOSS_BBOX_REGRESSION=0.3669, BOXES=869.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2521 MiB
[RTN] tracker > rodada 10 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2521 MiB, RAM pico=5615 MiB, energia GPU=2262 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=0.9800 (classification=0.5575, bbox_regression=0.4225), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.5648 (classification=0.2263, bbox_regression=0.3385), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8202, LOSS_CLASSIFICATION=0.4231, LOSS_BBOX_REGRESSION=0.3971, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2642 MiB, RAM pico=5613 MiB, energia GPU=2098 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.03s, RAM pico=5230 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=14.52 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=40, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=22, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=27, acertos(IoU 0.1)=25
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 10: PRECISION=0.7734, RECALL=0.8366, F1=0.8038, AP_TESE=0.7585, AP_VOC=0.8491, AP50=0.4895, F1_IOU50=0.5965, THRESHOLD=0.5000, PREDICTIONS=331.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8038
[RTN] fl/ckpt > sem melhora: AP atual=0.8491, melhor=0.8759 (rodada 9)
[RTN] fl/srv > rodada 10/30 concluida em 47s; loss_treino=0.8619, F1_val=0.8038, AP_VOC_val=0.8491
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.8031 (classification=0.4022, bbox_regression=0.4010), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7682, LOSS_CLASSIFICATION=0.3725, LOSS_BBOX_REGRESSION=0.3956, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2547 MiB, RAM pico=5631 MiB, energia GPU=1568 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=1.2052 (classification=0.7568, bbox_regression=0.4484), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9592, LOSS_CLASSIFICATION=0.5444, LOSS_BBOX_REGRESSION=0.4148, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 11 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5609 MiB, energia GPU=1431 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.9845 (classification=0.5597, bbox_regression=0.4248), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=1.0111 (classification=0.6694, bbox_regression=0.3417), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9729, LOSS_CLASSIFICATION=0.5574, LOSS_BBOX_REGRESSION=0.4155, BOXES=5737.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2636 MiB
[RTN] tracker > rodada 11 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2636 MiB, RAM pico=5633 MiB, energia GPU=2498 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.5873 (classification=0.3036, bbox_regression=0.2837), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=0.9016 (classification=0.5481, bbox_regression=0.3534), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8089, LOSS_CLASSIFICATION=0.4644, LOSS_BBOX_REGRESSION=0.3444, BOXES=791.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 11 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2524 MiB, RAM pico=5581 MiB, energia GPU=2366 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=0.9495 (classification=0.5864, bbox_regression=0.3630), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=0.6446 (classification=0.3097, bbox_regression=0.3350), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8744, LOSS_CLASSIFICATION=0.4832, LOSS_BBOX_REGRESSION=0.3912, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2648 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.8s (9.7s/epoca), VRAM pico=2648 MiB, RAM pico=5611 MiB, energia GPU=2154 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.04s, RAM pico=5233 MiB (+2; modelos em memoria=969 MiB), comunicacao acumulada=15.97 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=33, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=22, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=29, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=27, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 11: PRECISION=0.8156, RECALL=0.8529, F1=0.8339, AP_TESE=0.7768, AP_VOC=0.8712, AP50=0.5614, F1_IOU50=0.6581, THRESHOLD=0.5000, PREDICTIONS=320.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8339
[RTN] fl/ckpt > sem melhora: AP atual=0.8712, melhor=0.8759 (rodada 9)
[RTN] fl/srv > rodada 11/30 concluida em 47s; loss_treino=0.8792, F1_val=0.8339, AP_VOC_val=0.8712
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.7600 (classification=0.3773, bbox_regression=0.3827), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7665, LOSS_CLASSIFICATION=0.3780, LOSS_BBOX_REGRESSION=0.3885, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 12 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5641 MiB, energia GPU=1542 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.9185 (classification=0.5194, bbox_regression=0.3991), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9453, LOSS_CLASSIFICATION=0.5371, LOSS_BBOX_REGRESSION=0.4082, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2588 MiB
[RTN] tracker > rodada 12 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2588 MiB, RAM pico=5565 MiB, energia GPU=1472 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=0.6965 (classification=0.3074, bbox_regression=0.3892), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=0.9430 (classification=0.5171, bbox_regression=0.4260), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9076, LOSS_CLASSIFICATION=0.4984, LOSS_BBOX_REGRESSION=0.4091, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 12 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2638 MiB, RAM pico=5622 MiB, energia GPU=2570 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.5350 (classification=0.2174, bbox_regression=0.3176), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=0.5421 (classification=0.2025, bbox_regression=0.3395), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7950, LOSS_CLASSIFICATION=0.4487, LOSS_BBOX_REGRESSION=0.3464, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 12 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2524 MiB, RAM pico=5625 MiB, energia GPU=2214 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.7269 (classification=0.3251, bbox_regression=0.4018), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=0.8162 (classification=0.4262, bbox_regression=0.3900), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7901, LOSS_CLASSIFICATION=0.4158, LOSS_BBOX_REGRESSION=0.3743, BOXES=3198.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2643 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2643 MiB, RAM pico=5643 MiB, energia GPU=2364 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.04s, RAM pico=5232 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=17.42 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=32, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=21, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=27, acertos(IoU 0.1)=25
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=26, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 12: PRECISION=0.8500, RECALL=0.8333, F1=0.8416, AP_TESE=0.7707, AP_VOC=0.8868, AP50=0.5884, F1_IOU50=0.6700, THRESHOLD=0.5000, PREDICTIONS=300.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8416
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8759 -> 0.8868 na rodada 12; limiar escolhido=0.50
[RTN] fl/srv > rodada 12/30 concluida em 48s; loss_treino=0.8385, F1_val=0.8416, AP_VOC_val=0.8868
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.7358 (classification=0.3595, bbox_regression=0.3763), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7534, LOSS_CLASSIFICATION=0.3679, LOSS_BBOX_REGRESSION=0.3854, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 13 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2548 MiB, RAM pico=5636 MiB, energia GPU=1556 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=0.7362 (classification=0.3570, bbox_regression=0.3792), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9315, LOSS_CLASSIFICATION=0.5329, LOSS_BBOX_REGRESSION=0.3986, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 13 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5629 MiB, energia GPU=1439 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.9383 (classification=0.5198, bbox_regression=0.4185), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.7976 (classification=0.4064, bbox_regression=0.3912), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8804, LOSS_CLASSIFICATION=0.4766, LOSS_BBOX_REGRESSION=0.4038, BOXES=5808.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 13 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2638 MiB, RAM pico=5621 MiB, energia GPU=2486 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=0.9229 (classification=0.5154, bbox_regression=0.4074), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.9396 (classification=0.5848, bbox_regression=0.3548), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7825, LOSS_CLASSIFICATION=0.4413, LOSS_BBOX_REGRESSION=0.3412, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2526 MiB
[RTN] tracker > rodada 13 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2526 MiB, RAM pico=5549 MiB, energia GPU=2213 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.7207 (classification=0.3293, bbox_regression=0.3914), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.7423 (classification=0.3789, bbox_regression=0.3634), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8874, LOSS_CLASSIFICATION=0.5173, LOSS_BBOX_REGRESSION=0.3701, BOXES=3212.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2651 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2651 MiB, RAM pico=5590 MiB, energia GPU=2242 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.04s, RAM pico=5233 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=18.88 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=57, acertos(IoU 0.1)=36
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=15, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 13: PRECISION=0.7473, RECALL=0.9183, F1=0.8240, AP_TESE=0.8447, AP_VOC=0.8929, AP50=0.5874, F1_IOU50=0.6540, THRESHOLD=0.5000, PREDICTIONS=376.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8438
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8868 -> 0.8929 na rodada 13; limiar escolhido=0.55
[RTN] fl/srv > rodada 13/30 concluida em 47s; loss_treino=0.8465, F1_val=0.8240, AP_VOC_val=0.8929
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.7638 (classification=0.3923, bbox_regression=0.3715), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7431, LOSS_CLASSIFICATION=0.3653, LOSS_BBOX_REGRESSION=0.3778, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2547 MiB
[RTN] tracker > rodada 14 cliente 0: treino=7.0s (7.0s/epoca), VRAM pico=2547 MiB, RAM pico=5640 MiB, energia GPU=1626 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=0.7954 (classification=0.4291, bbox_regression=0.3663), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8976, LOSS_CLASSIFICATION=0.5048, LOSS_BBOX_REGRESSION=0.3928, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2591 MiB
[RTN] tracker > rodada 14 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2591 MiB, RAM pico=5548 MiB, energia GPU=1449 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.8057 (classification=0.4046, bbox_regression=0.4011), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=0.8287 (classification=0.4333, bbox_regression=0.3954), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8766, LOSS_CLASSIFICATION=0.4767, LOSS_BBOX_REGRESSION=0.3999, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2636 MiB
[RTN] tracker > rodada 14 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2636 MiB, RAM pico=5611 MiB, energia GPU=2490 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=0.9187 (classification=0.5184, bbox_regression=0.4003), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.5193 (classification=0.2220, bbox_regression=0.2973), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.6924, LOSS_CLASSIFICATION=0.3496, LOSS_BBOX_REGRESSION=0.3428, BOXES=825.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2526 MiB
[RTN] tracker > rodada 14 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2526 MiB, RAM pico=5543 MiB, energia GPU=2264 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.5493 (classification=0.2810, bbox_regression=0.2683), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.7224 (classification=0.3275, bbox_regression=0.3949), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7296, LOSS_CLASSIFICATION=0.3627, LOSS_BBOX_REGRESSION=0.3669, BOXES=3232.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2648 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2648 MiB, RAM pico=5669 MiB, energia GPU=2197 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.04s, RAM pico=5237 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=20.33 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 14: PRECISION=0.7692, RECALL=0.8824, F1=0.8219, AP_TESE=0.8183, AP_VOC=0.8894, AP50=0.6628, F1_IOU50=0.7032, THRESHOLD=0.5000, PREDICTIONS=351.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8419
[RTN] fl/ckpt > sem melhora: AP atual=0.8894, melhor=0.8929 (rodada 13)
[RTN] fl/srv > rodada 14/30 concluida em 47s; loss_treino=0.7828, F1_val=0.8219, AP_VOC_val=0.8894
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.7112 (classification=0.3431, bbox_regression=0.3680), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7422, LOSS_CLASSIFICATION=0.3666, LOSS_BBOX_REGRESSION=0.3756, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2548 MiB, RAM pico=5653 MiB, energia GPU=1456 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.7626 (classification=0.3824, bbox_regression=0.3802), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8865, LOSS_CLASSIFICATION=0.4988, LOSS_BBOX_REGRESSION=0.3877, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2586 MiB
[RTN] tracker > rodada 15 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2586 MiB, RAM pico=5664 MiB, energia GPU=1313 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=0.9529 (classification=0.5471, bbox_regression=0.4058), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=1.2778 (classification=0.8711, bbox_regression=0.4067), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8945, LOSS_CLASSIFICATION=0.4986, LOSS_BBOX_REGRESSION=0.3959, BOXES=5792.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2640 MiB
[RTN] tracker > rodada 15 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2640 MiB, RAM pico=5618 MiB, energia GPU=2465 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=0.6746 (classification=0.3338, bbox_regression=0.3409), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.8509 (classification=0.4961, bbox_regression=0.3548), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7021, LOSS_CLASSIFICATION=0.3677, LOSS_BBOX_REGRESSION=0.3345, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2526 MiB
[RTN] tracker > rodada 15 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2526 MiB, RAM pico=5630 MiB, energia GPU=2180 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.6987 (classification=0.3388, bbox_regression=0.3599), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.6672 (classification=0.3057, bbox_regression=0.3615), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7046, LOSS_CLASSIFICATION=0.3405, LOSS_BBOX_REGRESSION=0.3642, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2647 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2647 MiB, RAM pico=5643 MiB, energia GPU=2138 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.04s, RAM pico=5236 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=21.78 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=35, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 15: PRECISION=0.7954, RECALL=0.9020, F1=0.8453, AP_TESE=0.8413, AP_VOC=0.9145, AP50=0.6421, F1_IOU50=0.6983, THRESHOLD=0.5000, PREDICTIONS=347.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8490
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8929 -> 0.9145 na rodada 15; limiar escolhido=0.55
[RTN] fl/srv > rodada 15/30 concluida em 46s; loss_treino=0.7824, F1_val=0.8453, AP_VOC_val=0.9145
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.7303 (classification=0.3588, bbox_regression=0.3715), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7453, LOSS_CLASSIFICATION=0.3708, LOSS_BBOX_REGRESSION=0.3745, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2548 MiB, RAM pico=5644 MiB, energia GPU=1382 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.8952 (classification=0.4932, bbox_regression=0.4020), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8822, LOSS_CLASSIFICATION=0.5007, LOSS_BBOX_REGRESSION=0.3815, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 16 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5597 MiB, energia GPU=1135 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=0.9092 (classification=0.5165, bbox_regression=0.3927), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8627 (classification=0.4594, bbox_regression=0.4033), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8526, LOSS_CLASSIFICATION=0.4613, LOSS_BBOX_REGRESSION=0.3913, BOXES=5785.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 16 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2639 MiB, RAM pico=5615 MiB, energia GPU=2122 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=1.1926 (classification=0.8147, bbox_regression=0.3779), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.6947 (classification=0.3590, bbox_regression=0.3357), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8026, LOSS_CLASSIFICATION=0.4732, LOSS_BBOX_REGRESSION=0.3294, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2526 MiB
[RTN] tracker > rodada 16 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2526 MiB, RAM pico=5562 MiB, energia GPU=1955 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.8182 (classification=0.4696, bbox_regression=0.3486), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.7273 (classification=0.3624, bbox_regression=0.3649), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8922, LOSS_CLASSIFICATION=0.5333, LOSS_BBOX_REGRESSION=0.3589, BOXES=3223.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2642 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2642 MiB, RAM pico=5620 MiB, energia GPU=1719 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.05s, RAM pico=5239 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=23.23 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 16: PRECISION=0.7800, RECALL=0.8922, F1=0.8323, AP_TESE=0.8304, AP_VOC=0.9038, AP50=0.6374, F1_IOU50=0.6799, THRESHOLD=0.5000, PREDICTIONS=350.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8502
[RTN] fl/ckpt > sem melhora: AP atual=0.9038, melhor=0.9145 (rodada 15)
[RTN] fl/srv > rodada 16/30 concluida em 47s; loss_treino=0.8374, F1_val=0.8323, AP_VOC_val=0.9038
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.7278 (classification=0.3697, bbox_regression=0.3581), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7257, LOSS_CLASSIFICATION=0.3544, LOSS_BBOX_REGRESSION=0.3713, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 17 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5643 MiB, energia GPU=1261 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=0.9279 (classification=0.5398, bbox_regression=0.3881), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.9234, LOSS_CLASSIFICATION=0.5439, LOSS_BBOX_REGRESSION=0.3795, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 17 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5636 MiB, energia GPU=1416 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.7870 (classification=0.3936, bbox_regression=0.3935), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=0.9787 (classification=0.5589, bbox_regression=0.4198), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8737, LOSS_CLASSIFICATION=0.4875, LOSS_BBOX_REGRESSION=0.3862, BOXES=5729.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 17 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5610 MiB, energia GPU=2386 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.7312 (classification=0.3670, bbox_regression=0.3641), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=0.6086 (classification=0.2759, bbox_regression=0.3327), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.6477, LOSS_CLASSIFICATION=0.3218, LOSS_BBOX_REGRESSION=0.3260, BOXES=823.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2525 MiB
[RTN] tracker > rodada 17 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2525 MiB, RAM pico=5526 MiB, energia GPU=2217 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.6604 (classification=0.3077, bbox_regression=0.3528), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.6296 (classification=0.3079, bbox_regression=0.3217), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7174, LOSS_CLASSIFICATION=0.3553, LOSS_BBOX_REGRESSION=0.3621, BOXES=3215.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2646 MiB
[RTN] tracker > rodada 17 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2646 MiB, RAM pico=5582 MiB, energia GPU=2144 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.03s, RAM pico=5237 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=24.68 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=28, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 17: PRECISION=0.8006, RECALL=0.8922, F1=0.8439, AP_TESE=0.8260, AP_VOC=0.8986, AP50=0.6474, F1_IOU50=0.6955, THRESHOLD=0.5000, PREDICTIONS=341.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8475
[RTN] fl/ckpt > sem melhora: AP atual=0.8986, melhor=0.9145 (rodada 15)
[RTN] fl/srv > rodada 17/30 concluida em 45s; loss_treino=0.7696, F1_val=0.8439, AP_VOC_val=0.8986
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.8259 (classification=0.4371, bbox_regression=0.3887), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7317, LOSS_CLASSIFICATION=0.3618, LOSS_BBOX_REGRESSION=0.3699, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 18 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2550 MiB, RAM pico=5652 MiB, energia GPU=1513 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=0.8906 (classification=0.5271, bbox_regression=0.3635), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8689, LOSS_CLASSIFICATION=0.4917, LOSS_BBOX_REGRESSION=0.3772, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 18 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2593 MiB, RAM pico=5602 MiB, energia GPU=1405 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.7900 (classification=0.4085, bbox_regression=0.3815), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.9188 (classification=0.5139, bbox_regression=0.4049), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8452, LOSS_CLASSIFICATION=0.4590, LOSS_BBOX_REGRESSION=0.3862, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2637 MiB
[RTN] tracker > rodada 18 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2637 MiB, RAM pico=5580 MiB, energia GPU=2429 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.6777 (classification=0.3631, bbox_regression=0.3146), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.8053 (classification=0.4584, bbox_regression=0.3469), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7041, LOSS_CLASSIFICATION=0.3784, LOSS_BBOX_REGRESSION=0.3258, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2530 MiB
[RTN] tracker > rodada 18 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2530 MiB, RAM pico=5644 MiB, energia GPU=2399 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=0.7347 (classification=0.3739, bbox_regression=0.3608), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.7470 (classification=0.3695, bbox_regression=0.3775), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8118, LOSS_CLASSIFICATION=0.4567, LOSS_BBOX_REGRESSION=0.3551, BOXES=3214.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2643 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2643 MiB, RAM pico=5604 MiB, energia GPU=2166 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.03s, RAM pico=5238 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=26.14 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 18: PRECISION=0.7784, RECALL=0.9183, F1=0.8426, AP_TESE=0.8446, AP_VOC=0.9045, AP50=0.6781, F1_IOU50=0.7046, THRESHOLD=0.5000, PREDICTIONS=361.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8426
[RTN] fl/ckpt > sem melhora: AP atual=0.9045, melhor=0.9145 (rodada 15)
[RTN] fl/srv > rodada 18/30 concluida em 46s; loss_treino=0.7903, F1_val=0.8426, AP_VOC_val=0.9045
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.6783 (classification=0.3191, bbox_regression=0.3593), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7284, LOSS_CLASSIFICATION=0.3597, LOSS_BBOX_REGRESSION=0.3687, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5648 MiB, energia GPU=1544 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=0.8587 (classification=0.4706, bbox_regression=0.3881), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8768, LOSS_CLASSIFICATION=0.5011, LOSS_BBOX_REGRESSION=0.3757, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2595 MiB
[RTN] tracker > rodada 19 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2595 MiB, RAM pico=5635 MiB, energia GPU=1423 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=0.7566 (classification=0.3697, bbox_regression=0.3869), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.7792 (classification=0.4033, bbox_regression=0.3759), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8390, LOSS_CLASSIFICATION=0.4543, LOSS_BBOX_REGRESSION=0.3846, BOXES=5759.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2643 MiB
[RTN] tracker > rodada 19 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2643 MiB, RAM pico=5629 MiB, energia GPU=2371 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=0.8047 (classification=0.4174, bbox_regression=0.3873), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.9281 (classification=0.5770, bbox_regression=0.3511), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7238, LOSS_CLASSIFICATION=0.4002, LOSS_BBOX_REGRESSION=0.3236, BOXES=819.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2522 MiB
[RTN] tracker > rodada 19 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2522 MiB, RAM pico=5635 MiB, energia GPU=2311 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.8149 (classification=0.4375, bbox_regression=0.3775), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.6668 (classification=0.2893, bbox_regression=0.3775), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7400, LOSS_CLASSIFICATION=0.3826, LOSS_BBOX_REGRESSION=0.3575, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2639 MiB
[RTN] tracker > rodada 19 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2639 MiB, RAM pico=5618 MiB, energia GPU=2294 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.04s, RAM pico=5237 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=27.59 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=45, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=56, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 19: PRECISION=0.7649, RECALL=0.9248, F1=0.8373, AP_TESE=0.8582, AP_VOC=0.9050, AP50=0.6492, F1_IOU50=0.6923, THRESHOLD=0.5000, PREDICTIONS=370.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8604
[RTN] fl/ckpt > sem melhora: AP atual=0.9050, melhor=0.9145 (rodada 15)
[RTN] fl/srv > rodada 19/30 concluida em 46s; loss_treino=0.7780, F1_val=0.8373, AP_VOC_val=0.9050
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.6725 (classification=0.3086, bbox_regression=0.3639), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7246, LOSS_CLASSIFICATION=0.3563, LOSS_BBOX_REGRESSION=0.3683, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2546 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2546 MiB, RAM pico=5639 MiB, energia GPU=1556 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.8125 (classification=0.4402, bbox_regression=0.3722), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8607, LOSS_CLASSIFICATION=0.4873, LOSS_BBOX_REGRESSION=0.3734, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2588 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2588 MiB, RAM pico=5650 MiB, energia GPU=1404 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.7561 (classification=0.4161, bbox_regression=0.3400), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.7931 (classification=0.4088, bbox_regression=0.3842), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8568, LOSS_CLASSIFICATION=0.4756, LOSS_BBOX_REGRESSION=0.3813, BOXES=5737.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2640 MiB
[RTN] tracker > rodada 20 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2640 MiB, RAM pico=5554 MiB, energia GPU=2445 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.4939 (classification=0.2024, bbox_regression=0.2915), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.7399 (classification=0.3750, bbox_regression=0.3649), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8278, LOSS_CLASSIFICATION=0.5141, LOSS_BBOX_REGRESSION=0.3136, BOXES=889.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 20 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5620 MiB, energia GPU=2341 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.7490 (classification=0.3879, bbox_regression=0.3611), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.7967 (classification=0.4452, bbox_regression=0.3516), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7383, LOSS_CLASSIFICATION=0.3852, LOSS_BBOX_REGRESSION=0.3532, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2641 MiB, RAM pico=5588 MiB, energia GPU=2277 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.03s, RAM pico=5235 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=29.04 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=50, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=56, acertos(IoU 0.1)=36
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=42, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 20: PRECISION=0.7359, RECALL=0.9379, F1=0.8247, AP_TESE=0.8711, AP_VOC=0.9147, AP50=0.6526, F1_IOU50=0.6810, THRESHOLD=0.5000, PREDICTIONS=390.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8581
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9145 -> 0.9147 na rodada 20; limiar escolhido=0.65
[RTN] fl/srv > rodada 20/30 concluida em 47s; loss_treino=0.8041, F1_val=0.8247, AP_VOC_val=0.9147
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.6250 (classification=0.2833, bbox_regression=0.3417), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7219, LOSS_CLASSIFICATION=0.3552, LOSS_BBOX_REGRESSION=0.3667, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5656 MiB, energia GPU=1650 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=1.0444 (classification=0.6619, bbox_regression=0.3824), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8686, LOSS_CLASSIFICATION=0.4945, LOSS_BBOX_REGRESSION=0.3742, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2590 MiB
[RTN] tracker > rodada 21 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5646 MiB, energia GPU=1385 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.6634 (classification=0.2979, bbox_regression=0.3655), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=0.8376 (classification=0.4598, bbox_regression=0.3778), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8320, LOSS_CLASSIFICATION=0.4548, LOSS_BBOX_REGRESSION=0.3771, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2642 MiB
[RTN] tracker > rodada 21 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2642 MiB, RAM pico=5629 MiB, energia GPU=2501 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.6671 (classification=0.3009, bbox_regression=0.3662), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=1.3796 (classification=0.9759, bbox_regression=0.4036), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8462, LOSS_CLASSIFICATION=0.5187, LOSS_BBOX_REGRESSION=0.3275, BOXES=856.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2522 MiB
[RTN] tracker > rodada 21 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5584 MiB, energia GPU=2333 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.6854 (classification=0.3344, bbox_regression=0.3510), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=0.6078 (classification=0.2571, bbox_regression=0.3507), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8262, LOSS_CLASSIFICATION=0.4739, LOSS_BBOX_REGRESSION=0.3524, BOXES=3179.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2652 MiB, RAM pico=5610 MiB, energia GPU=2236 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.04s, RAM pico=5251 MiB (+14; modelos em memoria=969 MiB), comunicacao acumulada=30.49 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 21: PRECISION=0.8094, RECALL=0.9020, F1=0.8532, AP_TESE=0.8502, AP_VOC=0.9159, AP50=0.6763, F1_IOU50=0.7172, THRESHOLD=0.5000, PREDICTIONS=341.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8576
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9147 -> 0.9159 na rodada 21; limiar escolhido=0.60
[RTN] fl/srv > rodada 21/30 concluida em 47s; loss_treino=0.8224, F1_val=0.8532, AP_VOC_val=0.9159
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.7838 (classification=0.4135, bbox_regression=0.3704), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7245, LOSS_CLASSIFICATION=0.3586, LOSS_BBOX_REGRESSION=0.3659, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 22 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5647 MiB, energia GPU=1546 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.8042 (classification=0.4468, bbox_regression=0.3574), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8563, LOSS_CLASSIFICATION=0.4853, LOSS_BBOX_REGRESSION=0.3710, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2587 MiB
[RTN] tracker > rodada 22 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2587 MiB, RAM pico=5666 MiB, energia GPU=1408 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.9296 (classification=0.5475, bbox_regression=0.3821), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.7605 (classification=0.3756, bbox_regression=0.3849), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8257, LOSS_CLASSIFICATION=0.4469, LOSS_BBOX_REGRESSION=0.3788, BOXES=5812.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2641 MiB
[RTN] tracker > rodada 22 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2641 MiB, RAM pico=5582 MiB, energia GPU=2505 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.5402 (classification=0.2015, bbox_regression=0.3387), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=1.5528 (classification=1.2748, bbox_regression=0.2781), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6446, LOSS_CLASSIFICATION=0.3331, LOSS_BBOX_REGRESSION=0.3115, BOXES=811.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2519 MiB
[RTN] tracker > rodada 22 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2519 MiB, RAM pico=5609 MiB, energia GPU=2249 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.7268 (classification=0.3682, bbox_regression=0.3586), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=0.5749 (classification=0.2648, bbox_regression=0.3101), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8075, LOSS_CLASSIFICATION=0.4587, LOSS_BBOX_REGRESSION=0.3488, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2638 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2638 MiB, RAM pico=5623 MiB, energia GPU=2214 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.04s, RAM pico=5249 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=31.94 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 22: PRECISION=0.7893, RECALL=0.9183, F1=0.8489, AP_TESE=0.8518, AP_VOC=0.9155, AP50=0.6487, F1_IOU50=0.7009, THRESHOLD=0.5000, PREDICTIONS=356.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8703
[RTN] fl/ckpt > sem melhora: AP atual=0.9155, melhor=0.9159 (rodada 21)
[RTN] fl/srv > rodada 22/30 concluida em 46s; loss_treino=0.7675, F1_val=0.8489, AP_VOC_val=0.9155
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.6408 (classification=0.2884, bbox_regression=0.3524), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7190, LOSS_CLASSIFICATION=0.3512, LOSS_BBOX_REGRESSION=0.3678, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5671 MiB, energia GPU=1523 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.9261 (classification=0.5314, bbox_regression=0.3946), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8526, LOSS_CLASSIFICATION=0.4811, LOSS_BBOX_REGRESSION=0.3714, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 23 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5658 MiB, energia GPU=1378 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.8587 (classification=0.4777, bbox_regression=0.3810), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.8095 (classification=0.4014, bbox_regression=0.4082), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.9128, LOSS_CLASSIFICATION=0.5343, LOSS_BBOX_REGRESSION=0.3785, BOXES=5803.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2637 MiB
[RTN] tracker > rodada 23 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2637 MiB, RAM pico=5640 MiB, energia GPU=2468 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.6166 (classification=0.3662, bbox_regression=0.2505), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.4870 (classification=0.1754, bbox_regression=0.3116), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6676, LOSS_CLASSIFICATION=0.3428, LOSS_BBOX_REGRESSION=0.3248, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 23 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5601 MiB, energia GPU=2377 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.6551 (classification=0.3000, bbox_regression=0.3551), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.5941 (classification=0.2621, bbox_regression=0.3320), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7199, LOSS_CLASSIFICATION=0.3676, LOSS_BBOX_REGRESSION=0.3524, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2644 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2644 MiB, RAM pico=5623 MiB, energia GPU=2209 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.04s, RAM pico=5251 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=33.40 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=35
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 23: PRECISION=0.7824, RECALL=0.9281, F1=0.8490, AP_TESE=0.8653, AP_VOC=0.9114, AP50=0.6801, F1_IOU50=0.7115, THRESHOLD=0.5000, PREDICTIONS=363.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8590
[RTN] fl/ckpt > sem melhora: AP atual=0.9114, melhor=0.9159 (rodada 21)
[RTN] fl/srv > rodada 23/30 concluida em 46s; loss_treino=0.7741, F1_val=0.8490, AP_VOC_val=0.9114
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.6689 (classification=0.3230, bbox_regression=0.3459), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7164, LOSS_CLASSIFICATION=0.3521, LOSS_BBOX_REGRESSION=0.3643, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5642 MiB, energia GPU=1459 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.7754 (classification=0.4225, bbox_regression=0.3529), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8609, LOSS_CLASSIFICATION=0.4930, LOSS_BBOX_REGRESSION=0.3679, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2592 MiB
[RTN] tracker > rodada 24 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2592 MiB, RAM pico=5647 MiB, energia GPU=1439 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.8360 (classification=0.4583, bbox_regression=0.3777), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.8851 (classification=0.4864, bbox_regression=0.3987), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8528, LOSS_CLASSIFICATION=0.4720, LOSS_BBOX_REGRESSION=0.3808, BOXES=5791.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2641 MiB
[RTN] tracker > rodada 24 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2641 MiB, RAM pico=5583 MiB, energia GPU=2560 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=1.0022 (classification=0.7559, bbox_regression=0.2463), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.3785 (classification=0.1690, bbox_regression=0.2095), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6852, LOSS_CLASSIFICATION=0.3739, LOSS_BBOX_REGRESSION=0.3113, BOXES=852.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2522 MiB
[RTN] tracker > rodada 24 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5629 MiB, energia GPU=2367 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.7279 (classification=0.3634, bbox_regression=0.3645), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.6405 (classification=0.3115, bbox_regression=0.3290), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7038, LOSS_CLASSIFICATION=0.3582, LOSS_BBOX_REGRESSION=0.3456, BOXES=3221.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2648 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2648 MiB, RAM pico=5619 MiB, energia GPU=2280 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.04s, RAM pico=5249 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=34.85 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 24: PRECISION=0.7875, RECALL=0.9085, F1=0.8437, AP_TESE=0.8549, AP_VOC=0.9186, AP50=0.6666, F1_IOU50=0.6980, THRESHOLD=0.5000, PREDICTIONS=353.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8557
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9159 -> 0.9186 na rodada 24; limiar escolhido=0.60
[RTN] fl/srv > rodada 24/30 concluida em 47s; loss_treino=0.7603, F1_val=0.8437, AP_VOC_val=0.9186
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.7126 (classification=0.3498, bbox_regression=0.3628), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7204, LOSS_CLASSIFICATION=0.3550, LOSS_BBOX_REGRESSION=0.3654, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2548 MiB, RAM pico=5628 MiB, energia GPU=1458 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7572 (classification=0.4031, bbox_regression=0.3541), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8665, LOSS_CLASSIFICATION=0.4937, LOSS_BBOX_REGRESSION=0.3727, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 25 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2589 MiB, RAM pico=5605 MiB, energia GPU=1431 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.9356 (classification=0.5373, bbox_regression=0.3983), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8098 (classification=0.4285, bbox_regression=0.3813), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8356, LOSS_CLASSIFICATION=0.4550, LOSS_BBOX_REGRESSION=0.3807, BOXES=5773.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2640 MiB
[RTN] tracker > rodada 25 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2640 MiB, RAM pico=5595 MiB, energia GPU=2561 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=1.2596 (classification=1.0272, bbox_regression=0.2324), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.6367 (classification=0.2736, bbox_regression=0.3631), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6707, LOSS_CLASSIFICATION=0.3501, LOSS_BBOX_REGRESSION=0.3206, BOXES=829.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2521 MiB
[RTN] tracker > rodada 25 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2521 MiB, RAM pico=5591 MiB, energia GPU=2313 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.7594 (classification=0.3734, bbox_regression=0.3860), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.7529 (classification=0.3886, bbox_regression=0.3643), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6973, LOSS_CLASSIFICATION=0.3521, LOSS_BBOX_REGRESSION=0.3453, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.9s (9.9s/epoca), VRAM pico=2641 MiB, RAM pico=5566 MiB, energia GPU=2262 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.05s, RAM pico=5238 MiB (+42; modelos em memoria=969 MiB), comunicacao acumulada=36.30 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=35
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 25: PRECISION=0.7927, RECALL=0.9248, F1=0.8537, AP_TESE=0.8712, AP_VOC=0.9170, AP50=0.6692, F1_IOU50=0.7059, THRESHOLD=0.5000, PREDICTIONS=357.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8652
[RTN] fl/ckpt > sem melhora: AP atual=0.9170, melhor=0.9186 (rodada 24)
[RTN] fl/srv > rodada 25/30 concluida em 47s; loss_treino=0.7524, F1_val=0.8537, AP_VOC_val=0.9170
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.7585 (classification=0.4032, bbox_regression=0.3553), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7308, LOSS_CLASSIFICATION=0.3635, LOSS_BBOX_REGRESSION=0.3673, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 26 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2548 MiB, RAM pico=5674 MiB, energia GPU=1527 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.8462 (classification=0.4884, bbox_regression=0.3578), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8553, LOSS_CLASSIFICATION=0.4834, LOSS_BBOX_REGRESSION=0.3719, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2594 MiB
[RTN] tracker > rodada 26 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2594 MiB, RAM pico=5652 MiB, energia GPU=1416 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.8364 (classification=0.4421, bbox_regression=0.3942), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.8059 (classification=0.4444, bbox_regression=0.3615), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8202, LOSS_CLASSIFICATION=0.4445, LOSS_BBOX_REGRESSION=0.3757, BOXES=5801.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2641 MiB
[RTN] tracker > rodada 26 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2641 MiB, RAM pico=5574 MiB, energia GPU=2504 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.5143 (classification=0.2672, bbox_regression=0.2471), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.7028 (classification=0.3637, bbox_regression=0.3391), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6184, LOSS_CLASSIFICATION=0.3024, LOSS_BBOX_REGRESSION=0.3160, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2527 MiB
[RTN] tracker > rodada 26 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2527 MiB, RAM pico=5642 MiB, energia GPU=2367 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.6769 (classification=0.3393, bbox_regression=0.3377), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.5957 (classification=0.2579, bbox_regression=0.3378), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6818, LOSS_CLASSIFICATION=0.3385, LOSS_BBOX_REGRESSION=0.3433, BOXES=3195.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2645 MiB
[RTN] tracker > rodada 26 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2645 MiB, RAM pico=5620 MiB, energia GPU=2126 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.04s, RAM pico=5239 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=37.75 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 26: PRECISION=0.7824, RECALL=0.9281, F1=0.8490, AP_TESE=0.8679, AP_VOC=0.9194, AP50=0.6763, F1_IOU50=0.7055, THRESHOLD=0.5000, PREDICTIONS=363.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8604
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9186 -> 0.9194 na rodada 26; limiar escolhido=0.60
[RTN] fl/srv > rodada 26/30 concluida em 46s; loss_treino=0.7327, F1_val=0.8490, AP_VOC_val=0.9194
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.7181 (classification=0.3585, bbox_regression=0.3595), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7223, LOSS_CLASSIFICATION=0.3570, LOSS_BBOX_REGRESSION=0.3653, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5668 MiB, energia GPU=1613 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8341 (classification=0.4831, bbox_regression=0.3510), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8650, LOSS_CLASSIFICATION=0.4946, LOSS_BBOX_REGRESSION=0.3704, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 27 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5615 MiB, energia GPU=1482 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.7971 (classification=0.4262, bbox_regression=0.3709), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=0.7591 (classification=0.3922, bbox_regression=0.3669), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8264, LOSS_CLASSIFICATION=0.4451, LOSS_BBOX_REGRESSION=0.3813, BOXES=5782.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2636 MiB
[RTN] tracker > rodada 27 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2636 MiB, RAM pico=5640 MiB, energia GPU=2508 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.6719 (classification=0.3385, bbox_regression=0.3334), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=1.0055 (classification=0.6795, bbox_regression=0.3260), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6237, LOSS_CLASSIFICATION=0.3002, LOSS_BBOX_REGRESSION=0.3234, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2528 MiB
[RTN] tracker > rodada 27 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2528 MiB, RAM pico=5589 MiB, energia GPU=2356 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.6958 (classification=0.3052, bbox_regression=0.3905), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.5786 (classification=0.2518, bbox_regression=0.3269), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6856, LOSS_CLASSIFICATION=0.3338, LOSS_BBOX_REGRESSION=0.3518, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 27 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2641 MiB, RAM pico=5557 MiB, energia GPU=2169 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.05s, RAM pico=5234 MiB (+44; modelos em memoria=969 MiB), comunicacao acumulada=39.20 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 27: PRECISION=0.7839, RECALL=0.9248, F1=0.8486, AP_TESE=0.8653, AP_VOC=0.9180, AP50=0.6435, F1_IOU50=0.6927, THRESHOLD=0.5000, PREDICTIONS=361.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8553
[RTN] fl/ckpt > sem melhora: AP atual=0.9180, melhor=0.9194 (rodada 26)
[RTN] fl/srv > rodada 27/30 concluida em 47s; loss_treino=0.7364, F1_val=0.8486, AP_VOC_val=0.9180
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7204 (classification=0.3547, bbox_regression=0.3657), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7297, LOSS_CLASSIFICATION=0.3621, LOSS_BBOX_REGRESSION=0.3676, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5679 MiB, energia GPU=1544 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.9323 (classification=0.5624, bbox_regression=0.3699), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8701, LOSS_CLASSIFICATION=0.4965, LOSS_BBOX_REGRESSION=0.3737, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2588 MiB
[RTN] tracker > rodada 28 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2588 MiB, RAM pico=5700 MiB, energia GPU=1444 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.7443 (classification=0.3901, bbox_regression=0.3542), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.7490 (classification=0.3834, bbox_regression=0.3656), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8184, LOSS_CLASSIFICATION=0.4407, LOSS_BBOX_REGRESSION=0.3778, BOXES=5781.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2639 MiB
[RTN] tracker > rodada 28 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2639 MiB, RAM pico=5605 MiB, energia GPU=2639 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.8817 (classification=0.5212, bbox_regression=0.3605), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.5554 (classification=0.2424, bbox_regression=0.3131), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7073, LOSS_CLASSIFICATION=0.3841, LOSS_BBOX_REGRESSION=0.3232, BOXES=896.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2525 MiB
[RTN] tracker > rodada 28 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2525 MiB, RAM pico=5634 MiB, energia GPU=2310 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=0.6966 (classification=0.3264, bbox_regression=0.3702), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.7233 (classification=0.3621, bbox_regression=0.3612), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7228, LOSS_CLASSIFICATION=0.3785, LOSS_BBOX_REGRESSION=0.3442, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2651 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2651 MiB, RAM pico=5647 MiB, energia GPU=2102 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.04s, RAM pico=5235 MiB (+5; modelos em memoria=969 MiB), comunicacao acumulada=40.66 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 28: PRECISION=0.7851, RECALL=0.9314, F1=0.8520, AP_TESE=0.8656, AP_VOC=0.9153, AP50=0.6732, F1_IOU50=0.7085, THRESHOLD=0.5000, PREDICTIONS=363.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8567
[RTN] fl/ckpt > sem melhora: AP atual=0.9153, melhor=0.9194 (rodada 26)
[RTN] fl/srv > rodada 28/30 concluida em 47s; loss_treino=0.7644, F1_val=0.8520, AP_VOC_val=0.9153
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.7323 (classification=0.3782, bbox_regression=0.3541), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7203, LOSS_CLASSIFICATION=0.3550, LOSS_BBOX_REGRESSION=0.3653, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2547 MiB
[RTN] tracker > rodada 29 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2547 MiB, RAM pico=5682 MiB, energia GPU=1590 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=0.7459 (classification=0.3779, bbox_regression=0.3680), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8687, LOSS_CLASSIFICATION=0.4950, LOSS_BBOX_REGRESSION=0.3736, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2588 MiB
[RTN] tracker > rodada 29 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5646 MiB, energia GPU=1432 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.9142 (classification=0.5355, bbox_regression=0.3787), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.6088 (classification=0.2663, bbox_regression=0.3425), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8181, LOSS_CLASSIFICATION=0.4396, LOSS_BBOX_REGRESSION=0.3785, BOXES=5769.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2643 MiB
[RTN] tracker > rodada 29 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2643 MiB, RAM pico=5658 MiB, energia GPU=2562 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=0.3775 (classification=0.1762, bbox_regression=0.2013), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.6809 (classification=0.3517, bbox_regression=0.3292), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7275, LOSS_CLASSIFICATION=0.4040, LOSS_BBOX_REGRESSION=0.3234, BOXES=871.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2519 MiB
[RTN] tracker > rodada 29 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2519 MiB, RAM pico=5645 MiB, energia GPU=2377 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.6987 (classification=0.3428, bbox_regression=0.3560), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.6252 (classification=0.3065, bbox_regression=0.3186), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7598, LOSS_CLASSIFICATION=0.4147, LOSS_BBOX_REGRESSION=0.3452, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 29 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2652 MiB, RAM pico=5656 MiB, energia GPU=2168 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.04s, RAM pico=5244 MiB (+7; modelos em memoria=969 MiB), comunicacao acumulada=42.11 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 29: PRECISION=0.7877, RECALL=0.9216, F1=0.8494, AP_TESE=0.8647, AP_VOC=0.9178, AP50=0.6619, F1_IOU50=0.7048, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8603
[RTN] fl/ckpt > sem melhora: AP atual=0.9178, melhor=0.9194 (rodada 26)
[RTN] fl/srv > rodada 29/30 concluida em 47s; loss_treino=0.7757, F1_val=0.8494, AP_VOC_val=0.9178
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.6947 (classification=0.3253, bbox_regression=0.3694), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7306, LOSS_CLASSIFICATION=0.3636, LOSS_BBOX_REGRESSION=0.3670, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 30 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2550 MiB, RAM pico=5689 MiB, energia GPU=1603 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9541 (classification=0.5731, bbox_regression=0.3809), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8797, LOSS_CLASSIFICATION=0.5066, LOSS_BBOX_REGRESSION=0.3732, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 30 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2589 MiB, RAM pico=5669 MiB, energia GPU=1428 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.9605 (classification=0.5560, bbox_regression=0.4046), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.7494 (classification=0.3870, bbox_regression=0.3623), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8335, LOSS_CLASSIFICATION=0.4586, LOSS_BBOX_REGRESSION=0.3749, BOXES=5740.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2642 MiB
[RTN] tracker > rodada 30 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2642 MiB, RAM pico=5663 MiB, energia GPU=2522 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.6211 (classification=0.2916, bbox_regression=0.3295), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.4632 (classification=0.1835, bbox_regression=0.2796), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6562, LOSS_CLASSIFICATION=0.3362, LOSS_BBOX_REGRESSION=0.3200, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2529 MiB
[RTN] tracker > rodada 30 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2529 MiB, RAM pico=5581 MiB, energia GPU=2338 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.5524 (classification=0.2197, bbox_regression=0.3327), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.8239 (classification=0.4326, bbox_regression=0.3912), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7522, LOSS_CLASSIFICATION=0.4051, LOSS_BBOX_REGRESSION=0.3470, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2652 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2652 MiB, RAM pico=5633 MiB, energia GPU=2301 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.04s, RAM pico=5245 MiB (+2; modelos em memoria=969 MiB), comunicacao acumulada=43.56 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 30: PRECISION=0.7893, RECALL=0.9183, F1=0.8489, AP_TESE=0.8625, AP_VOC=0.9243, AP50=0.6582, F1_IOU50=0.7039, THRESHOLD=0.5000, PREDICTIONS=356.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8535
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9194 -> 0.9243 na rodada 30; limiar escolhido=0.55
[RTN] fl/srv > rodada 30/30 concluida em 48s; loss_treino=0.7640, F1_val=0.8489, AP_VOC_val=0.9243
[RTN] OK: treino federado (fedbn) | 1409.7s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 30 com limiar 0.55
[RTN] rtn/aval > teste c0 1/2: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c0 2/2: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c1 1/4: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=41, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste c1 2/4: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste c1 3/4: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > teste c1 4/4: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste c2 1/7: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=43, acertos(IoU 0.1)=32
[RTN] rtn/aval > teste c2 2/7: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=17, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste c2 3/7: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=32, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste c2 4/7: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=52, acertos(IoU 0.1)=40
[RTN] rtn/aval > teste c2 5/7: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=56, acertos(IoU 0.1)=41
[RTN] rtn/aval > teste c2 6/7: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c2 7/7: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=27, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste c3 1/12: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste c3 2/12: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c3 3/12: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 4/12: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=17, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste c3 5/12: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c3 6/12: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 7/12: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c3 8/12: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste c3 9/12: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 10/12: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste c3 11/12: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste c3 12/12: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste c4 1/15: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste c4 2/15: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste c4 3/15: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste c4 4/15: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste c4 5/15: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste c4 6/15: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c4 7/15: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=20, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste c4 8/15: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste c4 9/15: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste c4 10/15: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c4 11/15: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste c4 12/15: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste c4 13/15: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=26, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste c4 14/15: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=27, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste c4 15/15: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8167, RECALL=0.9218, F1=0.8661, AP_TESE=0.8766, AP_VOC=0.9255, AP50=0.7072, F1_IOU50=0.7467, THRESHOLD=0.5000, PREDICTIONS=693.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.55 (escolhido na validacao): PRECISION=0.8508, RECALL=0.8730, F1=0.8617, AP_TESE=0.8367, AP_VOC=0.9255, AP50=0.7072, F1_IOU50=0.7444, THRESHOLD=0.5500, PREDICTIONS=630.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.036s +- 0.004s, RAM +47 MiB (modelos em memoria=969 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.058s +- 0.001s, RAM +122 MiB (modelos em memoria=1662 MiB)
[RTN] OK: escalabilidade da agregacao | 0.9s
[codecarbon WARNING @ 09:09:47] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.56 GB (download 21.78 + upload 21.78) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.7 s |
[RTN] tracker > | tempo medio por epoca local | 8.7 s |
[RTN] tracker > | pico de VRAM num cliente | 2652 MiB |
[RTN] tracker > | pico de RAM (processo) | 5779 MiB |
[RTN] tracker > | energia da GPU nos clientes | 79.4 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.04 s |
[RTN] tracker > | pico de RAM na agregacao | +135 MiB medidos; 969 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.036, 10: 0.058 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 42: ok em 0.40 h
[RTN] sementes > ===== semente 43 (2/5) =====
[RTN] rtn/run > experimento federado: retinanet-fedbn
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fedbn-3/input codigo=/nfs/tmp/bernardozschaber/fedbn-3/input output=/output/seed_43
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fedbn', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_43', 'RETINA_SEED': '43', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=43, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 59 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/Annotation.csv (113694 bytes)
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
[RTN] OK: validar e carregar as imagens anotadas | 6.5s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.1s
[RTN] OK: construcao do Dataset | 6.6s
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
[RTN] fl/srv > estrategia=fedbn; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.2 MB (97/362 tensores; BatchNorm: 265 tensores, locais)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.6s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 09:09:59] offline tracker init
[codecarbon WARNING @ 09:09:59] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fedbn-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_43/tracker
[RTN] OK: montar servidor e clientes | 3.0s
[RTN] INICIO: treino federado (fedbn)
[RTN] fl/srv > INICIO: fedbn, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[7, 14, 6, 14]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fedbn-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.4286 (classification=1.8349, bbox_regression=0.5937), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.5397, LOSS_CLASSIFICATION=1.9281, LOSS_BBOX_REGRESSION=0.6116, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2545 MiB
[RTN] tracker > rodada 1 cliente 0: treino=7.3s (7.3s/epoca), VRAM pico=2545 MiB, RAM pico=3229 MiB, energia GPU=1652 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[18, 10, 17, 14]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=3.2000 (classification=2.5827, bbox_regression=0.6173), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.7371, LOSS_CLASSIFICATION=2.1406, LOSS_BBOX_REGRESSION=0.5965, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2589 MiB
[RTN] tracker > rodada 1 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2589 MiB, RAM pico=3383 MiB, energia GPU=1252 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[34, 23, 29, 29]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.5160 (classification=1.9056, bbox_regression=0.6104), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=10.8350 (classification=10.3767, bbox_regression=0.4582), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.8866, LOSS_CLASSIFICATION=2.2998, LOSS_BBOX_REGRESSION=0.5868, BOXES=5737.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2634 MiB
[RTN] tracker > rodada 1 cliente 2: treino=11.3s (11.3s/epoca), VRAM pico=2634 MiB, RAM pico=3576 MiB, energia GPU=2548 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[3, 3, 3, 2]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=3.4102 (classification=2.9524, bbox_regression=0.4578), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.3293 (classification=1.7523, bbox_regression=0.5769), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=3.1289, LOSS_CLASSIFICATION=2.5618, LOSS_BBOX_REGRESSION=0.5671, BOXES=791.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2519 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2519 MiB, RAM pico=3727 MiB, energia GPU=2409 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[1, 20, 52, 2]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=3.4474 (classification=2.8841, bbox_regression=0.5633), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=2.1148 (classification=1.5120, bbox_regression=0.6028), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.6931, LOSS_CLASSIFICATION=2.0856, LOSS_BBOX_REGRESSION=0.6075, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2645 MiB
[RTN] tracker > rodada 1 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2645 MiB, RAM pico=3836 MiB, energia GPU=2149 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.06s, RAM pico=3892 MiB (+136; modelos em memoria=969 MiB), comunicacao acumulada=1.45 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=10, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=18, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=5, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=14, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=13, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=1, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] fl/valid > rodada 1: PRECISION=0.4074, RECALL=0.1797, F1=0.2494, AP_TESE=0.0800, AP_VOC=0.2502, AP50=0.0329, F1_IOU50=0.0998, THRESHOLD=0.5000, PREDICTIONS=135.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.4000, F1_BEST_THRESHOLD=0.3344
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.2502 na rodada 1; limiar escolhido=0.40
[RTN] fl/srv > rodada 1/30 concluida em 47s; loss_treino=2.8281, F1_val=0.2494, AP_VOC_val=0.2502
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.3914 (classification=0.7931, bbox_regression=0.5983), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.3924, LOSS_CLASSIFICATION=0.7933, LOSS_BBOX_REGRESSION=0.5991, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=4648 MiB, energia GPU=1489 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.5097 (classification=0.9353, bbox_regression=0.5744), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.7081, LOSS_CLASSIFICATION=1.1231, LOSS_BBOX_REGRESSION=0.5850, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 2 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2588 MiB, RAM pico=4537 MiB, energia GPU=1394 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.8016 (classification=1.2399, bbox_regression=0.5618), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=1.9499 (classification=1.3896, bbox_regression=0.5604), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.9620, LOSS_CLASSIFICATION=1.3900, LOSS_BBOX_REGRESSION=0.5720, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2634 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2634 MiB, RAM pico=4737 MiB, energia GPU=2421 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=2.4404 (classification=1.8474, bbox_regression=0.5931), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=1.4941 (classification=0.9106, bbox_regression=0.5835), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.1766, LOSS_CLASSIFICATION=1.6061, LOSS_BBOX_REGRESSION=0.5705, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2525 MiB
[RTN] tracker > rodada 2 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2525 MiB, RAM pico=4818 MiB, energia GPU=2243 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
/nfs/tmp/bernardozschaber/fedbn-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=1.6960 (classification=1.1138, bbox_regression=0.5822), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=1.6358 (classification=1.0594, bbox_regression=0.5764), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.1225, LOSS_CLASSIFICATION=1.5351, LOSS_BBOX_REGRESSION=0.5873, BOXES=3198.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2640 MiB
[RTN] tracker > rodada 2 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2640 MiB, RAM pico=4981 MiB, energia GPU=2180 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.04s, RAM pico=5046 MiB (+138; modelos em memoria=969 MiB), comunicacao acumulada=2.90 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=4, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=10, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=18, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=18, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=27, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=16, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=26, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=8
[RTN] fl/valid > rodada 2: PRECISION=0.5106, RECALL=0.4706, F1=0.4898, AP_TESE=0.3509, AP_VOC=0.5144, AP50=0.1225, F1_IOU50=0.2279, THRESHOLD=0.5000, PREDICTIONS=282.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.4898
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.2502 -> 0.5144 na rodada 2; limiar escolhido=0.50
[RTN] fl/srv > rodada 2/30 concluida em 45s; loss_treino=1.9280, F1_val=0.4898, AP_VOC_val=0.5144
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.1385 (classification=0.5788, bbox_regression=0.5597), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1425, LOSS_CLASSIFICATION=0.5728, LOSS_BBOX_REGRESSION=0.5696, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2550 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5427 MiB, energia GPU=1510 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.1846 (classification=0.6182, bbox_regression=0.5664), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4076, LOSS_CLASSIFICATION=0.8391, LOSS_BBOX_REGRESSION=0.5685, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2590 MiB
[RTN] tracker > rodada 3 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5458 MiB, energia GPU=1378 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=1.3051 (classification=0.7669, bbox_regression=0.5381), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.2273 (classification=0.6757, bbox_regression=0.5516), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.3763, LOSS_CLASSIFICATION=0.8267, LOSS_BBOX_REGRESSION=0.5496, BOXES=5808.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2636 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2636 MiB, RAM pico=5431 MiB, energia GPU=2482 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=1.5401 (classification=0.9567, bbox_regression=0.5833), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=1.3670 (classification=0.8185, bbox_regression=0.5485), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.5306, LOSS_CLASSIFICATION=0.9903, LOSS_BBOX_REGRESSION=0.5403, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2526 MiB
[RTN] tracker > rodada 3 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2526 MiB, RAM pico=5346 MiB, energia GPU=2358 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.4693 (classification=0.8782, bbox_regression=0.5911), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.4476 (classification=0.9064, bbox_regression=0.5412), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.8234, LOSS_CLASSIFICATION=1.2650, LOSS_BBOX_REGRESSION=0.5584, BOXES=3212.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2655 MiB
[RTN] tracker > rodada 3 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2655 MiB, RAM pico=5417 MiB, energia GPU=2251 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.04s, RAM pico=5297 MiB (+114; modelos em memoria=969 MiB), comunicacao acumulada=4.36 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=5, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=16
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=14, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=10, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=27, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=19, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=30, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] fl/valid > rodada 3: PRECISION=0.5749, RECALL=0.6144, F1=0.5940, AP_TESE=0.5011, AP_VOC=0.6683, AP50=0.2001, F1_IOU50=0.3065, THRESHOLD=0.5000, PREDICTIONS=327.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.6022
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.5144 -> 0.6683 na rodada 3; limiar escolhido=0.60
[RTN] fl/srv > rodada 3/30 concluida em 47s; loss_treino=1.4816, F1_val=0.5940, AP_VOC_val=0.6683
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=1.0899 (classification=0.5722, bbox_regression=0.5177), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0095, LOSS_CLASSIFICATION=0.4750, LOSS_BBOX_REGRESSION=0.5345, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2546 MiB, RAM pico=5689 MiB, energia GPU=1422 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.1742 (classification=0.6358, bbox_regression=0.5383), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2539, LOSS_CLASSIFICATION=0.7067, LOSS_BBOX_REGRESSION=0.5472, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2590 MiB
[RTN] tracker > rodada 4 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5631 MiB, energia GPU=1269 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.1385 (classification=0.6031, bbox_regression=0.5354), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.0974 (classification=0.5679, bbox_regression=0.5295), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2219, LOSS_CLASSIFICATION=0.6957, LOSS_BBOX_REGRESSION=0.5263, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2633 MiB
[RTN] tracker > rodada 4 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2633 MiB, RAM pico=5667 MiB, energia GPU=2022 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=1.2593 (classification=0.7288, bbox_regression=0.5305), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=1.0070 (classification=0.5103, bbox_regression=0.4967), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2752, LOSS_CLASSIFICATION=0.7633, LOSS_BBOX_REGRESSION=0.5120, BOXES=825.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2526 MiB
[RTN] tracker > rodada 4 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2526 MiB, RAM pico=5716 MiB, energia GPU=2159 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.8333 (classification=1.4131, bbox_regression=0.4202), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=1.0173 (classification=0.5022, bbox_regression=0.5150), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.1722, LOSS_CLASSIFICATION=0.6420, LOSS_BBOX_REGRESSION=0.5302, BOXES=3232.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2652 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2652 MiB, RAM pico=5631 MiB, energia GPU=2293 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.03s, RAM pico=5295 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=5.81 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=24, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=27, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=45, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=26, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=35, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=20, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=22, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=45, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=35, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=22, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=35, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=25, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=23, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 4: PRECISION=0.4793, RECALL=0.7582, F1=0.5873, AP_TESE=0.5748, AP_VOC=0.6860, AP50=0.2890, F1_IOU50=0.3468, THRESHOLD=0.5000, PREDICTIONS=484.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.6039
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6683 -> 0.6860 na rodada 4; limiar escolhido=0.65
[RTN] fl/srv > rodada 4/30 concluida em 48s; loss_treino=1.1958, F1_val=0.5873, AP_VOC_val=0.6860
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=0.8743 (classification=0.3735, bbox_regression=0.5008), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9565, LOSS_CLASSIFICATION=0.4506, LOSS_BBOX_REGRESSION=0.5059, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2547 MiB
[RTN] tracker > rodada 5 cliente 0: treino=7.1s (7.1s/epoca), VRAM pico=2547 MiB, RAM pico=5672 MiB, energia GPU=1645 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=1.0225 (classification=0.5096, bbox_regression=0.5129), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1668, LOSS_CLASSIFICATION=0.6436, LOSS_BBOX_REGRESSION=0.5233, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 5 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2586 MiB, RAM pico=5570 MiB, energia GPU=1407 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.1883 (classification=0.6704, bbox_regression=0.5179), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.0806 (classification=0.5709, bbox_regression=0.5097), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1942, LOSS_CLASSIFICATION=0.6879, LOSS_BBOX_REGRESSION=0.5062, BOXES=5792.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2640 MiB
[RTN] tracker > rodada 5 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2640 MiB, RAM pico=5589 MiB, energia GPU=2539 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=1.1381 (classification=0.6046, bbox_regression=0.5334), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=1.0748 (classification=0.5739, bbox_regression=0.5009), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1373, LOSS_CLASSIFICATION=0.6579, LOSS_BBOX_REGRESSION=0.4794, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2526 MiB
[RTN] tracker > rodada 5 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2526 MiB, RAM pico=5518 MiB, energia GPU=2320 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=1.0429 (classification=0.5310, bbox_regression=0.5119), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=1.2592 (classification=0.7613, bbox_regression=0.4980), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.0785, LOSS_CLASSIFICATION=0.5747, LOSS_BBOX_REGRESSION=0.5038, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2647 MiB
[RTN] tracker > rodada 5 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2647 MiB, RAM pico=5526 MiB, energia GPU=2199 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.04s, RAM pico=5209 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=7.26 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=28, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=16
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=28, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=19, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=23, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=9, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=34, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=16, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=26, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 5: PRECISION=0.6617, RECALL=0.7222, F1=0.6906, AP_TESE=0.6426, AP_VOC=0.7690, AP50=0.3642, F1_IOU50=0.4594, THRESHOLD=0.5000, PREDICTIONS=334.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.6963
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6860 -> 0.7690 na rodada 5; limiar escolhido=0.60
[RTN] fl/srv > rodada 5/30 concluida em 48s; loss_treino=1.1152, F1_val=0.6906, AP_VOC_val=0.7690
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=0.8861 (classification=0.3968, bbox_regression=0.4892), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9082, LOSS_CLASSIFICATION=0.4257, LOSS_BBOX_REGRESSION=0.4825, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 6 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5556 MiB, energia GPU=1625 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=1.1337 (classification=0.6175, bbox_regression=0.5162), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1153, LOSS_CLASSIFICATION=0.6142, LOSS_BBOX_REGRESSION=0.5011, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2592 MiB
[RTN] tracker > rodada 6 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2592 MiB, RAM pico=5543 MiB, energia GPU=1438 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=1.0440 (classification=0.5710, bbox_regression=0.4731), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.0916 (classification=0.6030, bbox_regression=0.4887), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0982, LOSS_CLASSIFICATION=0.6084, LOSS_BBOX_REGRESSION=0.4899, BOXES=5785.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2636 MiB, RAM pico=5561 MiB, energia GPU=2349 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=1.3934 (classification=0.9210, bbox_regression=0.4725), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=1.0302 (classification=0.5761, bbox_regression=0.4541), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.2248, LOSS_CLASSIFICATION=0.7765, LOSS_BBOX_REGRESSION=0.4483, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2529 MiB
[RTN] tracker > rodada 6 cliente 3: treino=10.3s (10.3s/epoca), VRAM pico=2529 MiB, RAM pico=5555 MiB, energia GPU=2457 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=0.9035 (classification=0.4401, bbox_regression=0.4634), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=0.8670 (classification=0.4101, bbox_regression=0.4569), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1455, LOSS_CLASSIFICATION=0.6759, LOSS_BBOX_REGRESSION=0.4696, BOXES=3223.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2641 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.9s (9.9s/epoca), VRAM pico=2641 MiB, RAM pico=5562 MiB, energia GPU=2264 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.04s, RAM pico=5206 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=8.71 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=52, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=44, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=29, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=22, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=15, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=39, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=35, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=24, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 6: PRECISION=0.5717, RECALL=0.8725, F1=0.6908, AP_TESE=0.7328, AP_VOC=0.8078, AP50=0.3980, F1_IOU50=0.4838, THRESHOLD=0.5000, PREDICTIONS=467.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.7540
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7690 -> 0.8078 na rodada 6; limiar escolhido=0.65
[RTN] fl/srv > rodada 6/30 concluida em 48s; loss_treino=1.1124, F1_val=0.6908, AP_VOC_val=0.8078
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.9039 (classification=0.4581, bbox_regression=0.4458), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8777, LOSS_CLASSIFICATION=0.4211, LOSS_BBOX_REGRESSION=0.4566, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5549 MiB, energia GPU=1521 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=1.0279 (classification=0.5434, bbox_regression=0.4846), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0884, LOSS_CLASSIFICATION=0.6035, LOSS_BBOX_REGRESSION=0.4849, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 7 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5566 MiB, energia GPU=1406 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=1.0080 (classification=0.5289, bbox_regression=0.4791), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=1.1819 (classification=0.6890, bbox_regression=0.4929), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.1276, LOSS_CLASSIFICATION=0.6588, LOSS_BBOX_REGRESSION=0.4688, BOXES=5729.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2639 MiB
[RTN] tracker > rodada 7 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5557 MiB, energia GPU=2374 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=0.9827 (classification=0.5274, bbox_regression=0.4553), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=0.7819 (classification=0.3672, bbox_regression=0.4147), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9346, LOSS_CLASSIFICATION=0.5142, LOSS_BBOX_REGRESSION=0.4204, BOXES=823.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2528 MiB
[RTN] tracker > rodada 7 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2528 MiB, RAM pico=5458 MiB, energia GPU=2358 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=1.0884 (classification=0.6348, bbox_regression=0.4536), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=0.7919 (classification=0.3659, bbox_regression=0.4260), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9654, LOSS_CLASSIFICATION=0.5096, LOSS_BBOX_REGRESSION=0.4558, BOXES=3215.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2646 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2646 MiB, RAM pico=5478 MiB, energia GPU=2298 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.04s, RAM pico=5202 MiB (+44; modelos em memoria=969 MiB), comunicacao acumulada=10.16 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=23, acertos(IoU 0.1)=15
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=32, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=19, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=24, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=22, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=9, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=24, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=15, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 7: PRECISION=0.7581, RECALL=0.7680, F1=0.7630, AP_TESE=0.7071, AP_VOC=0.8447, AP50=0.4392, F1_IOU50=0.5519, THRESHOLD=0.5000, PREDICTIONS=310.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.7657
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8078 -> 0.8447 na rodada 7; limiar escolhido=0.55
[RTN] fl/srv > rodada 7/30 concluida em 47s; loss_treino=1.0025, F1_val=0.7630, AP_VOC_val=0.8447
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.9226 (classification=0.4714, bbox_regression=0.4512), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8422, LOSS_CLASSIFICATION=0.4078, LOSS_BBOX_REGRESSION=0.4344, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2550 MiB
[RTN] tracker > rodada 8 cliente 0: treino=7.0s (7.0s/epoca), VRAM pico=2550 MiB, RAM pico=5628 MiB, energia GPU=1583 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=1.0232 (classification=0.5720, bbox_regression=0.4512), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0330, LOSS_CLASSIFICATION=0.5690, LOSS_BBOX_REGRESSION=0.4640, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2594 MiB
[RTN] tracker > rodada 8 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2594 MiB, RAM pico=5581 MiB, energia GPU=1396 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=1.0252 (classification=0.5657, bbox_regression=0.4595), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=1.0252 (classification=0.5678, bbox_regression=0.4575), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0104, LOSS_CLASSIFICATION=0.5560, LOSS_BBOX_REGRESSION=0.4544, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2637 MiB
[RTN] tracker > rodada 8 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2637 MiB, RAM pico=5581 MiB, energia GPU=2440 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=0.8714 (classification=0.4865, bbox_regression=0.3849), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.9000 (classification=0.4918, bbox_regression=0.4082), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9129, LOSS_CLASSIFICATION=0.5227, LOSS_BBOX_REGRESSION=0.3902, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2531 MiB
[RTN] tracker > rodada 8 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2531 MiB, RAM pico=5553 MiB, energia GPU=2323 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=0.9221 (classification=0.4731, bbox_regression=0.4491), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=0.9634 (classification=0.5175, bbox_regression=0.4459), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0054, LOSS_CLASSIFICATION=0.5800, LOSS_BBOX_REGRESSION=0.4254, BOXES=3214.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2643 MiB
[RTN] tracker > rodada 8 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2643 MiB, RAM pico=5576 MiB, energia GPU=2208 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.04s, RAM pico=5195 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=11.62 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=31, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=35, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=22, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=28, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=25, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=9, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=23, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 8: PRECISION=0.8000, RECALL=0.8105, F1=0.8052, AP_TESE=0.7479, AP_VOC=0.8569, AP50=0.4754, F1_IOU50=0.5942, THRESHOLD=0.5000, PREDICTIONS=310.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8052
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8447 -> 0.8569 na rodada 8; limiar escolhido=0.50
[RTN] fl/srv > rodada 8/30 concluida em 47s; loss_treino=0.9638, F1_val=0.8052, AP_VOC_val=0.8569
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.7411 (classification=0.3282, bbox_regression=0.4130), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8083, LOSS_CLASSIFICATION=0.3931, LOSS_BBOX_REGRESSION=0.4152, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2553 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2553 MiB, RAM pico=5587 MiB, energia GPU=1640 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=1.0249 (classification=0.5710, bbox_regression=0.4539), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=1.0072, LOSS_CLASSIFICATION=0.5644, LOSS_BBOX_REGRESSION=0.4428, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2595 MiB
[RTN] tracker > rodada 9 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2595 MiB, RAM pico=5556 MiB, energia GPU=1410 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=0.8694 (classification=0.4258, bbox_regression=0.4436), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=0.8980 (classification=0.4625, bbox_regression=0.4355), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9908, LOSS_CLASSIFICATION=0.5526, LOSS_BBOX_REGRESSION=0.4381, BOXES=5759.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2639 MiB
[RTN] tracker > rodada 9 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2639 MiB, RAM pico=5563 MiB, energia GPU=2412 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=0.7568 (classification=0.3252, bbox_regression=0.4315), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=1.0544 (classification=0.6405, bbox_regression=0.4138), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9056, LOSS_CLASSIFICATION=0.5275, LOSS_BBOX_REGRESSION=0.3781, BOXES=819.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 9 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2525 MiB, RAM pico=5543 MiB, energia GPU=2351 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=0.9915 (classification=0.5602, bbox_regression=0.4313), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=0.8385 (classification=0.4066, bbox_regression=0.4319), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8443, LOSS_CLASSIFICATION=0.4316, LOSS_BBOX_REGRESSION=0.4127, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2639 MiB, RAM pico=5569 MiB, energia GPU=2227 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.04s, RAM pico=5201 MiB (+42; modelos em memoria=969 MiB), comunicacao acumulada=13.07 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=28, acertos(IoU 0.1)=25
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=23, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=12, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] fl/valid > rodada 9: PRECISION=0.7521, RECALL=0.8627, F1=0.8037, AP_TESE=0.7834, AP_VOC=0.8711, AP50=0.4474, F1_IOU50=0.5632, THRESHOLD=0.5000, PREDICTIONS=351.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8331
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8569 -> 0.8711 na rodada 9; limiar escolhido=0.55
[RTN] fl/srv > rodada 9/30 concluida em 47s; loss_treino=0.9126, F1_val=0.8037, AP_VOC_val=0.8711
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.7363 (classification=0.3313, bbox_regression=0.4050), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7902, LOSS_CLASSIFICATION=0.3867, LOSS_BBOX_REGRESSION=0.4035, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2548 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5638 MiB, energia GPU=1600 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=0.9621 (classification=0.5385, bbox_regression=0.4236), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9792, LOSS_CLASSIFICATION=0.5529, LOSS_BBOX_REGRESSION=0.4263, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2592 MiB
[RTN] tracker > rodada 10 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2592 MiB, RAM pico=5607 MiB, energia GPU=1350 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=0.8641 (classification=0.4701, bbox_regression=0.3940), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=0.8922 (classification=0.4666, bbox_regression=0.4257), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9485, LOSS_CLASSIFICATION=0.5210, LOSS_BBOX_REGRESSION=0.4275, BOXES=5737.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2642 MiB
[RTN] tracker > rodada 10 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2642 MiB, RAM pico=5588 MiB, energia GPU=2531 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.5889 (classification=0.2505, bbox_regression=0.3383), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.8514 (classification=0.4519, bbox_regression=0.3995), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8780, LOSS_CLASSIFICATION=0.5242, LOSS_BBOX_REGRESSION=0.3537, BOXES=889.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2526 MiB
[RTN] tracker > rodada 10 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2526 MiB, RAM pico=5565 MiB, energia GPU=2325 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=0.9101 (classification=0.5115, bbox_regression=0.3986), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.8961 (classification=0.4970, bbox_regression=0.3991), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8734, LOSS_CLASSIFICATION=0.4749, LOSS_BBOX_REGRESSION=0.3985, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2641 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2641 MiB, RAM pico=5605 MiB, energia GPU=2262 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.04s, RAM pico=5202 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=14.52 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=13, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 10: PRECISION=0.7688, RECALL=0.8693, F1=0.8160, AP_TESE=0.7950, AP_VOC=0.8704, AP50=0.5597, F1_IOU50=0.6319, THRESHOLD=0.5000, PREDICTIONS=346.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8293
[RTN] fl/ckpt > sem melhora: AP atual=0.8704, melhor=0.8711 (rodada 9)
[RTN] fl/srv > rodada 10/30 concluida em 47s; loss_treino=0.8953, F1_val=0.8160, AP_VOC_val=0.8704
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.6688 (classification=0.3032, bbox_regression=0.3656), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7689, LOSS_CLASSIFICATION=0.3751, LOSS_BBOX_REGRESSION=0.3938, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2551 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2551 MiB, RAM pico=5613 MiB, energia GPU=1567 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=1.1539 (classification=0.7458, bbox_regression=0.4080), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9681, LOSS_CLASSIFICATION=0.5513, LOSS_BBOX_REGRESSION=0.4168, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2590 MiB
[RTN] tracker > rodada 11 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2590 MiB, RAM pico=5608 MiB, energia GPU=1268 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.7115 (classification=0.3200, bbox_regression=0.3915), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=0.9353 (classification=0.5165, bbox_regression=0.4188), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9288, LOSS_CLASSIFICATION=0.5154, LOSS_BBOX_REGRESSION=0.4134, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 11 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2638 MiB, RAM pico=5575 MiB, energia GPU=2506 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.7697 (classification=0.3722, bbox_regression=0.3975), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=1.4030 (classification=0.9750, bbox_regression=0.4280), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=1.0357, LOSS_CLASSIFICATION=0.6753, LOSS_BBOX_REGRESSION=0.3604, BOXES=856.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 11 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2523 MiB, RAM pico=5516 MiB, energia GPU=2285 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=0.8312 (classification=0.4378, bbox_regression=0.3934), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=0.7083 (classification=0.3155, bbox_regression=0.3928), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9712, LOSS_CLASSIFICATION=0.5834, LOSS_BBOX_REGRESSION=0.3878, BOXES=3179.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2655 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.5s (9.4s/epoca), VRAM pico=2655 MiB, RAM pico=5571 MiB, energia GPU=2167 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.04s, RAM pico=5205 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=15.97 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=46, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=53, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=22, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 11: PRECISION=0.7650, RECALL=0.8725, F1=0.8153, AP_TESE=0.8112, AP_VOC=0.8827, AP50=0.5875, F1_IOU50=0.6595, THRESHOLD=0.5000, PREDICTIONS=349.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8371
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8711 -> 0.8827 na rodada 11; limiar escolhido=0.55
[RTN] fl/srv > rodada 11/30 concluida em 45s; loss_treino=0.9448, F1_val=0.8153, AP_VOC_val=0.8827
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.7819 (classification=0.3860, bbox_regression=0.3960), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7644, LOSS_CLASSIFICATION=0.3758, LOSS_BBOX_REGRESSION=0.3886, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 12 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5603 MiB, energia GPU=1517 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.8803 (classification=0.4880, bbox_regression=0.3923), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9484, LOSS_CLASSIFICATION=0.5423, LOSS_BBOX_REGRESSION=0.4061, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2589 MiB
[RTN] tracker > rodada 12 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5571 MiB, energia GPU=1291 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=1.0209 (classification=0.5944, bbox_regression=0.4265), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=0.8329 (classification=0.4160, bbox_regression=0.4169), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.8969, LOSS_CLASSIFICATION=0.4875, LOSS_BBOX_REGRESSION=0.4095, BOXES=5812.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 12 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2639 MiB, RAM pico=5611 MiB, energia GPU=2509 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.6168 (classification=0.2486, bbox_regression=0.3682), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=1.0588 (classification=0.7530, bbox_regression=0.3058), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7357, LOSS_CLASSIFICATION=0.3960, LOSS_BBOX_REGRESSION=0.3397, BOXES=811.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2518 MiB
[RTN] tracker > rodada 12 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2518 MiB, RAM pico=5580 MiB, energia GPU=2349 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.7615 (classification=0.3839, bbox_regression=0.3777), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=0.6298 (classification=0.2860, bbox_regression=0.3437), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9107, LOSS_CLASSIFICATION=0.5319, LOSS_BBOX_REGRESSION=0.3788, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2638 MiB, RAM pico=5561 MiB, energia GPU=2201 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.04s, RAM pico=5206 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=17.42 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=16, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 12: PRECISION=0.7746, RECALL=0.8758, F1=0.8221, AP_TESE=0.8026, AP_VOC=0.8839, AP50=0.6406, F1_IOU50=0.6871, THRESHOLD=0.5000, PREDICTIONS=346.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8325
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8827 -> 0.8839 na rodada 12; limiar escolhido=0.55
[RTN] fl/srv > rodada 12/30 concluida em 45s; loss_treino=0.8488, F1_val=0.8221, AP_VOC_val=0.8839
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.6741 (classification=0.3082, bbox_regression=0.3659), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7538, LOSS_CLASSIFICATION=0.3700, LOSS_BBOX_REGRESSION=0.3838, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2547 MiB
[RTN] tracker > rodada 13 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5625 MiB, energia GPU=1521 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=1.0386 (classification=0.6250, bbox_regression=0.4137), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9390, LOSS_CLASSIFICATION=0.5415, LOSS_BBOX_REGRESSION=0.3974, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2589 MiB
[RTN] tracker > rodada 13 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5620 MiB, energia GPU=1338 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.9428 (classification=0.5250, bbox_regression=0.4178), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.8618 (classification=0.4418, bbox_regression=0.4199), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9809, LOSS_CLASSIFICATION=0.5770, LOSS_BBOX_REGRESSION=0.4039, BOXES=5803.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2637 MiB
[RTN] tracker > rodada 13 cliente 2: treino=10.5s (10.4s/epoca), VRAM pico=2637 MiB, RAM pico=5572 MiB, energia GPU=2462 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=0.5891 (classification=0.3203, bbox_regression=0.2688), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.6355 (classification=0.2993, bbox_regression=0.3362), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7429, LOSS_CLASSIFICATION=0.3946, LOSS_BBOX_REGRESSION=0.3483, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2525 MiB
[RTN] tracker > rodada 13 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2525 MiB, RAM pico=5550 MiB, energia GPU=2277 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.7517 (classification=0.3612, bbox_regression=0.3905), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.6720 (classification=0.3045, bbox_regression=0.3675), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8369, LOSS_CLASSIFICATION=0.4598, LOSS_BBOX_REGRESSION=0.3771, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2643 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2643 MiB, RAM pico=5542 MiB, energia GPU=2153 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.04s, RAM pico=5203 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=18.88 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=40, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 13: PRECISION=0.7675, RECALL=0.8954, F1=0.8265, AP_TESE=0.8139, AP_VOC=0.8879, AP50=0.5945, F1_IOU50=0.6667, THRESHOLD=0.5000, PREDICTIONS=357.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8331
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8839 -> 0.8879 na rodada 13; limiar escolhido=0.55
[RTN] fl/srv > rodada 13/30 concluida em 45s; loss_treino=0.8522, F1_val=0.8265, AP_VOC_val=0.8879
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.6910 (classification=0.3273, bbox_regression=0.3637), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7381, LOSS_CLASSIFICATION=0.3599, LOSS_BBOX_REGRESSION=0.3782, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2552 MiB
[RTN] tracker > rodada 14 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2552 MiB, RAM pico=5624 MiB, energia GPU=1592 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=0.8212 (classification=0.4504, bbox_regression=0.3708), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9120, LOSS_CLASSIFICATION=0.5228, LOSS_BBOX_REGRESSION=0.3892, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2597 MiB
[RTN] tracker > rodada 14 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2597 MiB, RAM pico=5557 MiB, energia GPU=1441 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.8940 (classification=0.4908, bbox_regression=0.4032), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=0.9519 (classification=0.5295, bbox_regression=0.4224), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9049, LOSS_CLASSIFICATION=0.5041, LOSS_BBOX_REGRESSION=0.4007, BOXES=5791.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 14 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2638 MiB, RAM pico=5588 MiB, energia GPU=2318 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=0.6528 (classification=0.3885, bbox_regression=0.2644), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.7752 (classification=0.5518, bbox_regression=0.2233), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8358, LOSS_CLASSIFICATION=0.5065, LOSS_BBOX_REGRESSION=0.3293, BOXES=852.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 14 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2522 MiB, RAM pico=5598 MiB, energia GPU=2135 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.7601 (classification=0.3835, bbox_regression=0.3766), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.7056 (classification=0.3572, bbox_regression=0.3484), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7415, LOSS_CLASSIFICATION=0.3761, LOSS_BBOX_REGRESSION=0.3654, BOXES=3221.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2651 MiB, RAM pico=5587 MiB, energia GPU=2057 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.04s, RAM pico=5206 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=20.33 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=22, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=29, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 14: PRECISION=0.7686, RECALL=0.8791, F1=0.8201, AP_TESE=0.8098, AP_VOC=0.8903, AP50=0.6206, F1_IOU50=0.6646, THRESHOLD=0.5000, PREDICTIONS=350.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8444
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8879 -> 0.8903 na rodada 14; limiar escolhido=0.60
[RTN] fl/srv > rodada 14/30 concluida em 45s; loss_treino=0.8278, F1_val=0.8201, AP_VOC_val=0.8903
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.7255 (classification=0.3492, bbox_regression=0.3763), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7337, LOSS_CLASSIFICATION=0.3581, LOSS_BBOX_REGRESSION=0.3756, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2550 MiB, RAM pico=5612 MiB, energia GPU=1364 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.7626 (classification=0.3942, bbox_regression=0.3684), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8980, LOSS_CLASSIFICATION=0.5096, LOSS_BBOX_REGRESSION=0.3884, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 15 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5616 MiB, energia GPU=1304 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=0.9820 (classification=0.5544, bbox_regression=0.4276), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=0.8659 (classification=0.4683, bbox_regression=0.3976), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8721, LOSS_CLASSIFICATION=0.4752, LOSS_BBOX_REGRESSION=0.3969, BOXES=5773.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2641 MiB
[RTN] tracker > rodada 15 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2641 MiB, RAM pico=5517 MiB, energia GPU=2252 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=2.1236 (classification=1.8740, bbox_regression=0.2497), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.7220 (classification=0.3400, bbox_regression=0.3821), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7485, LOSS_CLASSIFICATION=0.4130, LOSS_BBOX_REGRESSION=0.3356, BOXES=829.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 15 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2522 MiB, RAM pico=5563 MiB, energia GPU=2089 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.7920 (classification=0.3962, bbox_regression=0.3957), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.7576 (classification=0.3729, bbox_regression=0.3847), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7876, LOSS_CLASSIFICATION=0.4278, LOSS_BBOX_REGRESSION=0.3597, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2642 MiB, RAM pico=5572 MiB, energia GPU=2066 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.04s, RAM pico=5206 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=21.78 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=33, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 15: PRECISION=0.8187, RECALL=0.8856, F1=0.8509, AP_TESE=0.8310, AP_VOC=0.9106, AP50=0.6473, F1_IOU50=0.7096, THRESHOLD=0.5000, PREDICTIONS=331.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8509
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8903 -> 0.9106 na rodada 15; limiar escolhido=0.50
[RTN] fl/srv > rodada 15/30 concluida em 45s; loss_treino=0.8066, F1_val=0.8509, AP_VOC_val=0.9106
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.7735 (classification=0.4148, bbox_regression=0.3587), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7443, LOSS_CLASSIFICATION=0.3697, LOSS_BBOX_REGRESSION=0.3746, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2549 MiB, RAM pico=5637 MiB, energia GPU=1303 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.8317 (classification=0.4643, bbox_regression=0.3674), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8844, LOSS_CLASSIFICATION=0.5017, LOSS_BBOX_REGRESSION=0.3827, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2593 MiB
[RTN] tracker > rodada 16 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5583 MiB, energia GPU=1298 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=0.8950 (classification=0.4796, bbox_regression=0.4154), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8346 (classification=0.4622, bbox_regression=0.3725), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8774, LOSS_CLASSIFICATION=0.4874, LOSS_BBOX_REGRESSION=0.3900, BOXES=5801.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 16 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2637 MiB, RAM pico=5544 MiB, energia GPU=2291 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=0.5380 (classification=0.2754, bbox_regression=0.2626), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.7605 (classification=0.4044, bbox_regression=0.3562), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.6516, LOSS_CLASSIFICATION=0.3244, LOSS_BBOX_REGRESSION=0.3272, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2531 MiB
[RTN] tracker > rodada 16 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2531 MiB, RAM pico=5504 MiB, energia GPU=2105 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.7673 (classification=0.4094, bbox_regression=0.3580), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.6983 (classification=0.3552, bbox_regression=0.3431), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7220, LOSS_CLASSIFICATION=0.3656, LOSS_BBOX_REGRESSION=0.3564, BOXES=3195.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2645 MiB, RAM pico=5619 MiB, energia GPU=2017 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.04s, RAM pico=5205 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=23.23 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 16: PRECISION=0.7896, RECALL=0.8954, F1=0.8392, AP_TESE=0.8226, AP_VOC=0.8943, AP50=0.6247, F1_IOU50=0.6922, THRESHOLD=0.5000, PREDICTIONS=347.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8539
[RTN] fl/ckpt > sem melhora: AP atual=0.8943, melhor=0.9106 (rodada 15)
[RTN] fl/srv > rodada 16/30 concluida em 44s; loss_treino=0.7700, F1_val=0.8392, AP_VOC_val=0.8943
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.6942 (classification=0.3273, bbox_regression=0.3669), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7248, LOSS_CLASSIFICATION=0.3533, LOSS_BBOX_REGRESSION=0.3716, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2552 MiB
[RTN] tracker > rodada 17 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2552 MiB, RAM pico=5610 MiB, energia GPU=1322 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=0.8289 (classification=0.4725, bbox_regression=0.3564), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8711, LOSS_CLASSIFICATION=0.4951, LOSS_BBOX_REGRESSION=0.3760, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 17 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5603 MiB, energia GPU=1311 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.8191 (classification=0.4383, bbox_regression=0.3808), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=0.7870 (classification=0.4104, bbox_regression=0.3766), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8576, LOSS_CLASSIFICATION=0.4657, LOSS_BBOX_REGRESSION=0.3919, BOXES=5782.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2634 MiB
[RTN] tracker > rodada 17 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2634 MiB, RAM pico=5555 MiB, energia GPU=2278 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.7017 (classification=0.3470, bbox_regression=0.3547), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=1.0250 (classification=0.6804, bbox_regression=0.3447), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.6560, LOSS_CLASSIFICATION=0.3212, LOSS_BBOX_REGRESSION=0.3349, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2526 MiB
[RTN] tracker > rodada 17 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2526 MiB, RAM pico=5586 MiB, energia GPU=2111 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.7311 (classification=0.3285, bbox_regression=0.4026), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.5968 (classification=0.2631, bbox_regression=0.3336), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7221, LOSS_CLASSIFICATION=0.3599, LOSS_BBOX_REGRESSION=0.3622, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2645 MiB
[RTN] tracker > rodada 17 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2645 MiB, RAM pico=5513 MiB, energia GPU=2017 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.04s, RAM pico=5208 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=24.68 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 17: PRECISION=0.7855, RECALL=0.8856, F1=0.8326, AP_TESE=0.8231, AP_VOC=0.9034, AP50=0.6900, F1_IOU50=0.7097, THRESHOLD=0.5000, PREDICTIONS=345.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8424
[RTN] fl/ckpt > sem melhora: AP atual=0.9034, melhor=0.9106 (rodada 15)
[RTN] fl/srv > rodada 17/30 concluida em 44s; loss_treino=0.7613, F1_val=0.8326, AP_VOC_val=0.9034
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.7147 (classification=0.3430, bbox_regression=0.3717), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7292, LOSS_CLASSIFICATION=0.3582, LOSS_BBOX_REGRESSION=0.3710, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 18 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5617 MiB, energia GPU=1314 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=0.8428 (classification=0.4848, bbox_regression=0.3581), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8678, LOSS_CLASSIFICATION=0.4924, LOSS_BBOX_REGRESSION=0.3754, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2589 MiB
[RTN] tracker > rodada 18 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5568 MiB, energia GPU=1289 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.7905 (classification=0.4252, bbox_regression=0.3653), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.7718 (classification=0.3959, bbox_regression=0.3759), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8463, LOSS_CLASSIFICATION=0.4596, LOSS_BBOX_REGRESSION=0.3866, BOXES=5781.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 18 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2636 MiB, RAM pico=5600 MiB, energia GPU=2338 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.8868 (classification=0.5206, bbox_regression=0.3662), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.6025 (classification=0.2585, bbox_regression=0.3440), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7096, LOSS_CLASSIFICATION=0.3778, LOSS_BBOX_REGRESSION=0.3318, BOXES=896.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2530 MiB
[RTN] tracker > rodada 18 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2530 MiB, RAM pico=5568 MiB, energia GPU=2143 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=0.7309 (classification=0.3547, bbox_regression=0.3762), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.6884 (classification=0.3218, bbox_regression=0.3665), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7977, LOSS_CLASSIFICATION=0.4460, LOSS_BBOX_REGRESSION=0.3517, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2651 MiB, RAM pico=5616 MiB, energia GPU=2014 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.04s, RAM pico=5207 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=26.14 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 18: PRECISION=0.7614, RECALL=0.9281, F1=0.8365, AP_TESE=0.8587, AP_VOC=0.9052, AP50=0.6781, F1_IOU50=0.7069, THRESHOLD=0.5000, PREDICTIONS=373.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8484
[RTN] fl/ckpt > sem melhora: AP atual=0.9052, melhor=0.9106 (rodada 15)
[RTN] fl/srv > rodada 18/30 concluida em 45s; loss_treino=0.7882, F1_val=0.8365, AP_VOC_val=0.9052
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.7141 (classification=0.3551, bbox_regression=0.3591), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7186, LOSS_CLASSIFICATION=0.3500, LOSS_BBOX_REGRESSION=0.3686, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2550 MiB, RAM pico=5622 MiB, energia GPU=1265 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=0.7452 (classification=0.3819, bbox_regression=0.3633), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8711, LOSS_CLASSIFICATION=0.4958, LOSS_BBOX_REGRESSION=0.3753, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2587 MiB
[RTN] tracker > rodada 19 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2587 MiB, RAM pico=5626 MiB, energia GPU=1280 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=0.9241 (classification=0.5372, bbox_regression=0.3869), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.6206 (classification=0.2742, bbox_regression=0.3464), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8296, LOSS_CLASSIFICATION=0.4449, LOSS_BBOX_REGRESSION=0.3847, BOXES=5769.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2643 MiB
[RTN] tracker > rodada 19 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2643 MiB, RAM pico=5574 MiB, energia GPU=2262 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=0.3628 (classification=0.1565, bbox_regression=0.2063), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.6647 (classification=0.3344, bbox_regression=0.3303), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7757, LOSS_CLASSIFICATION=0.4465, LOSS_BBOX_REGRESSION=0.3293, BOXES=871.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2518 MiB
[RTN] tracker > rodada 19 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2518 MiB, RAM pico=5536 MiB, energia GPU=2113 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.6999 (classification=0.3407, bbox_regression=0.3592), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.6278 (classification=0.3010, bbox_regression=0.3268), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7895, LOSS_CLASSIFICATION=0.4381, LOSS_BBOX_REGRESSION=0.3514, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2653 MiB
[RTN] tracker > rodada 19 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2653 MiB, RAM pico=5590 MiB, energia GPU=2030 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.04s, RAM pico=5206 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=27.59 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=54, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 19: PRECISION=0.7601, RECALL=0.9216, F1=0.8331, AP_TESE=0.8479, AP_VOC=0.9098, AP50=0.6741, F1_IOU50=0.6913, THRESHOLD=0.5000, PREDICTIONS=371.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8492
[RTN] fl/ckpt > sem melhora: AP atual=0.9098, melhor=0.9106 (rodada 15)
[RTN] fl/srv > rodada 19/30 concluida em 44s; loss_treino=0.7968, F1_val=0.8331, AP_VOC_val=0.9098
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.6700 (classification=0.2967, bbox_regression=0.3733), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7200, LOSS_CLASSIFICATION=0.3514, LOSS_BBOX_REGRESSION=0.3686, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5631 MiB, energia GPU=1320 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.9360 (classification=0.5531, bbox_regression=0.3829), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8625, LOSS_CLASSIFICATION=0.4906, LOSS_BBOX_REGRESSION=0.3719, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2591 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2591 MiB, RAM pico=5541 MiB, energia GPU=1328 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.9608 (classification=0.5489, bbox_regression=0.4119), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.7465 (classification=0.3832, bbox_regression=0.3633), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8494, LOSS_CLASSIFICATION=0.4699, LOSS_BBOX_REGRESSION=0.3795, BOXES=5740.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 20 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2640 MiB, RAM pico=5535 MiB, energia GPU=2360 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.6645 (classification=0.3261, bbox_regression=0.3385), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.4368 (classification=0.1521, bbox_regression=0.2846), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.6723, LOSS_CLASSIFICATION=0.3480, LOSS_BBOX_REGRESSION=0.3244, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2532 MiB
[RTN] tracker > rodada 20 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2532 MiB, RAM pico=5565 MiB, energia GPU=2181 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.5879 (classification=0.2516, bbox_regression=0.3363), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.8271 (classification=0.4374, bbox_regression=0.3897), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8014, LOSS_CLASSIFICATION=0.4507, LOSS_BBOX_REGRESSION=0.3507, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2652 MiB, RAM pico=5609 MiB, energia GPU=2036 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.04s, RAM pico=5209 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=29.04 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=39, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 20: PRECISION=0.7613, RECALL=0.9379, F1=0.8404, AP_TESE=0.8679, AP_VOC=0.9156, AP50=0.6486, F1_IOU50=0.6881, THRESHOLD=0.5000, PREDICTIONS=377.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8512
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9106 -> 0.9156 na rodada 20; limiar escolhido=0.60
[RTN] fl/srv > rodada 20/30 concluida em 46s; loss_treino=0.7789, F1_val=0.8404, AP_VOC_val=0.9156
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.7508 (classification=0.3716, bbox_regression=0.3792), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7230, LOSS_CLASSIFICATION=0.3573, LOSS_BBOX_REGRESSION=0.3657, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2551 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2551 MiB, RAM pico=5634 MiB, energia GPU=1354 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=0.9720 (classification=0.5868, bbox_regression=0.3852), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8590, LOSS_CLASSIFICATION=0.4878, LOSS_BBOX_REGRESSION=0.3712, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 21 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2588 MiB, RAM pico=5606 MiB, energia GPU=1286 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.7836 (classification=0.4123, bbox_regression=0.3713), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=0.7590 (classification=0.3990, bbox_regression=0.3600), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8421, LOSS_CLASSIFICATION=0.4574, LOSS_BBOX_REGRESSION=0.3847, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2643 MiB
[RTN] tracker > rodada 21 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2643 MiB, RAM pico=5624 MiB, energia GPU=2295 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.6381 (classification=0.2867, bbox_regression=0.3514), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=0.5736 (classification=0.2695, bbox_regression=0.3041), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.6693, LOSS_CLASSIFICATION=0.3370, LOSS_BBOX_REGRESSION=0.3323, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 21 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2524 MiB, RAM pico=5561 MiB, energia GPU=2107 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.5395 (classification=0.2174, bbox_regression=0.3221), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=0.6244 (classification=0.2741, bbox_regression=0.3503), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.6965, LOSS_CLASSIFICATION=0.3496, LOSS_BBOX_REGRESSION=0.3470, BOXES=3207.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2648 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2648 MiB, RAM pico=5600 MiB, energia GPU=2019 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.04s, RAM pico=5208 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=30.49 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 21: PRECISION=0.7790, RECALL=0.9216, F1=0.8443, AP_TESE=0.8518, AP_VOC=0.9096, AP50=0.6795, F1_IOU50=0.7156, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8543
[RTN] fl/ckpt > sem melhora: AP atual=0.9096, melhor=0.9156 (rodada 20)
[RTN] fl/srv > rodada 21/30 concluida em 44s; loss_treino=0.7529, F1_val=0.8443, AP_VOC_val=0.9096
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.7773 (classification=0.3937, bbox_regression=0.3836), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7234, LOSS_CLASSIFICATION=0.3552, LOSS_BBOX_REGRESSION=0.3682, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 22 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5588 MiB, energia GPU=1371 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.8641 (classification=0.4939, bbox_regression=0.3702), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8684, LOSS_CLASSIFICATION=0.4974, LOSS_BBOX_REGRESSION=0.3710, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2593 MiB
[RTN] tracker > rodada 22 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2593 MiB, RAM pico=5525 MiB, energia GPU=1308 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.7417 (classification=0.3933, bbox_regression=0.3484), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.6693 (classification=0.3371, bbox_regression=0.3322), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8562, LOSS_CLASSIFICATION=0.4719, LOSS_BBOX_REGRESSION=0.3843, BOXES=5745.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 22 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2636 MiB, RAM pico=5577 MiB, energia GPU=2272 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.6288 (classification=0.2902, bbox_regression=0.3386), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=0.4904 (classification=0.1948, bbox_regression=0.2955), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6391, LOSS_CLASSIFICATION=0.3280, LOSS_BBOX_REGRESSION=0.3111, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2527 MiB
[RTN] tracker > rodada 22 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2527 MiB, RAM pico=5654 MiB, energia GPU=2109 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.6442 (classification=0.2941, bbox_regression=0.3501), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=0.5288 (classification=0.2321, bbox_regression=0.2967), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6995, LOSS_CLASSIFICATION=0.3517, LOSS_BBOX_REGRESSION=0.3478, BOXES=3187.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2646 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2646 MiB, RAM pico=5576 MiB, energia GPU=2023 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.04s, RAM pico=5206 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=31.94 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 22: PRECISION=0.7669, RECALL=0.9248, F1=0.8385, AP_TESE=0.8600, AP_VOC=0.9120, AP50=0.6904, F1_IOU50=0.7111, THRESHOLD=0.5000, PREDICTIONS=369.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8502
[RTN] fl/ckpt > sem melhora: AP atual=0.9120, melhor=0.9156 (rodada 20)
[RTN] fl/srv > rodada 22/30 concluida em 44s; loss_treino=0.7513, F1_val=0.8385, AP_VOC_val=0.9120
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.7112 (classification=0.3473, bbox_regression=0.3639), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7138, LOSS_CLASSIFICATION=0.3481, LOSS_BBOX_REGRESSION=0.3657, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2552 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2552 MiB, RAM pico=5607 MiB, energia GPU=1335 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.8466 (classification=0.4690, bbox_regression=0.3776), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8710, LOSS_CLASSIFICATION=0.5005, LOSS_BBOX_REGRESSION=0.3705, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 23 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2589 MiB, RAM pico=5596 MiB, energia GPU=1298 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.7218 (classification=0.3714, bbox_regression=0.3504), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.8458 (classification=0.4695, bbox_regression=0.3763), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8216, LOSS_CLASSIFICATION=0.4447, LOSS_BBOX_REGRESSION=0.3769, BOXES=5762.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 23 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2638 MiB, RAM pico=5588 MiB, energia GPU=2327 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=2.2602 (classification=2.0353, bbox_regression=0.2249), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.6833 (classification=0.3184, bbox_regression=0.3648), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7228, LOSS_CLASSIFICATION=0.4019, LOSS_BBOX_REGRESSION=0.3209, BOXES=887.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2528 MiB
[RTN] tracker > rodada 23 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2528 MiB, RAM pico=5528 MiB, energia GPU=2154 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.7144 (classification=0.3589, bbox_regression=0.3555), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.5612 (classification=0.2358, bbox_regression=0.3254), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7432, LOSS_CLASSIFICATION=0.3909, LOSS_BBOX_REGRESSION=0.3523, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2650 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2650 MiB, RAM pico=5558 MiB, energia GPU=2000 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.04s, RAM pico=5203 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=33.40 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=45, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 23: PRECISION=0.7657, RECALL=0.9183, F1=0.8351, AP_TESE=0.8473, AP_VOC=0.9096, AP50=0.6590, F1_IOU50=0.6895, THRESHOLD=0.5000, PREDICTIONS=367.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8487
[RTN] fl/ckpt > sem melhora: AP atual=0.9096, melhor=0.9156 (rodada 20)
[RTN] fl/srv > rodada 23/30 concluida em 44s; loss_treino=0.7711, F1_val=0.8351, AP_VOC_val=0.9096
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.7064 (classification=0.3342, bbox_regression=0.3722), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7196, LOSS_CLASSIFICATION=0.3544, LOSS_BBOX_REGRESSION=0.3652, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.3s (6.3s/epoca), VRAM pico=2548 MiB, RAM pico=5620 MiB, energia GPU=1346 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=1.0476 (classification=0.6427, bbox_regression=0.4049), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8551, LOSS_CLASSIFICATION=0.4840, LOSS_BBOX_REGRESSION=0.3712, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2595 MiB
[RTN] tracker > rodada 24 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2595 MiB, RAM pico=5557 MiB, energia GPU=1310 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.8817 (classification=0.4945, bbox_regression=0.3872), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.8408 (classification=0.4618, bbox_regression=0.3790), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8379, LOSS_CLASSIFICATION=0.4564, LOSS_BBOX_REGRESSION=0.3815, BOXES=5796.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 24 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2639 MiB, RAM pico=5569 MiB, energia GPU=2285 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=2.9137 (classification=2.6110, bbox_regression=0.3027), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.5852 (classification=0.2375, bbox_regression=0.3477), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6961, LOSS_CLASSIFICATION=0.3740, LOSS_BBOX_REGRESSION=0.3221, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2523 MiB
[RTN] tracker > rodada 24 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2523 MiB, RAM pico=5566 MiB, energia GPU=2160 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.6628 (classification=0.2986, bbox_regression=0.3642), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.7118 (classification=0.3439, bbox_regression=0.3679), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6836, LOSS_CLASSIFICATION=0.3341, LOSS_BBOX_REGRESSION=0.3495, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2651 MiB, RAM pico=5601 MiB, energia GPU=2054 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.04s, RAM pico=5198 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=34.85 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 24: PRECISION=0.7650, RECALL=0.9150, F1=0.8333, AP_TESE=0.8524, AP_VOC=0.9175, AP50=0.6952, F1_IOU50=0.7054, THRESHOLD=0.5000, PREDICTIONS=366.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8450
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9156 -> 0.9175 na rodada 24; limiar escolhido=0.60
[RTN] fl/srv > rodada 24/30 concluida em 45s; loss_treino=0.7543, F1_val=0.8333, AP_VOC_val=0.9175
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.7956 (classification=0.4318, bbox_regression=0.3638), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7200, LOSS_CLASSIFICATION=0.3559, LOSS_BBOX_REGRESSION=0.3641, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2551 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2551 MiB, RAM pico=5611 MiB, energia GPU=1480 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7598 (classification=0.4238, bbox_regression=0.3360), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8463, LOSS_CLASSIFICATION=0.4749, LOSS_BBOX_REGRESSION=0.3714, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 25 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2589 MiB, RAM pico=5606 MiB, energia GPU=1314 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.7895 (classification=0.4116, bbox_regression=0.3779), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.7646 (classification=0.4030, bbox_regression=0.3616), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8433, LOSS_CLASSIFICATION=0.4640, LOSS_BBOX_REGRESSION=0.3793, BOXES=5723.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2636 MiB
[RTN] tracker > rodada 25 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2636 MiB, RAM pico=5626 MiB, energia GPU=2297 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.6784 (classification=0.2996, bbox_regression=0.3788), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.7384 (classification=0.3777, bbox_regression=0.3607), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6871, LOSS_CLASSIFICATION=0.3686, LOSS_BBOX_REGRESSION=0.3186, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2525 MiB
[RTN] tracker > rodada 25 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2525 MiB, RAM pico=5554 MiB, energia GPU=2142 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.5668 (classification=0.2437, bbox_regression=0.3231), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.6937 (classification=0.3217, bbox_regression=0.3720), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7328, LOSS_CLASSIFICATION=0.3904, LOSS_BBOX_REGRESSION=0.3424, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2643 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2643 MiB, RAM pico=5573 MiB, energia GPU=1983 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.04s, RAM pico=5198 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=36.30 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 25: PRECISION=0.7705, RECALL=0.9216, F1=0.8393, AP_TESE=0.8565, AP_VOC=0.9153, AP50=0.6936, F1_IOU50=0.7143, THRESHOLD=0.5000, PREDICTIONS=366.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8515
[RTN] fl/ckpt > sem melhora: AP atual=0.9153, melhor=0.9175 (rodada 24)
[RTN] fl/srv > rodada 25/30 concluida em 45s; loss_treino=0.7634, F1_val=0.8393, AP_VOC_val=0.9153
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.6919 (classification=0.3269, bbox_regression=0.3650), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7181, LOSS_CLASSIFICATION=0.3538, LOSS_BBOX_REGRESSION=0.3643, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2550 MiB
[RTN] tracker > rodada 26 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2550 MiB, RAM pico=5627 MiB, energia GPU=1400 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.8249 (classification=0.4578, bbox_regression=0.3671), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8651, LOSS_CLASSIFICATION=0.4929, LOSS_BBOX_REGRESSION=0.3722, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2597 MiB
[RTN] tracker > rodada 26 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2597 MiB, RAM pico=5571 MiB, energia GPU=1320 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=1.0115 (classification=0.5975, bbox_regression=0.4140), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.7564 (classification=0.4097, bbox_regression=0.3466), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8510, LOSS_CLASSIFICATION=0.4772, LOSS_BBOX_REGRESSION=0.3738, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2639 MiB
[RTN] tracker > rodada 26 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2639 MiB, RAM pico=5570 MiB, energia GPU=2293 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.5334 (classification=0.2517, bbox_regression=0.2817), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.5226 (classification=0.2161, bbox_regression=0.3065), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6498, LOSS_CLASSIFICATION=0.3333, LOSS_BBOX_REGRESSION=0.3165, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2523 MiB
[RTN] tracker > rodada 26 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2523 MiB, RAM pico=5629 MiB, energia GPU=2115 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.5604 (classification=0.2311, bbox_regression=0.3292), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.5830 (classification=0.2708, bbox_regression=0.3122), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6969, LOSS_CLASSIFICATION=0.3447, LOSS_BBOX_REGRESSION=0.3521, BOXES=3224.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2643 MiB
[RTN] tracker > rodada 26 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2643 MiB, RAM pico=5549 MiB, energia GPU=1961 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.04s, RAM pico=5198 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=37.75 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=52, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 26: PRECISION=0.7620, RECALL=0.9314, F1=0.8382, AP_TESE=0.8620, AP_VOC=0.9174, AP50=0.6831, F1_IOU50=0.7029, THRESHOLD=0.5000, PREDICTIONS=374.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8488
[RTN] fl/ckpt > sem melhora: AP atual=0.9174, melhor=0.9175 (rodada 24)
[RTN] fl/srv > rodada 26/30 concluida em 45s; loss_treino=0.7507, F1_val=0.8382, AP_VOC_val=0.9174
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.7154 (classification=0.3488, bbox_regression=0.3666), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7213, LOSS_CLASSIFICATION=0.3575, LOSS_BBOX_REGRESSION=0.3638, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2551 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2551 MiB, RAM pico=5630 MiB, energia GPU=1440 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.9136 (classification=0.5279, bbox_regression=0.3857), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8713, LOSS_CLASSIFICATION=0.4971, LOSS_BBOX_REGRESSION=0.3742, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2591 MiB
[RTN] tracker > rodada 27 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2591 MiB, RAM pico=5597 MiB, energia GPU=1358 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.7971 (classification=0.4127, bbox_regression=0.3845), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=0.8546 (classification=0.4569, bbox_regression=0.3977), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8281, LOSS_CLASSIFICATION=0.4498, LOSS_BBOX_REGRESSION=0.3783, BOXES=5747.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2635 MiB
[RTN] tracker > rodada 27 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2635 MiB, RAM pico=5623 MiB, energia GPU=2297 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.7098 (classification=0.3718, bbox_regression=0.3380), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.5789 (classification=0.2375, bbox_regression=0.3414), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7368, LOSS_CLASSIFICATION=0.4111, LOSS_BBOX_REGRESSION=0.3257, BOXES=841.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 27 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2522 MiB, RAM pico=5550 MiB, energia GPU=2094 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.6960 (classification=0.3454, bbox_regression=0.3505), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.7251 (classification=0.3625, bbox_regression=0.3627), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7227, LOSS_CLASSIFICATION=0.3728, LOSS_BBOX_REGRESSION=0.3499, BOXES=3200.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2647 MiB
[RTN] tracker > rodada 27 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2647 MiB, RAM pico=5616 MiB, energia GPU=1970 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.04s, RAM pico=5199 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=39.20 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 27: PRECISION=0.7744, RECALL=0.9085, F1=0.8361, AP_TESE=0.8455, AP_VOC=0.9120, AP50=0.6833, F1_IOU50=0.7068, THRESHOLD=0.5000, PREDICTIONS=359.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8464
[RTN] fl/ckpt > sem melhora: AP atual=0.9120, melhor=0.9175 (rodada 24)
[RTN] fl/srv > rodada 27/30 concluida em 45s; loss_treino=0.7727, F1_val=0.8361, AP_VOC_val=0.9120
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7986 (classification=0.4009, bbox_regression=0.3977), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7246, LOSS_CLASSIFICATION=0.3614, LOSS_BBOX_REGRESSION=0.3633, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2551 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2551 MiB, RAM pico=5600 MiB, energia GPU=1406 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.8870 (classification=0.4937, bbox_regression=0.3933), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8630, LOSS_CLASSIFICATION=0.4904, LOSS_BBOX_REGRESSION=0.3726, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2597 MiB
[RTN] tracker > rodada 28 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2597 MiB, RAM pico=5570 MiB, energia GPU=1295 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.7947 (classification=0.4008, bbox_regression=0.3938), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.8295 (classification=0.4442, bbox_regression=0.3853), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8446, LOSS_CLASSIFICATION=0.4679, LOSS_BBOX_REGRESSION=0.3768, BOXES=5765.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 28 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2639 MiB, RAM pico=5580 MiB, energia GPU=2294 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.5211 (classification=0.2042, bbox_regression=0.3169), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.5540 (classification=0.2253, bbox_regression=0.3287), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7448, LOSS_CLASSIFICATION=0.4181, LOSS_BBOX_REGRESSION=0.3267, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2525 MiB
[RTN] tracker > rodada 28 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2525 MiB, RAM pico=5625 MiB, energia GPU=2110 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=0.9458 (classification=0.5172, bbox_regression=0.4286), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.7922 (classification=0.4287, bbox_regression=0.3636), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7286, LOSS_CLASSIFICATION=0.3793, LOSS_BBOX_REGRESSION=0.3493, BOXES=3248.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2651 MiB, RAM pico=5528 MiB, energia GPU=1984 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.04s, RAM pico=5199 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=40.66 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 28: PRECISION=0.7762, RECALL=0.9183, F1=0.8413, AP_TESE=0.8540, AP_VOC=0.9166, AP50=0.6731, F1_IOU50=0.7006, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8477
[RTN] fl/ckpt > sem melhora: AP atual=0.9166, melhor=0.9175 (rodada 24)
[RTN] fl/srv > rodada 28/30 concluida em 44s; loss_treino=0.7794, F1_val=0.8413, AP_VOC_val=0.9166
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.6605 (classification=0.3098, bbox_regression=0.3507), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7242, LOSS_CLASSIFICATION=0.3589, LOSS_BBOX_REGRESSION=0.3652, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 29 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5617 MiB, energia GPU=1456 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=0.8069 (classification=0.4310, bbox_regression=0.3759), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8630, LOSS_CLASSIFICATION=0.4894, LOSS_BBOX_REGRESSION=0.3737, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 29 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5621 MiB, energia GPU=1320 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=1.0698 (classification=0.6994, bbox_regression=0.3704), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.8576 (classification=0.4801, bbox_regression=0.3775), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8416, LOSS_CLASSIFICATION=0.4631, LOSS_BBOX_REGRESSION=0.3785, BOXES=5775.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 29 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2638 MiB, RAM pico=5610 MiB, energia GPU=2381 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=0.8028 (classification=0.4319, bbox_regression=0.3709), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.4702 (classification=0.2219, bbox_regression=0.2483), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6684, LOSS_CLASSIFICATION=0.3650, LOSS_BBOX_REGRESSION=0.3035, BOXES=752.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 29 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2524 MiB, RAM pico=5560 MiB, energia GPU=2054 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.6087 (classification=0.2624, bbox_regression=0.3463), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.7245 (classification=0.3621, bbox_regression=0.3624), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7101, LOSS_CLASSIFICATION=0.3684, LOSS_BBOX_REGRESSION=0.3417, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2647 MiB
[RTN] tracker > rodada 29 cliente 4: treino=9.5s (9.4s/epoca), VRAM pico=2647 MiB, RAM pico=5588 MiB, energia GPU=2050 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.04s, RAM pico=5201 MiB (+4; modelos em memoria=969 MiB), comunicacao acumulada=42.11 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 29: PRECISION=0.7814, RECALL=0.9346, F1=0.8512, AP_TESE=0.8642, AP_VOC=0.9179, AP50=0.6700, F1_IOU50=0.7054, THRESHOLD=0.5000, PREDICTIONS=366.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8563
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9175 -> 0.9179 na rodada 29; limiar escolhido=0.55
[RTN] fl/srv > rodada 29/30 concluida em 46s; loss_treino=0.7564, F1_val=0.8512, AP_VOC_val=0.9179
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.8004 (classification=0.4161, bbox_regression=0.3842), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7256, LOSS_CLASSIFICATION=0.3620, LOSS_BBOX_REGRESSION=0.3636, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 30 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5616 MiB, energia GPU=1410 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9532 (classification=0.5411, bbox_regression=0.4121), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8691, LOSS_CLASSIFICATION=0.4953, LOSS_BBOX_REGRESSION=0.3738, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 30 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2588 MiB, RAM pico=5581 MiB, energia GPU=1269 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.7057 (classification=0.3395, bbox_regression=0.3662), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.9345 (classification=0.5438, bbox_regression=0.3907), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8146, LOSS_CLASSIFICATION=0.4397, LOSS_BBOX_REGRESSION=0.3749, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 30 cliente 2: treino=10.1s (10.1s/epoca), VRAM pico=2637 MiB, RAM pico=5602 MiB, energia GPU=2228 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.5258 (classification=0.2225, bbox_regression=0.3033), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.5603 (classification=0.2546, bbox_regression=0.3058), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7137, LOSS_CLASSIFICATION=0.3915, LOSS_BBOX_REGRESSION=0.3223, BOXES=806.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2521 MiB
[RTN] tracker > rodada 30 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2521 MiB, RAM pico=5582 MiB, energia GPU=2107 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.8097 (classification=0.4353, bbox_regression=0.3744), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.6053 (classification=0.2748, bbox_regression=0.3305), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7119, LOSS_CLASSIFICATION=0.3677, LOSS_BBOX_REGRESSION=0.3442, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2644 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2644 MiB, RAM pico=5554 MiB, energia GPU=2043 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.04s, RAM pico=5200 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=43.56 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 30: PRECISION=0.7790, RECALL=0.9216, F1=0.8443, AP_TESE=0.8544, AP_VOC=0.9139, AP50=0.6822, F1_IOU50=0.7156, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8472
[RTN] fl/ckpt > sem melhora: AP atual=0.9139, melhor=0.9179 (rodada 29)
[RTN] fl/srv > rodada 30/30 concluida em 45s; loss_treino=0.7618, F1_val=0.8443, AP_VOC_val=0.9139
[RTN] OK: treino federado (fedbn) | 1368.5s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 29 com limiar 0.55
[RTN] rtn/aval > teste c0 1/2: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c0 2/2: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c1 1/4: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=42, acertos(IoU 0.1)=20
[RTN] rtn/aval > teste c1 2/4: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste c1 3/4: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > teste c1 4/4: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=12, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste c2 1/7: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > teste c2 2/7: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=18, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste c2 3/7: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=32, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste c2 4/7: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=50, acertos(IoU 0.1)=36
[RTN] rtn/aval > teste c2 5/7: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=54, acertos(IoU 0.1)=39
[RTN] rtn/aval > teste c2 6/7: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c2 7/7: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=27, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste c3 1/12: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste c3 2/12: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c3 3/12: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 4/12: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=18, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste c3 5/12: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c3 6/12: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 7/12: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c3 8/12: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste c3 9/12: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 10/12: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste c3 11/12: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste c3 12/12: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste c4 1/15: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste c4 2/15: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste c4 3/15: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste c4 4/15: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste c4 5/15: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c4 6/15: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c4 7/15: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=20, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste c4 8/15: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste c4 9/15: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste c4 10/15: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c4 11/15: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=24, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste c4 12/15: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste c4 13/15: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=25, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste c4 14/15: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=26, acertos(IoU 0.1)=24
[RTN] rtn/aval > teste c4 15/15: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=31, acertos(IoU 0.1)=26
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8049, RECALL=0.9072, F1=0.8530, AP_TESE=0.8610, AP_VOC=0.9210, AP50=0.7125, F1_IOU50=0.7397, THRESHOLD=0.5000, PREDICTIONS=692.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.55 (escolhido na validacao): PRECISION=0.8391, RECALL=0.8664, F1=0.8526, AP_TESE=0.8282, AP_VOC=0.9210, AP50=0.7125, F1_IOU50=0.7388, THRESHOLD=0.5500, PREDICTIONS=634.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.033s +- 0.004s, RAM +35 MiB (modelos em memoria=969 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.059s +- 0.001s, RAM +131 MiB (modelos em memoria=1662 MiB)
[RTN] OK: escalabilidade da agregacao | 0.9s
[codecarbon WARNING @ 09:32:54] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.56 GB (download 21.78 + upload 21.78) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.5 s |
[RTN] tracker > | tempo medio por epoca local | 8.5 s |
[RTN] tracker > | pico de VRAM num cliente | 2655 MiB |
[RTN] tracker > | pico de RAM (processo) | 5716 MiB |
[RTN] tracker > | energia da GPU nos clientes | 78.8 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.04 s |
[RTN] tracker > | pico de RAM na agregacao | +138 MiB medidos; 969 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.033, 10: 0.059 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 43: ok em 0.39 h
[RTN] sementes > ===== semente 44 (3/5) =====
[RTN] rtn/run > experimento federado: retinanet-fedbn
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fedbn-3/input codigo=/nfs/tmp/bernardozschaber/fedbn-3/input output=/output/seed_44
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fedbn', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_44', 'RETINA_SEED': '44', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=44, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 59 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/Annotation.csv (113694 bytes)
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
[RTN] fl/srv > estrategia=fedbn; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.2 MB (97/362 tensores; BatchNorm: 265 tensores, locais)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.4s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 09:33:07] offline tracker init
[codecarbon WARNING @ 09:33:07] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fedbn-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_44/tracker
[RTN] OK: montar servidor e clientes | 2.9s
[RTN] INICIO: treino federado (fedbn)
[RTN] fl/srv > INICIO: fedbn, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[15, 14, 7, 10]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fedbn-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.1924 (classification=1.5869, bbox_regression=0.6056), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.4876, LOSS_CLASSIFICATION=1.8750, LOSS_BBOX_REGRESSION=0.6126, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 1 cliente 0: treino=7.2s (7.2s/epoca), VRAM pico=2548 MiB, RAM pico=3256 MiB, energia GPU=1531 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[34, 20, 13, 34]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=3.5147 (classification=2.9037, bbox_regression=0.6110), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.6909, LOSS_CLASSIFICATION=2.0944, LOSS_BBOX_REGRESSION=0.5965, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2584 MiB
[RTN] tracker > rodada 1 cliente 1: treino=5.6s (5.6s/epoca), VRAM pico=2584 MiB, RAM pico=3436 MiB, energia GPU=1135 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[3, 48, 8, 48]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.4946 (classification=1.8888, bbox_regression=0.6059), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=1.9765 (classification=1.3954, bbox_regression=0.5811), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.8558, LOSS_CLASSIFICATION=2.2706, LOSS_BBOX_REGRESSION=0.5851, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2639 MiB
[RTN] tracker > rodada 1 cliente 2: treino=10.0s (10.0s/epoca), VRAM pico=2639 MiB, RAM pico=3487 MiB, energia GPU=2228 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[5, 4, 2, 3]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=2.6956 (classification=2.0360, bbox_regression=0.6595), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.4394 (classification=1.8482, bbox_regression=0.5912), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=3.1212, LOSS_CLASSIFICATION=2.5300, LOSS_BBOX_REGRESSION=0.5912, BOXES=856.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2520 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.4s (9.4s/epoca), VRAM pico=2520 MiB, RAM pico=3691 MiB, energia GPU=2110 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[52, 3, 4, 16]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=2.1802 (classification=1.5788, bbox_regression=0.6014), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=1.9771 (classification=1.3839, bbox_regression=0.5932), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.7087, LOSS_CLASSIFICATION=2.1034, LOSS_BBOX_REGRESSION=0.6052, BOXES=3179.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 1 cliente 4: treino=8.9s (8.9s/epoca), VRAM pico=2652 MiB, RAM pico=3849 MiB, energia GPU=1971 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.04s, RAM pico=3891 MiB (+136; modelos em memoria=969 MiB), comunicacao acumulada=1.45 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=11, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=13, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=19, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=14, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=6, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] fl/valid > rodada 1: PRECISION=0.3800, RECALL=0.1242, F1=0.1872, AP_TESE=0.0682, AP_VOC=0.2370, AP50=0.0319, F1_IOU50=0.0542, THRESHOLD=0.5000, PREDICTIONS=100.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.3000, F1_BEST_THRESHOLD=0.3093
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.2370 na rodada 1; limiar escolhido=0.30
[RTN] fl/srv > rodada 1/30 concluida em 45s; loss_treino=2.8078, F1_val=0.1872, AP_VOC_val=0.2370
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.3633 (classification=0.7433, bbox_regression=0.6200), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.4676, LOSS_CLASSIFICATION=0.8698, LOSS_BBOX_REGRESSION=0.5978, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.2s (6.2s/epoca), VRAM pico=2548 MiB, RAM pico=4601 MiB, energia GPU=1348 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.6273 (classification=1.0421, bbox_regression=0.5852), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.6282, LOSS_CLASSIFICATION=1.0432, LOSS_BBOX_REGRESSION=0.5850, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 2 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2586 MiB, RAM pico=4588 MiB, energia GPU=1197 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.7363 (classification=1.1463, bbox_regression=0.5900), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=1.4875 (classification=0.9030, bbox_regression=0.5845), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.8058, LOSS_CLASSIFICATION=1.2347, LOSS_BBOX_REGRESSION=0.5711, BOXES=5812.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2638 MiB, RAM pico=4738 MiB, energia GPU=2265 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
/nfs/tmp/bernardozschaber/fedbn-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=2.1980 (classification=1.5861, bbox_regression=0.6119), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=6.8145 (classification=6.3559, bbox_regression=0.4586), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.5405, LOSS_CLASSIFICATION=1.9784, LOSS_BBOX_REGRESSION=0.5622, BOXES=811.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 2 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2522 MiB, RAM pico=4871 MiB, energia GPU=2111 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=1.9719 (classification=1.3624, bbox_regression=0.6095), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=1.6185 (classification=1.0443, bbox_regression=0.5742), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.8983, LOSS_CLASSIFICATION=1.3077, LOSS_BBOX_REGRESSION=0.5906, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2638 MiB
[RTN] tracker > rodada 2 cliente 4: treino=8.7s (8.7s/epoca), VRAM pico=2638 MiB, RAM pico=4966 MiB, energia GPU=1926 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.04s, RAM pico=5057 MiB (+136; modelos em memoria=969 MiB), comunicacao acumulada=2.90 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=1, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=14, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=38, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=30, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=20, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=13, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=20, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=14, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=24, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=12
[RTN] fl/valid > rodada 2: PRECISION=0.4738, RECALL=0.5033, F1=0.4881, AP_TESE=0.3409, AP_VOC=0.4804, AP50=0.1314, F1_IOU50=0.2567, THRESHOLD=0.5000, PREDICTIONS=325.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.4881
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.2370 -> 0.4804 na rodada 2; limiar escolhido=0.50
[RTN] fl/srv > rodada 2/30 concluida em 44s; loss_treino=1.9255, F1_val=0.4881, AP_VOC_val=0.4804
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.0615 (classification=0.4806, bbox_regression=0.5808), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1208, LOSS_CLASSIFICATION=0.5556, LOSS_BBOX_REGRESSION=0.5652, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2550 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2550 MiB, RAM pico=5419 MiB, energia GPU=1402 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.5652 (classification=0.9859, bbox_regression=0.5794), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4588, LOSS_CLASSIFICATION=0.8923, LOSS_BBOX_REGRESSION=0.5665, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2586 MiB
[RTN] tracker > rodada 3 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2586 MiB, RAM pico=5424 MiB, energia GPU=1203 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=2.5983 (classification=2.0303, bbox_regression=0.5680), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.2569 (classification=0.7259, bbox_regression=0.5310), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.6606, LOSS_CLASSIFICATION=1.1116, LOSS_BBOX_REGRESSION=0.5490, BOXES=5803.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2634 MiB, RAM pico=5439 MiB, energia GPU=1856 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=6.1775 (classification=5.7387, bbox_regression=0.4389), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=1.0548 (classification=0.5176, bbox_regression=0.5371), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.5700, LOSS_CLASSIFICATION=1.0177, LOSS_BBOX_REGRESSION=0.5522, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2527 MiB
[RTN] tracker > rodada 3 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2527 MiB, RAM pico=5400 MiB, energia GPU=1910 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.1546 (classification=0.5883, bbox_regression=0.5663), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.4749 (classification=0.9304, bbox_regression=0.5445), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.6014, LOSS_CLASSIFICATION=1.0411, LOSS_BBOX_REGRESSION=0.5603, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2645 MiB
[RTN] tracker > rodada 3 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2645 MiB, RAM pico=5443 MiB, energia GPU=2091 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.04s, RAM pico=5341 MiB (+116; modelos em memoria=969 MiB), comunicacao acumulada=4.36 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=13, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=40, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=21, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=18, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=56, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=17, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=11, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=40, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=21, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=27, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=32, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=22, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 3: PRECISION=0.5012, RECALL=0.6601, F1=0.5698, AP_TESE=0.5413, AP_VOC=0.6772, AP50=0.2437, F1_IOU50=0.3131, THRESHOLD=0.5000, PREDICTIONS=403.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.6175
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.4804 -> 0.6772 na rodada 3; limiar escolhido=0.65
[RTN] fl/srv > rodada 3/30 concluida em 46s; loss_treino=1.5167, F1_val=0.5698, AP_VOC_val=0.6772
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=0.8929 (classification=0.3824, bbox_regression=0.5105), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0028, LOSS_CLASSIFICATION=0.4704, LOSS_BBOX_REGRESSION=0.5325, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2550 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2550 MiB, RAM pico=5711 MiB, energia GPU=1403 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.1934 (classification=0.6415, bbox_regression=0.5519), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2884, LOSS_CLASSIFICATION=0.7433, LOSS_BBOX_REGRESSION=0.5450, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2593 MiB
[RTN] tracker > rodada 4 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5689 MiB, energia GPU=1317 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.3044 (classification=0.7718, bbox_regression=0.5326), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.4142 (classification=0.8932, bbox_regression=0.5209), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.3988, LOSS_CLASSIFICATION=0.8733, LOSS_BBOX_REGRESSION=0.5255, BOXES=5791.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 4 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2640 MiB, RAM pico=5703 MiB, energia GPU=2397 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=1.3860 (classification=0.9800, bbox_regression=0.4061), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=1.7840 (classification=1.4080, bbox_regression=0.3760), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.5644, LOSS_CLASSIFICATION=1.0640, LOSS_BBOX_REGRESSION=0.5004, BOXES=852.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2523 MiB
[RTN] tracker > rodada 4 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2523 MiB, RAM pico=5721 MiB, energia GPU=2135 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.2401 (classification=0.6952, bbox_regression=0.5449), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=1.0460 (classification=0.5369, bbox_regression=0.5091), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2356, LOSS_CLASSIFICATION=0.7130, LOSS_BBOX_REGRESSION=0.5226, BOXES=3221.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2645 MiB, RAM pico=5679 MiB, energia GPU=2053 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.03s, RAM pico=5345 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=5.81 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=19, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=32, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=28, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=42, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=20, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=23, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=18, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=13, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=41, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=25, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=31, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=23, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 4: PRECISION=0.5507, RECALL=0.7810, F1=0.6459, AP_TESE=0.6418, AP_VOC=0.7537, AP50=0.3190, F1_IOU50=0.4081, THRESHOLD=0.5000, PREDICTIONS=434.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.6791
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6772 -> 0.7537 na rodada 4; limiar escolhido=0.65
[RTN] fl/srv > rodada 4/30 concluida em 47s; loss_treino=1.3268, F1_val=0.6459, AP_VOC_val=0.7537
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=0.9698 (classification=0.4671, bbox_regression=0.5028), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9768, LOSS_CLASSIFICATION=0.4722, LOSS_BBOX_REGRESSION=0.5045, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2549 MiB
[RTN] tracker > rodada 5 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5665 MiB, energia GPU=1470 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=1.0434 (classification=0.5283, bbox_regression=0.5151), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1964, LOSS_CLASSIFICATION=0.6751, LOSS_BBOX_REGRESSION=0.5213, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2591 MiB
[RTN] tracker > rodada 5 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2591 MiB, RAM pico=5570 MiB, energia GPU=1285 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.2368 (classification=0.7258, bbox_regression=0.5110), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.1116 (classification=0.6075, bbox_regression=0.5041), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.2306, LOSS_CLASSIFICATION=0.7221, LOSS_BBOX_REGRESSION=0.5085, BOXES=5773.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2644 MiB
[RTN] tracker > rodada 5 cliente 2: treino=10.1s (10.1s/epoca), VRAM pico=2644 MiB, RAM pico=5554 MiB, energia GPU=2149 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=2.4835 (classification=2.1135, bbox_regression=0.3700), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=0.9288 (classification=0.4084, bbox_regression=0.5203), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1699, LOSS_CLASSIFICATION=0.6896, LOSS_BBOX_REGRESSION=0.4803, BOXES=829.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=455 MiB, pico=2523 MiB
[RTN] tracker > rodada 5 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2523 MiB, RAM pico=5459 MiB, energia GPU=2154 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=1.0313 (classification=0.5115, bbox_regression=0.5199), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=0.9793 (classification=0.4617, bbox_regression=0.5176), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.0712, LOSS_CLASSIFICATION=0.5736, LOSS_BBOX_REGRESSION=0.4976, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2642 MiB
[RTN] tracker > rodada 5 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2642 MiB, RAM pico=5469 MiB, energia GPU=2062 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.04s, RAM pico=5241 MiB (+46; modelos em memoria=969 MiB), comunicacao acumulada=7.26 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=26, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=36, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=28, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=26, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=18, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=16, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=34, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=19, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 5: PRECISION=0.6373, RECALL=0.8268, F1=0.7198, AP_TESE=0.7179, AP_VOC=0.8079, AP50=0.3221, F1_IOU50=0.4523, THRESHOLD=0.5000, PREDICTIONS=397.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.7321
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7537 -> 0.8079 na rodada 5; limiar escolhido=0.55
[RTN] fl/srv > rodada 5/30 concluida em 46s; loss_treino=1.1376, F1_val=0.7198, AP_VOC_val=0.8079
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=0.9151 (classification=0.4472, bbox_regression=0.4678), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9405, LOSS_CLASSIFICATION=0.4601, LOSS_BBOX_REGRESSION=0.4803, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2547 MiB
[RTN] tracker > rodada 6 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2547 MiB, RAM pico=5621 MiB, energia GPU=1406 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=1.0501 (classification=0.5569, bbox_regression=0.4931), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1104, LOSS_CLASSIFICATION=0.6088, LOSS_BBOX_REGRESSION=0.5016, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2591 MiB
[RTN] tracker > rodada 6 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2591 MiB, RAM pico=5583 MiB, energia GPU=1306 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=1.0436 (classification=0.5399, bbox_regression=0.5037), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.0703 (classification=0.5988, bbox_regression=0.4714), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1000, LOSS_CLASSIFICATION=0.6154, LOSS_BBOX_REGRESSION=0.4846, BOXES=5801.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.0s (10.0s/epoca), VRAM pico=2639 MiB, RAM pico=5631 MiB, energia GPU=2146 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=0.8572 (classification=0.5079, bbox_regression=0.3493), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=0.9556 (classification=0.4797, bbox_regression=0.4758), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9722, LOSS_CLASSIFICATION=0.5247, LOSS_BBOX_REGRESSION=0.4474, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2529 MiB
[RTN] tracker > rodada 6 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2529 MiB, RAM pico=5594 MiB, energia GPU=2124 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=0.9898 (classification=0.5040, bbox_regression=0.4859), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=1.4253 (classification=0.9517, bbox_regression=0.4736), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0682, LOSS_CLASSIFICATION=0.5921, LOSS_BBOX_REGRESSION=0.4761, BOXES=3195.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.5s (9.4s/epoca), VRAM pico=2647 MiB, RAM pico=5620 MiB, energia GPU=2051 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.04s, RAM pico=5247 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=8.71 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=22, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=10, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=16, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 6: PRECISION=0.7214, RECALL=0.8464, F1=0.7789, AP_TESE=0.7586, AP_VOC=0.8466, AP50=0.4502, F1_IOU50=0.5474, THRESHOLD=0.5000, PREDICTIONS=359.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8053
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8079 -> 0.8466 na rodada 6; limiar escolhido=0.55
[RTN] fl/srv > rodada 6/30 concluida em 45s; loss_treino=1.0399, F1_val=0.7789, AP_VOC_val=0.8466
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.8110 (classification=0.3643, bbox_regression=0.4467), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8535, LOSS_CLASSIFICATION=0.3992, LOSS_BBOX_REGRESSION=0.4543, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2551 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2551 MiB, RAM pico=5582 MiB, energia GPU=1406 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=0.9930 (classification=0.5165, bbox_regression=0.4766), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0773, LOSS_CLASSIFICATION=0.5982, LOSS_BBOX_REGRESSION=0.4791, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2587 MiB
[RTN] tracker > rodada 7 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2587 MiB, RAM pico=5543 MiB, energia GPU=1280 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=1.0269 (classification=0.5588, bbox_regression=0.4682), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=0.9387 (classification=0.4880, bbox_regression=0.4507), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0320, LOSS_CLASSIFICATION=0.5621, LOSS_BBOX_REGRESSION=0.4700, BOXES=5782.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2635 MiB
[RTN] tracker > rodada 7 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2635 MiB, RAM pico=5566 MiB, energia GPU=2177 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=1.0275 (classification=0.5776, bbox_regression=0.4499), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=1.1507 (classification=0.7435, bbox_regression=0.4072), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9146, LOSS_CLASSIFICATION=0.4901, LOSS_BBOX_REGRESSION=0.4245, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2528 MiB
[RTN] tracker > rodada 7 cliente 3: treino=10.0s (9.9s/epoca), VRAM pico=2528 MiB, RAM pico=5478 MiB, energia GPU=2186 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=0.9199 (classification=0.4370, bbox_regression=0.4829), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=0.9296 (classification=0.5233, bbox_regression=0.4063), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9205, LOSS_CLASSIFICATION=0.4725, LOSS_BBOX_REGRESSION=0.4480, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2642 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2642 MiB, RAM pico=5527 MiB, energia GPU=2035 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.04s, RAM pico=5298 MiB (+88; modelos em memoria=969 MiB), comunicacao acumulada=10.16 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=29, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=37, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=25
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=14, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=9, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=24, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=15, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 7: PRECISION=0.7370, RECALL=0.8333, F1=0.7822, AP_TESE=0.7595, AP_VOC=0.8487, AP50=0.4209, F1_IOU50=0.5429, THRESHOLD=0.5000, PREDICTIONS=346.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8079
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8466 -> 0.8487 na rodada 7; limiar escolhido=0.55
[RTN] fl/srv > rodada 7/30 concluida em 45s; loss_treino=0.9585, F1_val=0.7822, AP_VOC_val=0.8487
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.8403 (classification=0.4120, bbox_regression=0.4283), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8186, LOSS_CLASSIFICATION=0.3881, LOSS_BBOX_REGRESSION=0.4304, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2550 MiB
[RTN] tracker > rodada 8 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2550 MiB, RAM pico=5665 MiB, energia GPU=1439 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=0.9962 (classification=0.5447, bbox_regression=0.4516), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0233, LOSS_CLASSIFICATION=0.5655, LOSS_BBOX_REGRESSION=0.4578, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2586 MiB
[RTN] tracker > rodada 8 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2586 MiB, RAM pico=5588 MiB, energia GPU=1276 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=0.9806 (classification=0.5275, bbox_regression=0.4531), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=0.9190 (classification=0.4708, bbox_regression=0.4482), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0302, LOSS_CLASSIFICATION=0.5795, LOSS_BBOX_REGRESSION=0.4507, BOXES=5781.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2636 MiB
[RTN] tracker > rodada 8 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2636 MiB, RAM pico=5636 MiB, energia GPU=2227 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=0.9941 (classification=0.5511, bbox_regression=0.4430), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.7416 (classification=0.3492, bbox_regression=0.3924), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9481, LOSS_CLASSIFICATION=0.5530, LOSS_BBOX_REGRESSION=0.3951, BOXES=896.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2526 MiB
[RTN] tracker > rodada 8 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2526 MiB, RAM pico=5601 MiB, energia GPU=2101 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=0.9097 (classification=0.4802, bbox_regression=0.4296), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=0.8370 (classification=0.4168, bbox_regression=0.4202), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9233, LOSS_CLASSIFICATION=0.5012, LOSS_BBOX_REGRESSION=0.4221, BOXES=3217.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 8 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2652 MiB, RAM pico=5607 MiB, energia GPU=2011 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.04s, RAM pico=5301 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=11.62 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=34, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=22, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=16, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=12, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=24, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=16, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 8: PRECISION=0.7365, RECALL=0.8497, F1=0.7891, AP_TESE=0.7669, AP_VOC=0.8572, AP50=0.4548, F1_IOU50=0.5675, THRESHOLD=0.5000, PREDICTIONS=353.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.7955
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8487 -> 0.8572 na rodada 8; limiar escolhido=0.55
[RTN] fl/srv > rodada 8/30 concluida em 45s; loss_treino=0.9540, F1_val=0.7891, AP_VOC_val=0.8572
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.8115 (classification=0.3964, bbox_regression=0.4151), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.7959, LOSS_CLASSIFICATION=0.3822, LOSS_BBOX_REGRESSION=0.4136, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2549 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.7s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5663 MiB, energia GPU=1427 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=0.8255 (classification=0.3962, bbox_regression=0.4293), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9769, LOSS_CLASSIFICATION=0.5366, LOSS_BBOX_REGRESSION=0.4403, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2585 MiB
[RTN] tracker > rodada 9 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2585 MiB, RAM pico=5651 MiB, energia GPU=1314 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=1.0476 (classification=0.6042, bbox_regression=0.4434), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=0.7407 (classification=0.3356, bbox_regression=0.4052), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9451, LOSS_CLASSIFICATION=0.5067, LOSS_BBOX_REGRESSION=0.4385, BOXES=5769.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2640 MiB
[RTN] tracker > rodada 9 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2640 MiB, RAM pico=5600 MiB, energia GPU=2347 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=0.6117 (classification=0.3444, bbox_regression=0.2673), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=0.8229 (classification=0.4473, bbox_regression=0.3756), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9464, LOSS_CLASSIFICATION=0.5682, LOSS_BBOX_REGRESSION=0.3782, BOXES=871.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 9 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2520 MiB, RAM pico=5572 MiB, energia GPU=2206 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=0.8163 (classification=0.4015, bbox_regression=0.4148), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=0.7772 (classification=0.3966, bbox_regression=0.3805), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9128, LOSS_CLASSIFICATION=0.5085, LOSS_BBOX_REGRESSION=0.4043, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2651 MiB, RAM pico=5560 MiB, energia GPU=2065 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.04s, RAM pico=5302 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=13.07 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=30, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=35, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=18, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=26, acertos(IoU 0.1)=25
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=28, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 9: PRECISION=0.8283, RECALL=0.8039, F1=0.8159, AP_TESE=0.7492, AP_VOC=0.8741, AP50=0.5306, F1_IOU50=0.6235, THRESHOLD=0.5000, PREDICTIONS=297.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8159
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8572 -> 0.8741 na rodada 9; limiar escolhido=0.50
[RTN] fl/srv > rodada 9/30 concluida em 47s; loss_treino=0.9200, F1_val=0.8159, AP_VOC_val=0.8741
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.7554 (classification=0.3400, bbox_regression=0.4154), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7814, LOSS_CLASSIFICATION=0.3776, LOSS_BBOX_REGRESSION=0.4038, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2550 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.3s (6.3s/epoca), VRAM pico=2550 MiB, RAM pico=5719 MiB, energia GPU=1392 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=1.0399 (classification=0.6056, bbox_regression=0.4343), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9734, LOSS_CLASSIFICATION=0.5483, LOSS_BBOX_REGRESSION=0.4251, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2586 MiB
[RTN] tracker > rodada 10 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2586 MiB, RAM pico=5630 MiB, energia GPU=1255 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=1.0734 (classification=0.6094, bbox_regression=0.4640), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=0.8694 (classification=0.4603, bbox_regression=0.4091), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9653, LOSS_CLASSIFICATION=0.5427, LOSS_BBOX_REGRESSION=0.4226, BOXES=5740.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 10 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2642 MiB, RAM pico=5629 MiB, energia GPU=2292 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.9046 (classification=0.5389, bbox_regression=0.3657), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.6722 (classification=0.3681, bbox_regression=0.3041), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8356, LOSS_CLASSIFICATION=0.4768, LOSS_BBOX_REGRESSION=0.3588, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2529 MiB
[RTN] tracker > rodada 10 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2529 MiB, RAM pico=5575 MiB, energia GPU=2166 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=0.6768 (classification=0.2920, bbox_regression=0.3849), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.8293 (classification=0.4183, bbox_regression=0.4110), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9059, LOSS_CLASSIFICATION=0.5128, LOSS_BBOX_REGRESSION=0.3930, BOXES=3205.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2652 MiB, RAM pico=5639 MiB, energia GPU=2051 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.05s, RAM pico=5304 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=14.52 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=33, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 10: PRECISION=0.7690, RECALL=0.8922, F1=0.8260, AP_TESE=0.8250, AP_VOC=0.8970, AP50=0.5845, F1_IOU50=0.6445, THRESHOLD=0.5000, PREDICTIONS=355.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8411
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8741 -> 0.8970 na rodada 10; limiar escolhido=0.55
[RTN] fl/srv > rodada 10/30 concluida em 45s; loss_treino=0.8946, F1_val=0.8260, AP_VOC_val=0.8970
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.7587 (classification=0.3563, bbox_regression=0.4024), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7625, LOSS_CLASSIFICATION=0.3701, LOSS_BBOX_REGRESSION=0.3924, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2550 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2550 MiB, RAM pico=5602 MiB, energia GPU=1391 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=1.2293 (classification=0.8035, bbox_regression=0.4258), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9410, LOSS_CLASSIFICATION=0.5296, LOSS_BBOX_REGRESSION=0.4115, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2586 MiB
[RTN] tracker > rodada 11 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2586 MiB, RAM pico=5545 MiB, energia GPU=1267 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.8368 (classification=0.4273, bbox_regression=0.4094), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=0.8268 (classification=0.4219, bbox_regression=0.4049), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9187, LOSS_CLASSIFICATION=0.4994, LOSS_BBOX_REGRESSION=0.4193, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2641 MiB
[RTN] tracker > rodada 11 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2641 MiB, RAM pico=5560 MiB, energia GPU=2296 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.8732 (classification=0.4705, bbox_regression=0.4027), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=0.6853 (classification=0.3521, bbox_regression=0.3332), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7597, LOSS_CLASSIFICATION=0.3970, LOSS_BBOX_REGRESSION=0.3628, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 11 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2523 MiB, RAM pico=5551 MiB, energia GPU=2090 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=0.6332 (classification=0.2596, bbox_regression=0.3735), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=0.6978 (classification=0.3032, bbox_regression=0.3946), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8711, LOSS_CLASSIFICATION=0.4868, LOSS_BBOX_REGRESSION=0.3842, BOXES=3207.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2645 MiB, RAM pico=5491 MiB, energia GPU=2065 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.05s, RAM pico=5267 MiB (+52; modelos em memoria=969 MiB), comunicacao acumulada=15.97 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=7, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 11: PRECISION=0.7285, RECALL=0.8856, F1=0.7994, AP_TESE=0.8061, AP_VOC=0.8794, AP50=0.5878, F1_IOU50=0.6490, THRESHOLD=0.5000, PREDICTIONS=372.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8264
[RTN] fl/ckpt > sem melhora: AP atual=0.8794, melhor=0.8970 (rodada 10)
[RTN] fl/srv > rodada 11/30 concluida em 45s; loss_treino=0.8498, F1_val=0.7994, AP_VOC_val=0.8794
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.8007 (classification=0.4003, bbox_regression=0.4003), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7611, LOSS_CLASSIFICATION=0.3726, LOSS_BBOX_REGRESSION=0.3885, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2550 MiB
[RTN] tracker > rodada 12 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2550 MiB, RAM pico=5633 MiB, energia GPU=1355 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.8494 (classification=0.4432, bbox_regression=0.4062), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9292, LOSS_CLASSIFICATION=0.5249, LOSS_BBOX_REGRESSION=0.4043, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2587 MiB
[RTN] tracker > rodada 12 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2587 MiB, RAM pico=5518 MiB, energia GPU=1239 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=0.9095 (classification=0.5209, bbox_regression=0.3886), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=0.7920 (classification=0.4308, bbox_regression=0.3612), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9328, LOSS_CLASSIFICATION=0.5193, LOSS_BBOX_REGRESSION=0.4135, BOXES=5745.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 12 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2638 MiB, RAM pico=5618 MiB, energia GPU=2271 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.8668 (classification=0.4995, bbox_regression=0.3673), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=0.5331 (classification=0.2196, bbox_regression=0.3134), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7446, LOSS_CLASSIFICATION=0.4088, LOSS_BBOX_REGRESSION=0.3359, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 12 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2524 MiB, RAM pico=5568 MiB, energia GPU=2090 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.6844 (classification=0.3034, bbox_regression=0.3810), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=0.6050 (classification=0.2720, bbox_regression=0.3330), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7809, LOSS_CLASSIFICATION=0.4030, LOSS_BBOX_REGRESSION=0.3779, BOXES=3187.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2647 MiB, RAM pico=5627 MiB, energia GPU=2028 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.04s, RAM pico=5269 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=17.42 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 12: PRECISION=0.7664, RECALL=0.8791, F1=0.8189, AP_TESE=0.8051, AP_VOC=0.8792, AP50=0.5603, F1_IOU50=0.6362, THRESHOLD=0.5000, PREDICTIONS=351.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8256
[RTN] fl/ckpt > sem melhora: AP atual=0.8792, melhor=0.8970 (rodada 10)
[RTN] fl/srv > rodada 12/30 concluida em 44s; loss_treino=0.8278, F1_val=0.8189, AP_VOC_val=0.8792
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.7478 (classification=0.3630, bbox_regression=0.3847), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7474, LOSS_CLASSIFICATION=0.3649, LOSS_BBOX_REGRESSION=0.3825, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2550 MiB
[RTN] tracker > rodada 13 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2550 MiB, RAM pico=5627 MiB, energia GPU=1361 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=0.9332 (classification=0.5312, bbox_regression=0.4019), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9347, LOSS_CLASSIFICATION=0.5382, LOSS_BBOX_REGRESSION=0.3965, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2587 MiB
[RTN] tracker > rodada 13 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2587 MiB, RAM pico=5609 MiB, energia GPU=1302 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.7909 (classification=0.3937, bbox_regression=0.3972), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.9071 (classification=0.5044, bbox_regression=0.4028), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8774, LOSS_CLASSIFICATION=0.4760, LOSS_BBOX_REGRESSION=0.4014, BOXES=5762.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2634 MiB
[RTN] tracker > rodada 13 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2634 MiB, RAM pico=5581 MiB, energia GPU=2347 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=2.3660 (classification=2.1124, bbox_regression=0.2536), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.7304 (classification=0.3402, bbox_regression=0.3902), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8969, LOSS_CLASSIFICATION=0.5540, LOSS_BBOX_REGRESSION=0.3429, BOXES=887.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2529 MiB
[RTN] tracker > rodada 13 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2529 MiB, RAM pico=5513 MiB, energia GPU=2123 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.8334 (classification=0.4636, bbox_regression=0.3698), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.6344 (classification=0.2963, bbox_regression=0.3381), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7994, LOSS_CLASSIFICATION=0.4243, LOSS_BBOX_REGRESSION=0.3751, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2648 MiB, RAM pico=5592 MiB, energia GPU=2054 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.04s, RAM pico=5286 MiB (+12; modelos em memoria=969 MiB), comunicacao acumulada=18.88 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=23, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 13: PRECISION=0.7797, RECALL=0.9020, F1=0.8364, AP_TESE=0.8221, AP_VOC=0.8843, AP50=0.5831, F1_IOU50=0.6636, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8364
[RTN] fl/ckpt > sem melhora: AP atual=0.8843, melhor=0.8970 (rodada 10)
[RTN] fl/srv > rodada 13/30 concluida em 45s; loss_treino=0.8528, F1_val=0.8364, AP_VOC_val=0.8843
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.7126 (classification=0.3356, bbox_regression=0.3770), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7452, LOSS_CLASSIFICATION=0.3668, LOSS_BBOX_REGRESSION=0.3784, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2550 MiB
[RTN] tracker > rodada 14 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2550 MiB, RAM pico=5634 MiB, energia GPU=1315 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=1.2660 (classification=0.8543, bbox_regression=0.4117), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9046, LOSS_CLASSIFICATION=0.5145, LOSS_BBOX_REGRESSION=0.3902, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2590 MiB
[RTN] tracker > rodada 14 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5549 MiB, energia GPU=1316 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.9113 (classification=0.5011, bbox_regression=0.4101), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=0.9295 (classification=0.5387, bbox_regression=0.3909), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8987, LOSS_CLASSIFICATION=0.4984, LOSS_BBOX_REGRESSION=0.4003, BOXES=5796.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2640 MiB
[RTN] tracker > rodada 14 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2640 MiB, RAM pico=5582 MiB, energia GPU=2280 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=2.9398 (classification=2.6359, bbox_regression=0.3039), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.6050 (classification=0.2446, bbox_regression=0.3604), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7498, LOSS_CLASSIFICATION=0.4132, LOSS_BBOX_REGRESSION=0.3366, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 14 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2523 MiB, RAM pico=5596 MiB, energia GPU=2123 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.7111 (classification=0.3196, bbox_regression=0.3915), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.7770 (classification=0.4016, bbox_regression=0.3755), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7407, LOSS_CLASSIFICATION=0.3728, LOSS_BBOX_REGRESSION=0.3679, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2652 MiB, RAM pico=5603 MiB, energia GPU=2103 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.03s, RAM pico=5286 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=20.33 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=33, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 14: PRECISION=0.8123, RECALL=0.8627, F1=0.8368, AP_TESE=0.8050, AP_VOC=0.8957, AP50=0.5712, F1_IOU50=0.6529, THRESHOLD=0.5000, PREDICTIONS=325.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8412
[RTN] fl/ckpt > sem melhora: AP atual=0.8957, melhor=0.8970 (rodada 10)
[RTN] fl/srv > rodada 14/30 concluida em 45s; loss_treino=0.8057, F1_val=0.8368, AP_VOC_val=0.8957
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.7765 (classification=0.4058, bbox_regression=0.3707), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7389, LOSS_CLASSIFICATION=0.3635, LOSS_BBOX_REGRESSION=0.3754, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2550 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2550 MiB, RAM pico=5655 MiB, energia GPU=1332 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.8306 (classification=0.4740, bbox_regression=0.3566), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8848, LOSS_CLASSIFICATION=0.4995, LOSS_BBOX_REGRESSION=0.3854, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2587 MiB
[RTN] tracker > rodada 15 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2587 MiB, RAM pico=5631 MiB, energia GPU=1287 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=0.8002 (classification=0.4087, bbox_regression=0.3915), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=0.8014 (classification=0.4242, bbox_regression=0.3772), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8942, LOSS_CLASSIFICATION=0.4999, LOSS_BBOX_REGRESSION=0.3943, BOXES=5723.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2637 MiB
[RTN] tracker > rodada 15 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2637 MiB, RAM pico=5561 MiB, energia GPU=2327 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=0.7848 (classification=0.4054, bbox_regression=0.3794), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.7917 (classification=0.4218, bbox_regression=0.3699), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7961, LOSS_CLASSIFICATION=0.4649, LOSS_BBOX_REGRESSION=0.3313, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2522 MiB
[RTN] tracker > rodada 15 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2522 MiB, RAM pico=5561 MiB, energia GPU=2155 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.6028 (classification=0.2584, bbox_regression=0.3445), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.7325 (classification=0.3440, bbox_regression=0.3885), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7408, LOSS_CLASSIFICATION=0.3812, LOSS_BBOX_REGRESSION=0.3596, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2649 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2649 MiB, RAM pico=5580 MiB, energia GPU=2063 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.04s, RAM pico=5288 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=21.78 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=34, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 15: PRECISION=0.7840, RECALL=0.8660, F1=0.8230, AP_TESE=0.7982, AP_VOC=0.8923, AP50=0.6178, F1_IOU50=0.6801, THRESHOLD=0.5000, PREDICTIONS=338.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8301
[RTN] fl/ckpt > sem melhora: AP atual=0.8923, melhor=0.8970 (rodada 10)
[RTN] fl/srv > rodada 15/30 concluida em 45s; loss_treino=0.8120, F1_val=0.8230, AP_VOC_val=0.8923
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.7359 (classification=0.3596, bbox_regression=0.3763), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7418, LOSS_CLASSIFICATION=0.3690, LOSS_BBOX_REGRESSION=0.3728, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5631 MiB, energia GPU=1375 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.8424 (classification=0.4586, bbox_regression=0.3838), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8930, LOSS_CLASSIFICATION=0.5106, LOSS_BBOX_REGRESSION=0.3824, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 16 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2593 MiB, RAM pico=5560 MiB, energia GPU=1291 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=1.0836 (classification=0.6640, bbox_regression=0.4196), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8406 (classification=0.4757, bbox_regression=0.3649), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.9526, LOSS_CLASSIFICATION=0.5656, LOSS_BBOX_REGRESSION=0.3871, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 16 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2637 MiB, RAM pico=5562 MiB, energia GPU=2260 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=0.6268 (classification=0.3034, bbox_regression=0.3235), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.5955 (classification=0.2684, bbox_regression=0.3271), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7042, LOSS_CLASSIFICATION=0.3752, LOSS_BBOX_REGRESSION=0.3289, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 16 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2522 MiB, RAM pico=5597 MiB, energia GPU=2087 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.5815 (classification=0.2472, bbox_regression=0.3343), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.6092 (classification=0.2914, bbox_regression=0.3178), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7313, LOSS_CLASSIFICATION=0.3679, LOSS_BBOX_REGRESSION=0.3634, BOXES=3224.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2644 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2644 MiB, RAM pico=5649 MiB, energia GPU=1985 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.03s, RAM pico=5291 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=23.23 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=53, acertos(IoU 0.1)=35
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 16: PRECISION=0.7493, RECALL=0.9085, F1=0.8213, AP_TESE=0.8465, AP_VOC=0.9075, AP50=0.6443, F1_IOU50=0.6706, THRESHOLD=0.5000, PREDICTIONS=371.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.8513
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8970 -> 0.9075 na rodada 16; limiar escolhido=0.65
[RTN] fl/srv > rodada 16/30 concluida em 44s; loss_treino=0.8043, F1_val=0.8213, AP_VOC_val=0.9075
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.7196 (classification=0.3436, bbox_regression=0.3760), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7276, LOSS_CLASSIFICATION=0.3569, LOSS_BBOX_REGRESSION=0.3707, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2547 MiB
[RTN] tracker > rodada 17 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5640 MiB, energia GPU=1386 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=1.0378 (classification=0.6515, bbox_regression=0.3863), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8928, LOSS_CLASSIFICATION=0.5112, LOSS_BBOX_REGRESSION=0.3816, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 17 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5626 MiB, energia GPU=1325 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.8263 (classification=0.4281, bbox_regression=0.3982), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=0.8905 (classification=0.4855, bbox_regression=0.4050), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8626, LOSS_CLASSIFICATION=0.4746, LOSS_BBOX_REGRESSION=0.3880, BOXES=5747.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 17 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2635 MiB, RAM pico=5532 MiB, energia GPU=2337 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.7746 (classification=0.4276, bbox_regression=0.3470), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=0.6166 (classification=0.2657, bbox_regression=0.3509), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7558, LOSS_CLASSIFICATION=0.4232, LOSS_BBOX_REGRESSION=0.3325, BOXES=841.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 17 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2520 MiB, RAM pico=5565 MiB, energia GPU=2194 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.7366 (classification=0.3774, bbox_regression=0.3592), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.7255 (classification=0.3567, bbox_regression=0.3689), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7364, LOSS_CLASSIFICATION=0.3758, LOSS_BBOX_REGRESSION=0.3606, BOXES=3200.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2646 MiB
[RTN] tracker > rodada 17 cliente 4: treino=9.4s (9.3s/epoca), VRAM pico=2646 MiB, RAM pico=5628 MiB, energia GPU=2019 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.04s, RAM pico=5292 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=24.68 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=54, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 17: PRECISION=0.7460, RECALL=0.9118, F1=0.8206, AP_TESE=0.8453, AP_VOC=0.9112, AP50=0.6583, F1_IOU50=0.6794, THRESHOLD=0.5000, PREDICTIONS=374.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8502
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9075 -> 0.9112 na rodada 17; limiar escolhido=0.60
[RTN] fl/srv > rodada 17/30 concluida em 46s; loss_treino=0.7928, F1_val=0.8206, AP_VOC_val=0.9112
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.7879 (classification=0.3869, bbox_regression=0.4010), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7255, LOSS_CLASSIFICATION=0.3573, LOSS_BBOX_REGRESSION=0.3682, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 18 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5620 MiB, energia GPU=1471 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=0.8706 (classification=0.4841, bbox_regression=0.3865), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8644, LOSS_CLASSIFICATION=0.4894, LOSS_BBOX_REGRESSION=0.3751, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 18 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2593 MiB, RAM pico=5575 MiB, energia GPU=1284 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.8168 (classification=0.4139, bbox_regression=0.4029), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.8451 (classification=0.4506, bbox_regression=0.3945), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8654, LOSS_CLASSIFICATION=0.4812, LOSS_BBOX_REGRESSION=0.3842, BOXES=5765.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 18 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2639 MiB, RAM pico=5559 MiB, energia GPU=2291 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.5344 (classification=0.2081, bbox_regression=0.3263), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.6272 (classification=0.2816, bbox_regression=0.3456), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7261, LOSS_CLASSIFICATION=0.3927, LOSS_BBOX_REGRESSION=0.3335, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 18 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2520 MiB, RAM pico=5564 MiB, energia GPU=2191 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=0.9733 (classification=0.5396, bbox_regression=0.4337), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.8099 (classification=0.4364, bbox_regression=0.3734), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7668, LOSS_CLASSIFICATION=0.4085, LOSS_BBOX_REGRESSION=0.3583, BOXES=3248.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2650 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2650 MiB, RAM pico=5632 MiB, energia GPU=1925 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.04s, RAM pico=5296 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=26.14 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=28, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 18: PRECISION=0.7867, RECALL=0.8922, F1=0.8361, AP_TESE=0.8258, AP_VOC=0.9012, AP50=0.6621, F1_IOU50=0.6983, THRESHOLD=0.5000, PREDICTIONS=347.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8530
[RTN] fl/ckpt > sem melhora: AP atual=0.9012, melhor=0.9112 (rodada 17)
[RTN] fl/srv > rodada 18/30 concluida em 45s; loss_treino=0.7891, F1_val=0.8361, AP_VOC_val=0.9012
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.6514 (classification=0.2954, bbox_regression=0.3560), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7217, LOSS_CLASSIFICATION=0.3535, LOSS_BBOX_REGRESSION=0.3681, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2547 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2547 MiB, RAM pico=5645 MiB, energia GPU=1398 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=0.7877 (classification=0.4227, bbox_regression=0.3650), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8676, LOSS_CLASSIFICATION=0.4949, LOSS_BBOX_REGRESSION=0.3728, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2587 MiB
[RTN] tracker > rodada 19 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2587 MiB, RAM pico=5604 MiB, energia GPU=1322 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=1.0017 (classification=0.6332, bbox_regression=0.3685), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.9560 (classification=0.5775, bbox_regression=0.3785), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8684, LOSS_CLASSIFICATION=0.4841, LOSS_BBOX_REGRESSION=0.3844, BOXES=5775.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 19 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2638 MiB, RAM pico=5650 MiB, energia GPU=2301 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=0.8170 (classification=0.4400, bbox_regression=0.3769), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.5342 (classification=0.2747, bbox_regression=0.2595), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.6828, LOSS_CLASSIFICATION=0.3731, LOSS_BBOX_REGRESSION=0.3097, BOXES=752.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 19 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2523 MiB, RAM pico=5542 MiB, energia GPU=2099 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.6290 (classification=0.2742, bbox_regression=0.3548), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.6580 (classification=0.2958, bbox_regression=0.3622), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7170, LOSS_CLASSIFICATION=0.3700, LOSS_BBOX_REGRESSION=0.3470, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2646 MiB
[RTN] tracker > rodada 19 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2646 MiB, RAM pico=5547 MiB, energia GPU=1981 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.04s, RAM pico=5297 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=27.59 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=53, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 19: PRECISION=0.7568, RECALL=0.9052, F1=0.8244, AP_TESE=0.8467, AP_VOC=0.9102, AP50=0.6877, F1_IOU50=0.6935, THRESHOLD=0.5000, PREDICTIONS=366.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8424
[RTN] fl/ckpt > sem melhora: AP atual=0.9102, melhor=0.9112 (rodada 17)
[RTN] fl/srv > rodada 19/30 concluida em 45s; loss_treino=0.7683, F1_val=0.8244, AP_VOC_val=0.9102
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.7697 (classification=0.3835, bbox_regression=0.3862), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7178, LOSS_CLASSIFICATION=0.3526, LOSS_BBOX_REGRESSION=0.3652, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5651 MiB, energia GPU=1397 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.9809 (classification=0.5698, bbox_regression=0.4111), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8567, LOSS_CLASSIFICATION=0.4851, LOSS_BBOX_REGRESSION=0.3716, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2588 MiB, RAM pico=5560 MiB, energia GPU=1299 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.7101 (classification=0.3438, bbox_regression=0.3663), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.9181 (classification=0.5228, bbox_regression=0.3953), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8229, LOSS_CLASSIFICATION=0.4443, LOSS_BBOX_REGRESSION=0.3786, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 20 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2637 MiB, RAM pico=5544 MiB, energia GPU=2267 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.6141 (classification=0.3081, bbox_regression=0.3060), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.5912 (classification=0.2962, bbox_regression=0.2950), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7188, LOSS_CLASSIFICATION=0.3927, LOSS_BBOX_REGRESSION=0.3261, BOXES=806.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2519 MiB
[RTN] tracker > rodada 20 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2519 MiB, RAM pico=5585 MiB, energia GPU=2089 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.8267 (classification=0.4545, bbox_regression=0.3722), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.6155 (classification=0.2828, bbox_regression=0.3328), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7430, LOSS_CLASSIFICATION=0.3944, LOSS_BBOX_REGRESSION=0.3486, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2644 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2644 MiB, RAM pico=5644 MiB, energia GPU=1915 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.03s, RAM pico=5298 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=29.04 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 20: PRECISION=0.7942, RECALL=0.8954, F1=0.8418, AP_TESE=0.8310, AP_VOC=0.9042, AP50=0.6589, F1_IOU50=0.7035, THRESHOLD=0.5000, PREDICTIONS=345.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8463
[RTN] fl/ckpt > sem melhora: AP atual=0.9042, melhor=0.9112 (rodada 17)
[RTN] fl/srv > rodada 20/30 concluida em 44s; loss_treino=0.7691, F1_val=0.8418, AP_VOC_val=0.9042
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.6564 (classification=0.3129, bbox_regression=0.3435), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7153, LOSS_CLASSIFICATION=0.3494, LOSS_BBOX_REGRESSION=0.3659, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5647 MiB, energia GPU=1400 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=0.7739 (classification=0.4230, bbox_regression=0.3509), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8392, LOSS_CLASSIFICATION=0.4695, LOSS_BBOX_REGRESSION=0.3697, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 21 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2588 MiB, RAM pico=5638 MiB, energia GPU=1289 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.8388 (classification=0.4497, bbox_regression=0.3890), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=1.0607 (classification=0.6579, bbox_regression=0.4028), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8838, LOSS_CLASSIFICATION=0.5099, LOSS_BBOX_REGRESSION=0.3739, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 21 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2634 MiB, RAM pico=5599 MiB, energia GPU=2269 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.5234 (classification=0.1703, bbox_regression=0.3531), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=0.4735 (classification=0.1538, bbox_regression=0.3197), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7464, LOSS_CLASSIFICATION=0.4262, LOSS_BBOX_REGRESSION=0.3203, BOXES=853.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 21 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2520 MiB, RAM pico=5532 MiB, energia GPU=2095 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.6765 (classification=0.3292, bbox_regression=0.3473), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=0.7044 (classification=0.3300, bbox_regression=0.3744), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7729, LOSS_CLASSIFICATION=0.4215, LOSS_BBOX_REGRESSION=0.3514, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2645 MiB, RAM pico=5575 MiB, energia GPU=1892 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.03s, RAM pico=5299 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=30.49 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=53, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 21: PRECISION=0.7534, RECALL=0.9183, F1=0.8277, AP_TESE=0.8595, AP_VOC=0.9178, AP50=0.6800, F1_IOU50=0.7040, THRESHOLD=0.5000, PREDICTIONS=373.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8503
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9112 -> 0.9178 na rodada 21; limiar escolhido=0.60
[RTN] fl/srv > rodada 21/30 concluida em 44s; loss_treino=0.7949, F1_val=0.8277, AP_VOC_val=0.9178
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.7107 (classification=0.3694, bbox_regression=0.3413), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7169, LOSS_CLASSIFICATION=0.3520, LOSS_BBOX_REGRESSION=0.3648, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2550 MiB
[RTN] tracker > rodada 22 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2550 MiB, RAM pico=5657 MiB, energia GPU=1424 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.8153 (classification=0.4644, bbox_regression=0.3509), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8497, LOSS_CLASSIFICATION=0.4815, LOSS_BBOX_REGRESSION=0.3682, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2592 MiB
[RTN] tracker > rodada 22 cliente 1: treino=5.9s (5.8s/epoca), VRAM pico=2592 MiB, RAM pico=5553 MiB, energia GPU=1290 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.8810 (classification=0.4819, bbox_regression=0.3991), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.7785 (classification=0.3928, bbox_regression=0.3857), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8260, LOSS_CLASSIFICATION=0.4453, LOSS_BBOX_REGRESSION=0.3807, BOXES=5778.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 22 cliente 2: treino=10.7s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5555 MiB, energia GPU=2340 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.5250 (classification=0.1898, bbox_regression=0.3352), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=0.4951 (classification=0.2063, bbox_regression=0.2887), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6447, LOSS_CLASSIFICATION=0.3376, LOSS_BBOX_REGRESSION=0.3071, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2517 MiB
[RTN] tracker > rodada 22 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2517 MiB, RAM pico=5618 MiB, energia GPU=2154 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.6903 (classification=0.3713, bbox_regression=0.3190), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=0.6288 (classification=0.3123, bbox_regression=0.3165), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7490, LOSS_CLASSIFICATION=0.4026, LOSS_BBOX_REGRESSION=0.3464, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2641 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2641 MiB, RAM pico=5548 MiB, energia GPU=2027 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.03s, RAM pico=5301 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=31.94 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 22: PRECISION=0.7637, RECALL=0.9085, F1=0.8299, AP_TESE=0.8467, AP_VOC=0.9090, AP50=0.6579, F1_IOU50=0.6925, THRESHOLD=0.5000, PREDICTIONS=364.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8484
[RTN] fl/ckpt > sem melhora: AP atual=0.9090, melhor=0.9178 (rodada 21)
[RTN] fl/srv > rodada 22/30 concluida em 46s; loss_treino=0.7525, F1_val=0.8299, AP_VOC_val=0.9090
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.7457 (classification=0.3675, bbox_regression=0.3782), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7231, LOSS_CLASSIFICATION=0.3566, LOSS_BBOX_REGRESSION=0.3665, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5584 MiB, energia GPU=1433 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.7530 (classification=0.3994, bbox_regression=0.3537), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8555, LOSS_CLASSIFICATION=0.4844, LOSS_BBOX_REGRESSION=0.3710, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 23 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2588 MiB, RAM pico=5606 MiB, energia GPU=1316 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.8770 (classification=0.4996, bbox_regression=0.3774), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.8859 (classification=0.4934, bbox_regression=0.3925), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.9016, LOSS_CLASSIFICATION=0.5256, LOSS_BBOX_REGRESSION=0.3760, BOXES=5847.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 23 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2639 MiB, RAM pico=5582 MiB, energia GPU=2359 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.6909 (classification=0.3166, bbox_regression=0.3743), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.8704 (classification=0.5227, bbox_regression=0.3477), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6576, LOSS_CLASSIFICATION=0.3351, LOSS_BBOX_REGRESSION=0.3226, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 23 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2524 MiB, RAM pico=5538 MiB, energia GPU=2173 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.5703 (classification=0.2450, bbox_regression=0.3253), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.7354 (classification=0.3784, bbox_regression=0.3570), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6900, LOSS_CLASSIFICATION=0.3404, LOSS_BBOX_REGRESSION=0.3496, BOXES=3233.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2645 MiB, RAM pico=5593 MiB, energia GPU=1984 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.04s, RAM pico=5310 MiB (+52; modelos em memoria=969 MiB), comunicacao acumulada=33.40 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=54, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 23: PRECISION=0.7547, RECALL=0.9248, F1=0.8311, AP_TESE=0.8618, AP_VOC=0.9205, AP50=0.6598, F1_IOU50=0.6872, THRESHOLD=0.5000, PREDICTIONS=375.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8482
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9178 -> 0.9205 na rodada 23; limiar escolhido=0.60
[RTN] fl/srv > rodada 23/30 concluida em 46s; loss_treino=0.7632, F1_val=0.8311, AP_VOC_val=0.9205
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.7186 (classification=0.3674, bbox_regression=0.3512), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7194, LOSS_CLASSIFICATION=0.3536, LOSS_BBOX_REGRESSION=0.3657, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5656 MiB, energia GPU=1442 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.7395 (classification=0.3770, bbox_regression=0.3625), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8794, LOSS_CLASSIFICATION=0.5080, LOSS_BBOX_REGRESSION=0.3715, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2591 MiB
[RTN] tracker > rodada 24 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2591 MiB, RAM pico=5558 MiB, energia GPU=1326 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.9214 (classification=0.5186, bbox_regression=0.4028), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.7753 (classification=0.3941, bbox_regression=0.3812), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8435, LOSS_CLASSIFICATION=0.4644, LOSS_BBOX_REGRESSION=0.3791, BOXES=5739.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 24 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5591 MiB, energia GPU=2337 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=0.5224 (classification=0.2114, bbox_regression=0.3110), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.6585 (classification=0.3212, bbox_regression=0.3373), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6912, LOSS_CLASSIFICATION=0.3669, LOSS_BBOX_REGRESSION=0.3242, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 24 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2520 MiB, RAM pico=5591 MiB, energia GPU=2106 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.7044 (classification=0.3289, bbox_regression=0.3755), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.7171 (classification=0.3232, bbox_regression=0.3940), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7344, LOSS_CLASSIFICATION=0.3853, LOSS_BBOX_REGRESSION=0.3490, BOXES=3240.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2641 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2641 MiB, RAM pico=5573 MiB, energia GPU=2045 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.04s, RAM pico=5315 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=34.85 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 24: PRECISION=0.7797, RECALL=0.9020, F1=0.8364, AP_TESE=0.8425, AP_VOC=0.9169, AP50=0.6745, F1_IOU50=0.7030, THRESHOLD=0.5000, PREDICTIONS=354.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8446
[RTN] fl/ckpt > sem melhora: AP atual=0.9169, melhor=0.9205 (rodada 23)
[RTN] fl/srv > rodada 24/30 concluida em 46s; loss_treino=0.7692, F1_val=0.8364, AP_VOC_val=0.9169
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.7541 (classification=0.3791, bbox_regression=0.3750), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7197, LOSS_CLASSIFICATION=0.3562, LOSS_BBOX_REGRESSION=0.3635, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5594 MiB, energia GPU=1400 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7642 (classification=0.4013, bbox_regression=0.3629), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8515, LOSS_CLASSIFICATION=0.4805, LOSS_BBOX_REGRESSION=0.3710, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 25 cliente 1: treino=5.7s (5.7s/epoca), VRAM pico=2588 MiB, RAM pico=5614 MiB, energia GPU=1246 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.9682 (classification=0.5707, bbox_regression=0.3974), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8331 (classification=0.4339, bbox_regression=0.3993), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8691, LOSS_CLASSIFICATION=0.4913, LOSS_BBOX_REGRESSION=0.3777, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 25 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2634 MiB, RAM pico=5604 MiB, energia GPU=2315 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.5128 (classification=0.1843, bbox_regression=0.3285), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.6391 (classification=0.2795, bbox_regression=0.3596), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6270, LOSS_CLASSIFICATION=0.3039, LOSS_BBOX_REGRESSION=0.3230, BOXES=857.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 25 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2524 MiB, RAM pico=5528 MiB, energia GPU=2015 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.7081 (classification=0.3633, bbox_regression=0.3449), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.6455 (classification=0.3015, bbox_regression=0.3441), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7209, LOSS_CLASSIFICATION=0.3770, LOSS_BBOX_REGRESSION=0.3438, BOXES=3218.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2647 MiB, RAM pico=5567 MiB, energia GPU=2030 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.04s, RAM pico=5322 MiB (+51; modelos em memoria=969 MiB), comunicacao acumulada=36.30 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 25: PRECISION=0.7609, RECALL=0.9150, F1=0.8309, AP_TESE=0.8500, AP_VOC=0.9128, AP50=0.6738, F1_IOU50=0.6973, THRESHOLD=0.5000, PREDICTIONS=368.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8439
[RTN] fl/ckpt > sem melhora: AP atual=0.9128, melhor=0.9205 (rodada 23)
[RTN] fl/srv > rodada 25/30 concluida em 44s; loss_treino=0.7536, F1_val=0.8309, AP_VOC_val=0.9128
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.6487 (classification=0.3160, bbox_regression=0.3328), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7202, LOSS_CLASSIFICATION=0.3552, LOSS_BBOX_REGRESSION=0.3650, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 26 cliente 0: treino=6.3s (6.3s/epoca), VRAM pico=2548 MiB, RAM pico=5592 MiB, energia GPU=1393 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.7791 (classification=0.4160, bbox_regression=0.3631), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8542, LOSS_CLASSIFICATION=0.4835, LOSS_BBOX_REGRESSION=0.3707, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 26 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2588 MiB, RAM pico=5618 MiB, energia GPU=1307 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.7534 (classification=0.3984, bbox_regression=0.3550), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.7745 (classification=0.4096, bbox_regression=0.3649), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8280, LOSS_CLASSIFICATION=0.4501, LOSS_BBOX_REGRESSION=0.3778, BOXES=5754.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 26 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2638 MiB, RAM pico=5577 MiB, energia GPU=2281 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.5671 (classification=0.2305, bbox_regression=0.3366), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.5893 (classification=0.2510, bbox_regression=0.3383), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6006, LOSS_CLASSIFICATION=0.2866, LOSS_BBOX_REGRESSION=0.3140, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 26 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2523 MiB, RAM pico=5602 MiB, energia GPU=2029 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.9095 (classification=0.5317, bbox_regression=0.3777), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.5695 (classification=0.2354, bbox_regression=0.3341), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6950, LOSS_CLASSIFICATION=0.3442, LOSS_BBOX_REGRESSION=0.3507, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 26 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2645 MiB, RAM pico=5626 MiB, energia GPU=2079 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.03s, RAM pico=5325 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=37.75 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=35, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 26: PRECISION=0.7787, RECALL=0.9085, F1=0.8386, AP_TESE=0.8475, AP_VOC=0.9144, AP50=0.6527, F1_IOU50=0.6998, THRESHOLD=0.5000, PREDICTIONS=357.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8477
[RTN] fl/ckpt > sem melhora: AP atual=0.9144, melhor=0.9205 (rodada 23)
[RTN] fl/srv > rodada 26/30 concluida em 44s; loss_treino=0.7316, F1_val=0.8386, AP_VOC_val=0.9144
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6437 (classification=0.2958, bbox_regression=0.3479), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7146, LOSS_CLASSIFICATION=0.3504, LOSS_BBOX_REGRESSION=0.3642, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5599 MiB, energia GPU=1438 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8975 (classification=0.5206, bbox_regression=0.3768), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8556, LOSS_CLASSIFICATION=0.4838, LOSS_BBOX_REGRESSION=0.3718, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 27 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5574 MiB, energia GPU=1349 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.7816 (classification=0.4188, bbox_regression=0.3628), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=0.7017 (classification=0.3706, bbox_regression=0.3310), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8348, LOSS_CLASSIFICATION=0.4571, LOSS_BBOX_REGRESSION=0.3777, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 27 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2638 MiB, RAM pico=5557 MiB, energia GPU=2356 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.4802 (classification=0.2213, bbox_regression=0.2589), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.6625 (classification=0.3174, bbox_regression=0.3451), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6373, LOSS_CLASSIFICATION=0.3191, LOSS_BBOX_REGRESSION=0.3182, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 27 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2523 MiB, RAM pico=5485 MiB, energia GPU=2080 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.5856 (classification=0.2587, bbox_regression=0.3269), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.7334 (classification=0.3784, bbox_regression=0.3549), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7391, LOSS_CLASSIFICATION=0.3908, LOSS_BBOX_REGRESSION=0.3483, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2650 MiB
[RTN] tracker > rodada 27 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2650 MiB, RAM pico=5585 MiB, energia GPU=2028 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.04s, RAM pico=5317 MiB (+61; modelos em memoria=969 MiB), comunicacao acumulada=39.20 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 27: PRECISION=0.7827, RECALL=0.9183, F1=0.8451, AP_TESE=0.8547, AP_VOC=0.9165, AP50=0.6509, F1_IOU50=0.6977, THRESHOLD=0.5000, PREDICTIONS=359.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8451
[RTN] fl/ckpt > sem melhora: AP atual=0.9165, melhor=0.9205 (rodada 23)
[RTN] fl/srv > rodada 27/30 concluida em 45s; loss_treino=0.7513, F1_val=0.8451, AP_VOC_val=0.9165
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7545 (classification=0.3645, bbox_regression=0.3901), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7254, LOSS_CLASSIFICATION=0.3605, LOSS_BBOX_REGRESSION=0.3649, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2548 MiB, RAM pico=5616 MiB, energia GPU=1416 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.8612 (classification=0.4883, bbox_regression=0.3729), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8745, LOSS_CLASSIFICATION=0.5034, LOSS_BBOX_REGRESSION=0.3711, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2591 MiB
[RTN] tracker > rodada 28 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2591 MiB, RAM pico=5622 MiB, energia GPU=1310 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.8154 (classification=0.4325, bbox_regression=0.3829), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.7195 (classification=0.3210, bbox_regression=0.3985), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8298, LOSS_CLASSIFICATION=0.4485, LOSS_BBOX_REGRESSION=0.3813, BOXES=5826.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 28 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2634 MiB, RAM pico=5589 MiB, energia GPU=2318 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.6385 (classification=0.3168, bbox_regression=0.3218), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.6586 (classification=0.3347, bbox_regression=0.3240), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6447, LOSS_CLASSIFICATION=0.3190, LOSS_BBOX_REGRESSION=0.3258, BOXES=875.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 28 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2522 MiB, RAM pico=5591 MiB, energia GPU=2060 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=4.1568 (classification=3.9012, bbox_regression=0.2556), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.5980 (classification=0.2735, bbox_regression=0.3245), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7210, LOSS_CLASSIFICATION=0.3742, LOSS_BBOX_REGRESSION=0.3468, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2646 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2646 MiB, RAM pico=5612 MiB, energia GPU=2058 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.04s, RAM pico=5321 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=40.66 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=34, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 28: PRECISION=0.7913, RECALL=0.8922, F1=0.8387, AP_TESE=0.8324, AP_VOC=0.9129, AP50=0.6610, F1_IOU50=0.7035, THRESHOLD=0.5000, PREDICTIONS=345.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8458
[RTN] fl/ckpt > sem melhora: AP atual=0.9129, melhor=0.9205 (rodada 23)
[RTN] fl/srv > rodada 28/30 concluida em 45s; loss_treino=0.7519, F1_val=0.8387, AP_VOC_val=0.9129
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.6713 (classification=0.3222, bbox_regression=0.3491), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7267, LOSS_CLASSIFICATION=0.3616, LOSS_BBOX_REGRESSION=0.3651, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 29 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5638 MiB, energia GPU=1427 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=1.0854 (classification=0.6613, bbox_regression=0.4241), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8632, LOSS_CLASSIFICATION=0.4879, LOSS_BBOX_REGRESSION=0.3753, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2592 MiB
[RTN] tracker > rodada 29 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2592 MiB, RAM pico=5592 MiB, energia GPU=1280 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.6804 (classification=0.3181, bbox_regression=0.3623), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.9289 (classification=0.5381, bbox_regression=0.3908), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8256, LOSS_CLASSIFICATION=0.4480, LOSS_BBOX_REGRESSION=0.3776, BOXES=5770.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 29 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2638 MiB, RAM pico=5524 MiB, energia GPU=2270 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=1.0101 (classification=0.6180, bbox_regression=0.3921), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.7844 (classification=0.3923, bbox_regression=0.3921), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6704, LOSS_CLASSIFICATION=0.3531, LOSS_BBOX_REGRESSION=0.3174, BOXES=846.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 29 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5523 MiB, energia GPU=2099 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.5971 (classification=0.2583, bbox_regression=0.3388), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.8342 (classification=0.4820, bbox_regression=0.3522), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6962, LOSS_CLASSIFICATION=0.3507, LOSS_BBOX_REGRESSION=0.3455, BOXES=3197.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2644 MiB
[RTN] tracker > rodada 29 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2644 MiB, RAM pico=5543 MiB, energia GPU=2084 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.04s, RAM pico=5326 MiB (+68; modelos em memoria=969 MiB), comunicacao acumulada=42.11 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 29: PRECISION=0.7778, RECALL=0.9150, F1=0.8408, AP_TESE=0.8527, AP_VOC=0.9139, AP50=0.6663, F1_IOU50=0.7117, THRESHOLD=0.5000, PREDICTIONS=360.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8452
[RTN] fl/ckpt > sem melhora: AP atual=0.9139, melhor=0.9205 (rodada 23)
[RTN] fl/srv > rodada 29/30 concluida em 46s; loss_treino=0.7501, F1_val=0.8408, AP_VOC_val=0.9139
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.7388 (classification=0.3889, bbox_regression=0.3499), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7299, LOSS_CLASSIFICATION=0.3641, LOSS_BBOX_REGRESSION=0.3658, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2547 MiB
[RTN] tracker > rodada 30 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5658 MiB, energia GPU=1431 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9538 (classification=0.5658, bbox_regression=0.3880), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8840, LOSS_CLASSIFICATION=0.5111, LOSS_BBOX_REGRESSION=0.3729, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 30 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2588 MiB, RAM pico=5556 MiB, energia GPU=1338 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.7948 (classification=0.4199, bbox_regression=0.3748), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.7909 (classification=0.4491, bbox_regression=0.3418), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8969, LOSS_CLASSIFICATION=0.5246, LOSS_BBOX_REGRESSION=0.3723, BOXES=5760.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 30 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2636 MiB, RAM pico=5573 MiB, energia GPU=2291 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.6032 (classification=0.2836, bbox_regression=0.3196), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.6492 (classification=0.3070, bbox_regression=0.3422), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6690, LOSS_CLASSIFICATION=0.3504, LOSS_BBOX_REGRESSION=0.3186, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 30 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2520 MiB, RAM pico=5664 MiB, energia GPU=2123 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.6590 (classification=0.3049, bbox_regression=0.3541), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.6724 (classification=0.3269, bbox_regression=0.3455), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6680, LOSS_CLASSIFICATION=0.3239, LOSS_BBOX_REGRESSION=0.3440, BOXES=3236.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2651 MiB, RAM pico=5631 MiB, energia GPU=2034 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.03s, RAM pico=5327 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=43.56 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 30: PRECISION=0.7582, RECALL=0.9118, F1=0.8279, AP_TESE=0.8469, AP_VOC=0.9101, AP50=0.6581, F1_IOU50=0.6884, THRESHOLD=0.5000, PREDICTIONS=368.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8426
[RTN] fl/ckpt > sem melhora: AP atual=0.9101, melhor=0.9205 (rodada 23)
[RTN] fl/srv > rodada 30/30 concluida em 45s; loss_treino=0.7647, F1_val=0.8279, AP_VOC_val=0.9101
[RTN] OK: treino federado (fedbn) | 1353.7s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 23 com limiar 0.60
[RTN] rtn/aval > teste c0 1/2: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c0 2/2: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c1 1/4: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=38, acertos(IoU 0.1)=20
[RTN] rtn/aval > teste c1 2/4: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=8, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste c1 3/4: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > teste c1 4/4: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=12, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste c2 1/7: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=49, acertos(IoU 0.1)=34
[RTN] rtn/aval > teste c2 2/7: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=21, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste c2 3/7: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=32, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste c2 4/7: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=55, acertos(IoU 0.1)=36
[RTN] rtn/aval > teste c2 5/7: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=57, acertos(IoU 0.1)=40
[RTN] rtn/aval > teste c2 6/7: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c2 7/7: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=30, acertos(IoU 0.1)=25
[RTN] rtn/aval > teste c3 1/12: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste c3 2/12: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c3 3/12: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 4/12: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=18, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste c3 5/12: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > teste c3 6/12: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 7/12: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c3 8/12: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste c3 9/12: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 10/12: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste c3 11/12: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste c3 12/12: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste c4 1/15: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=28
[RTN] rtn/aval > teste c4 2/15: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c4 3/15: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste c4 4/15: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=24, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste c4 5/15: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste c4 6/15: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c4 7/15: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=20, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste c4 8/15: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste c4 9/15: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste c4 10/15: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c4 11/15: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=26, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste c4 12/15: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste c4 13/15: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=27, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste c4 14/15: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=26, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste c4 15/15: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=31, acertos(IoU 0.1)=26
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.7866, RECALL=0.9186, F1=0.8475, AP_TESE=0.8691, AP_VOC=0.9232, AP50=0.6984, F1_IOU50=0.7318, THRESHOLD=0.5000, PREDICTIONS=717.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.60 (escolhido na validacao): PRECISION=0.8496, RECALL=0.8648, F1=0.8571, AP_TESE=0.8256, AP_VOC=0.9232, AP50=0.6984, F1_IOU50=0.7377, THRESHOLD=0.6000, PREDICTIONS=625.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.034s +- 0.000s, RAM +112 MiB (modelos em memoria=969 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.050s +- 0.002s, RAM +112 MiB (modelos em memoria=1662 MiB)
[RTN] OK: escalabilidade da agregacao | 0.8s
[codecarbon WARNING @ 09:55:46] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.56 GB (download 21.78 + upload 21.78) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.4 s |
[RTN] tracker > | tempo medio por epoca local | 8.4 s |
[RTN] tracker > | pico de VRAM num cliente | 2652 MiB |
[RTN] tracker > | pico de RAM (processo) | 5721 MiB |
[RTN] tracker > | energia da GPU nos clientes | 75.8 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.04 s |
[RTN] tracker > | pico de RAM na agregacao | +136 MiB medidos; 969 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.034, 10: 0.050 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 44: ok em 0.38 h
[RTN] sementes > ===== semente 45 (4/5) =====
[RTN] rtn/run > experimento federado: retinanet-fedbn
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fedbn-3/input codigo=/nfs/tmp/bernardozschaber/fedbn-3/input output=/output/seed_45
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fedbn', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_45', 'RETINA_SEED': '45', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=45, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 59 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/Annotation.csv (113694 bytes)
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
[RTN] OK: construcao do Dataset | 6.8s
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
[RTN] fl/srv > estrategia=fedbn; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.2 MB (97/362 tensores; BatchNorm: 265 tensores, locais)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.4s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 09:55:59] offline tracker init
[codecarbon WARNING @ 09:55:59] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fedbn-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_45/tracker
[RTN] OK: montar servidor e clientes | 2.8s
[RTN] INICIO: treino federado (fedbn)
[RTN] fl/srv > INICIO: fedbn, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[17, 10, 6, 16]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fedbn-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.3423 (classification=1.7417, bbox_regression=0.6006), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.4752, LOSS_CLASSIFICATION=1.8617, LOSS_BBOX_REGRESSION=0.6135, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2551 MiB
[RTN] tracker > rodada 1 cliente 0: treino=7.7s (7.7s/epoca), VRAM pico=2551 MiB, RAM pico=3242 MiB, energia GPU=1539 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[34, 15, 11, 12]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=2.9952 (classification=2.3863, bbox_regression=0.6089), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.7223, LOSS_CLASSIFICATION=2.1248, LOSS_BBOX_REGRESSION=0.5975, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2590 MiB
[RTN] tracker > rodada 1 cliente 1: treino=5.7s (5.7s/epoca), VRAM pico=2590 MiB, RAM pico=3412 MiB, energia GPU=1251 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[2, 48, 8, 6]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.3811 (classification=1.7799, bbox_regression=0.6012), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=2.1605 (classification=1.5724, bbox_regression=0.5881), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.5945, LOSS_CLASSIFICATION=1.9994, LOSS_BBOX_REGRESSION=0.5951, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2636 MiB
[RTN] tracker > rodada 1 cliente 2: treino=10.1s (10.1s/epoca), VRAM pico=2636 MiB, RAM pico=3520 MiB, energia GPU=2257 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[1, 13, 2, 6]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=2.7536 (classification=2.1126, bbox_regression=0.6410), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.5033 (classification=1.9130, bbox_regression=0.5903), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.9561, LOSS_CLASSIFICATION=2.3570, LOSS_BBOX_REGRESSION=0.5991, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2519 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2519 MiB, RAM pico=3672 MiB, energia GPU=2123 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[10, 1, 4, 7]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=2.5647 (classification=1.9521, bbox_regression=0.6127), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=1.9330 (classification=1.3255, bbox_regression=0.6074), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.8150, LOSS_CLASSIFICATION=2.2064, LOSS_BBOX_REGRESSION=0.6086, BOXES=3207.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2645 MiB
[RTN] tracker > rodada 1 cliente 4: treino=9.3s (9.3s/epoca), VRAM pico=2645 MiB, RAM pico=3879 MiB, energia GPU=2033 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.04s, RAM pico=3898 MiB (+135; modelos em memoria=969 MiB), comunicacao acumulada=1.45 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=9, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=22, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=10, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=1, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=7, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=8, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=7, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] fl/valid > rodada 1: PRECISION=0.3085, RECALL=0.0948, F1=0.1450, AP_TESE=0.0345, AP_VOC=0.1696, AP50=0.0159, F1_IOU50=0.0400, THRESHOLD=0.5000, PREDICTIONS=94.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.3000, F1_BEST_THRESHOLD=0.2471
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.1696 na rodada 1; limiar escolhido=0.30
[RTN] fl/srv > rodada 1/30 concluida em 46s; loss_treino=2.7290, F1_val=0.1450, AP_VOC_val=0.1696
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.4044 (classification=0.8083, bbox_regression=0.5962), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.3546, LOSS_CLASSIFICATION=0.7584, LOSS_BBOX_REGRESSION=0.5962, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2547 MiB, RAM pico=4578 MiB, energia GPU=1275 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.3942 (classification=0.8086, bbox_regression=0.5856), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.6462, LOSS_CLASSIFICATION=1.0615, LOSS_BBOX_REGRESSION=0.5847, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2587 MiB
[RTN] tracker > rodada 2 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2587 MiB, RAM pico=4529 MiB, energia GPU=1000 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.6540 (classification=1.0987, bbox_regression=0.5553), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=1.5127 (classification=0.9071, bbox_regression=0.6057), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.9139, LOSS_CLASSIFICATION=1.3421, LOSS_BBOX_REGRESSION=0.5718, BOXES=5745.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2635 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.1s (10.1s/epoca), VRAM pico=2635 MiB, RAM pico=4730 MiB, energia GPU=1741 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
/nfs/tmp/bernardozschaber/fedbn-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=2.2057 (classification=1.6273, bbox_regression=0.5783), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=1.5890 (classification=1.0085, bbox_regression=0.5805), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=3.1048, LOSS_CLASSIFICATION=2.5486, LOSS_BBOX_REGRESSION=0.5562, BOXES=809.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2523 MiB
[RTN] tracker > rodada 2 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2523 MiB, RAM pico=4888 MiB, energia GPU=1982 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=1.7655 (classification=1.1698, bbox_regression=0.5957), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=1.6562 (classification=1.0771, bbox_regression=0.5791), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.0390, LOSS_CLASSIFICATION=1.4495, LOSS_BBOX_REGRESSION=0.5894, BOXES=3187.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2646 MiB
[RTN] tracker > rodada 2 cliente 4: treino=8.9s (8.9s/epoca), VRAM pico=2646 MiB, RAM pico=4967 MiB, energia GPU=1962 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.05s, RAM pico=5079 MiB (+138; modelos em memoria=969 MiB), comunicacao acumulada=2.90 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=13, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=49, acertos(IoU 0.1)=16
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=25, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=23, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=55, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=26, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=15, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=13, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=39, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=24, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=26, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] fl/valid > rodada 2: PRECISION=0.4370, RECALL=0.5784, F1=0.4979, AP_TESE=0.3834, AP_VOC=0.5205, AP50=0.1584, F1_IOU50=0.2785, THRESHOLD=0.5000, PREDICTIONS=405.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.5079
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.1696 -> 0.5205 na rodada 2; limiar escolhido=0.55
[RTN] fl/srv > rodada 2/30 concluida em 44s; loss_treino=2.1034, F1_val=0.4979, AP_VOC_val=0.5205
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.1224 (classification=0.5721, bbox_regression=0.5504), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1278, LOSS_CLASSIFICATION=0.5600, LOSS_BBOX_REGRESSION=0.5678, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2550 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2550 MiB, RAM pico=5449 MiB, energia GPU=1435 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.3407 (classification=0.7836, bbox_regression=0.5571), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4650, LOSS_CLASSIFICATION=0.8989, LOSS_BBOX_REGRESSION=0.5661, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 3 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5471 MiB, energia GPU=1312 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=1.3994 (classification=0.8443, bbox_regression=0.5551), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.2941 (classification=0.7440, bbox_regression=0.5501), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.5378, LOSS_CLASSIFICATION=0.9893, LOSS_BBOX_REGRESSION=0.5485, BOXES=5762.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2634 MiB, RAM pico=5512 MiB, energia GPU=2276 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=5.0932 (classification=4.6697, bbox_regression=0.4235), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=1.3768 (classification=0.7948, bbox_regression=0.5820), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.8228, LOSS_CLASSIFICATION=1.2727, LOSS_BBOX_REGRESSION=0.5501, BOXES=887.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2529 MiB
[RTN] tracker > rodada 3 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2529 MiB, RAM pico=5504 MiB, energia GPU=2175 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.4457 (classification=0.8689, bbox_regression=0.5769), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.1620 (classification=0.6134, bbox_regression=0.5486), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4814, LOSS_CLASSIFICATION=0.9212, LOSS_BBOX_REGRESSION=0.5603, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 3 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2648 MiB, RAM pico=5423 MiB, energia GPU=2140 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.05s, RAM pico=5363 MiB (+112; modelos em memoria=969 MiB), comunicacao acumulada=4.36 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=16, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=10, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=16, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=35, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=25, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=46, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=16, acertos(IoU 0.1)=15
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=22, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=20, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=18, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=50, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=28, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=30, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] fl/valid > rodada 3: PRECISION=0.4803, RECALL=0.6765, F1=0.5617, AP_TESE=0.5525, AP_VOC=0.6838, AP50=0.2472, F1_IOU50=0.3121, THRESHOLD=0.5000, PREDICTIONS=431.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6500, F1_BEST_THRESHOLD=0.6196
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.5205 -> 0.6838 na rodada 3; limiar escolhido=0.65
[RTN] fl/srv > rodada 3/30 concluida em 47s; loss_treino=1.5210, F1_val=0.5617, AP_VOC_val=0.6838
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=1.0317 (classification=0.5052, bbox_regression=0.5265), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0306, LOSS_CLASSIFICATION=0.4957, LOSS_BBOX_REGRESSION=0.5349, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5704 MiB, energia GPU=1493 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.1832 (classification=0.6487, bbox_regression=0.5345), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2493, LOSS_CLASSIFICATION=0.7058, LOSS_BBOX_REGRESSION=0.5435, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 4 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2593 MiB, RAM pico=5664 MiB, energia GPU=1361 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.3457 (classification=0.8093, bbox_regression=0.5364), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.1269 (classification=0.6062, bbox_regression=0.5207), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2729, LOSS_CLASSIFICATION=0.7434, LOSS_BBOX_REGRESSION=0.5295, BOXES=5796.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 4 cliente 2: treino=11.2s (11.2s/epoca), VRAM pico=2640 MiB, RAM pico=5722 MiB, energia GPU=2357 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=1.4712 (classification=1.0637, bbox_regression=0.4074), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=0.9771 (classification=0.4452, bbox_regression=0.5319), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.1686, LOSS_CLASSIFICATION=0.6620, LOSS_BBOX_REGRESSION=0.5067, BOXES=862.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 4 cliente 3: treino=10.4s (10.4s/epoca), VRAM pico=2522 MiB, RAM pico=5779 MiB, energia GPU=2275 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.0751 (classification=0.5227, bbox_regression=0.5524), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=1.2512 (classification=0.7393, bbox_regression=0.5118), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.2639, LOSS_CLASSIFICATION=0.7326, LOSS_BBOX_REGRESSION=0.5314, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2651 MiB, RAM pico=5722 MiB, energia GPU=2127 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.06s, RAM pico=5372 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=5.81 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=23, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=18, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=35, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=23, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=22, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] fl/valid > rodada 4: PRECISION=0.6537, RECALL=0.6046, F1=0.6282, AP_TESE=0.5190, AP_VOC=0.6965, AP50=0.3246, F1_IOU50=0.4075, THRESHOLD=0.5000, PREDICTIONS=283.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.6282
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6838 -> 0.6965 na rodada 4; limiar escolhido=0.50
[RTN] fl/srv > rodada 4/30 concluida em 49s; loss_treino=1.2063, F1_val=0.6282, AP_VOC_val=0.6965
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=0.9837 (classification=0.4827, bbox_regression=0.5011), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9518, LOSS_CLASSIFICATION=0.4457, LOSS_BBOX_REGRESSION=0.5061, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2548 MiB
[RTN] tracker > rodada 5 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5737 MiB, energia GPU=1509 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=1.0420 (classification=0.5275, bbox_regression=0.5145), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1471, LOSS_CLASSIFICATION=0.6225, LOSS_BBOX_REGRESSION=0.5246, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2591 MiB
[RTN] tracker > rodada 5 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2591 MiB, RAM pico=5692 MiB, energia GPU=1310 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.6618 (classification=1.1497, bbox_regression=0.5122), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.0492 (classification=0.5434, bbox_regression=0.5058), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.2730, LOSS_CLASSIFICATION=0.7644, LOSS_BBOX_REGRESSION=0.5086, BOXES=5723.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 5 cliente 2: treino=11.2s (11.2s/epoca), VRAM pico=2638 MiB, RAM pico=5702 MiB, energia GPU=2401 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=1.2137 (classification=0.7027, bbox_regression=0.5110), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=1.0775 (classification=0.5719, bbox_regression=0.5056), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.3110, LOSS_CLASSIFICATION=0.8393, LOSS_BBOX_REGRESSION=0.4717, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2519 MiB
[RTN] tracker > rodada 5 cliente 3: treino=10.3s (10.3s/epoca), VRAM pico=2519 MiB, RAM pico=5700 MiB, energia GPU=2226 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=1.0645 (classification=0.5554, bbox_regression=0.5091), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=1.0287 (classification=0.5085, bbox_regression=0.5202), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.3474, LOSS_CLASSIFICATION=0.8490, LOSS_BBOX_REGRESSION=0.4985, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2643 MiB
[RTN] tracker > rodada 5 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2643 MiB, RAM pico=5636 MiB, energia GPU=2118 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.05s, RAM pico=5333 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=7.26 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=24, acertos(IoU 0.1)=15
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=28, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=14, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=15, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=24, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 5: PRECISION=0.7484, RECALL=0.7680, F1=0.7581, AP_TESE=0.6931, AP_VOC=0.8236, AP50=0.3596, F1_IOU50=0.5032, THRESHOLD=0.5000, PREDICTIONS=314.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.7581
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6965 -> 0.8236 na rodada 5; limiar escolhido=0.50
[RTN] fl/srv > rodada 5/30 concluida em 48s; loss_treino=1.2329, F1_val=0.7581, AP_VOC_val=0.8236
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=0.8752 (classification=0.3861, bbox_regression=0.4891), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9070, LOSS_CLASSIFICATION=0.4242, LOSS_BBOX_REGRESSION=0.4828, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 6 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2547 MiB, RAM pico=5661 MiB, energia GPU=1430 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=0.9902 (classification=0.4797, bbox_regression=0.5104), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1224, LOSS_CLASSIFICATION=0.6169, LOSS_BBOX_REGRESSION=0.5055, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2590 MiB
[RTN] tracker > rodada 6 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2590 MiB, RAM pico=5631 MiB, energia GPU=1298 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=1.3070 (classification=0.8067, bbox_regression=0.5003), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.1043 (classification=0.6273, bbox_regression=0.4770), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.5636, LOSS_CLASSIFICATION=1.0795, LOSS_BBOX_REGRESSION=0.4840, BOXES=5784.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2636 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2636 MiB, RAM pico=5633 MiB, energia GPU=2338 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=0.8718 (classification=0.4028, bbox_regression=0.4689), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=0.7661 (classification=0.3231, bbox_regression=0.4430), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0200, LOSS_CLASSIFICATION=0.5757, LOSS_BBOX_REGRESSION=0.4444, BOXES=801.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2524 MiB
[RTN] tracker > rodada 6 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2524 MiB, RAM pico=5611 MiB, energia GPU=2205 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=0.9295 (classification=0.4602, bbox_regression=0.4693), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=0.8386 (classification=0.3967, bbox_regression=0.4419), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.9977, LOSS_CLASSIFICATION=0.5171, LOSS_BBOX_REGRESSION=0.4806, BOXES=3224.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2645 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2645 MiB, RAM pico=5623 MiB, energia GPU=2105 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.04s, RAM pico=5345 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=8.71 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=30, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=37, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=23, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=15, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=8, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=29, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=18, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 6: PRECISION=0.7195, RECALL=0.8301, F1=0.7709, AP_TESE=0.7094, AP_VOC=0.8061, AP50=0.3429, F1_IOU50=0.4917, THRESHOLD=0.5000, PREDICTIONS=353.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.7709
[RTN] fl/ckpt > sem melhora: AP atual=0.8061, melhor=0.8236 (rodada 5)
[RTN] fl/srv > rodada 6/30 concluida em 46s; loss_treino=1.1488, F1_val=0.7709, AP_VOC_val=0.8061
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.8573 (classification=0.3856, bbox_regression=0.4716), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8671, LOSS_CLASSIFICATION=0.4091, LOSS_BBOX_REGRESSION=0.4579, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5592 MiB, energia GPU=1392 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=1.1497 (classification=0.6620, bbox_regression=0.4877), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0649, LOSS_CLASSIFICATION=0.5786, LOSS_BBOX_REGRESSION=0.4862, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2587 MiB
[RTN] tracker > rodada 7 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2587 MiB, RAM pico=5578 MiB, energia GPU=1338 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=1.0028 (classification=0.5212, bbox_regression=0.4815), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=1.0983 (classification=0.6098, bbox_regression=0.4885), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0788, LOSS_CLASSIFICATION=0.6071, LOSS_BBOX_REGRESSION=0.4717, BOXES=5747.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2637 MiB
[RTN] tracker > rodada 7 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2637 MiB, RAM pico=5638 MiB, energia GPU=2329 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=0.9818 (classification=0.5209, bbox_regression=0.4608), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=0.7741 (classification=0.3575, bbox_regression=0.4166), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0296, LOSS_CLASSIFICATION=0.6001, LOSS_BBOX_REGRESSION=0.4295, BOXES=841.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2523 MiB
[RTN] tracker > rodada 7 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2523 MiB, RAM pico=5580 MiB, energia GPU=2190 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=0.8850 (classification=0.4128, bbox_regression=0.4722), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=0.8989 (classification=0.4616, bbox_regression=0.4373), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9457, LOSS_CLASSIFICATION=0.4918, LOSS_BBOX_REGRESSION=0.4539, BOXES=3200.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2646 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2646 MiB, RAM pico=5557 MiB, energia GPU=2094 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.04s, RAM pico=5305 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=10.16 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=36, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=24, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=16, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=22, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 7: PRECISION=0.7291, RECALL=0.8529, F1=0.7861, AP_TESE=0.7795, AP_VOC=0.8616, AP50=0.4511, F1_IOU50=0.5633, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8165
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8236 -> 0.8616 na rodada 7; limiar escolhido=0.60
[RTN] fl/srv > rodada 7/30 concluida em 47s; loss_treino=1.0035, F1_val=0.7861, AP_VOC_val=0.8616
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.8876 (classification=0.4349, bbox_regression=0.4527), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8245, LOSS_CLASSIFICATION=0.3906, LOSS_BBOX_REGRESSION=0.4339, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2550 MiB
[RTN] tracker > rodada 8 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2550 MiB, RAM pico=5620 MiB, energia GPU=1317 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=1.0034 (classification=0.5404, bbox_regression=0.4630), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0252, LOSS_CLASSIFICATION=0.5641, LOSS_BBOX_REGRESSION=0.4611, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2594 MiB
[RTN] tracker > rodada 8 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2594 MiB, RAM pico=5587 MiB, energia GPU=1343 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=1.0077 (classification=0.5340, bbox_regression=0.4737), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=0.9639 (classification=0.4947, bbox_regression=0.4691), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0613, LOSS_CLASSIFICATION=0.6100, LOSS_BBOX_REGRESSION=0.4513, BOXES=5765.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 8 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2640 MiB, RAM pico=5573 MiB, energia GPU=2368 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=0.7482 (classification=0.3331, bbox_regression=0.4151), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.7049 (classification=0.3067, bbox_regression=0.3982), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9498, LOSS_CLASSIFICATION=0.5516, LOSS_BBOX_REGRESSION=0.3981, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 8 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2522 MiB, RAM pico=5617 MiB, energia GPU=2218 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=1.1132 (classification=0.6158, bbox_regression=0.4974), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=1.0651 (classification=0.6342, bbox_regression=0.4309), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.1158, LOSS_CLASSIFICATION=0.6848, LOSS_BBOX_REGRESSION=0.4310, BOXES=3248.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 8 cliente 4: treino=10.0s (9.9s/epoca), VRAM pico=2652 MiB, RAM pico=5594 MiB, energia GPU=2134 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.04s, RAM pico=5313 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=11.62 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=31, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=38, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=21, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=26, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=14, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=23, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=17, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 8: PRECISION=0.7647, RECALL=0.8497, F1=0.8050, AP_TESE=0.7651, AP_VOC=0.8630, AP50=0.5152, F1_IOU50=0.6068, THRESHOLD=0.5000, PREDICTIONS=340.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8050
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8616 -> 0.8630 na rodada 8; limiar escolhido=0.50
[RTN] fl/srv > rodada 8/30 concluida em 47s; loss_treino=1.0063, F1_val=0.8050, AP_VOC_val=0.8630
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.7682 (classification=0.3639, bbox_regression=0.4044), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8031, LOSS_CLASSIFICATION=0.3877, LOSS_BBOX_REGRESSION=0.4154, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5612 MiB, energia GPU=1471 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=0.8909 (classification=0.4539, bbox_regression=0.4370), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9728, LOSS_CLASSIFICATION=0.5331, LOSS_BBOX_REGRESSION=0.4398, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 9 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2588 MiB, RAM pico=5600 MiB, energia GPU=1379 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=1.0288 (classification=0.6218, bbox_regression=0.4069), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=1.1145 (classification=0.6825, bbox_regression=0.4320), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9989, LOSS_CLASSIFICATION=0.5592, LOSS_BBOX_REGRESSION=0.4396, BOXES=5775.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 9 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2639 MiB, RAM pico=5618 MiB, energia GPU=2406 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=1.0880 (classification=0.6691, bbox_regression=0.4189), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=0.7903 (classification=0.5002, bbox_regression=0.2901), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9182, LOSS_CLASSIFICATION=0.5597, LOSS_BBOX_REGRESSION=0.3585, BOXES=752.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 9 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5602 MiB, energia GPU=2173 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=0.8005 (classification=0.3852, bbox_regression=0.4154), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=0.9668 (classification=0.5401, bbox_regression=0.4267), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=1.0075, LOSS_CLASSIFICATION=0.6022, LOSS_BBOX_REGRESSION=0.4053, BOXES=3193.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2648 MiB, RAM pico=5533 MiB, energia GPU=1986 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.06s, RAM pico=5332 MiB (+12; modelos em memoria=969 MiB), comunicacao acumulada=13.07 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=28, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=37, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=22, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=25, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=8, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=14, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 9: PRECISION=0.7864, RECALL=0.8301, F1=0.8076, AP_TESE=0.7706, AP_VOC=0.8759, AP50=0.5382, F1_IOU50=0.6169, THRESHOLD=0.5000, PREDICTIONS=323.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8163
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8630 -> 0.8759 na rodada 9; limiar escolhido=0.55
[RTN] fl/srv > rodada 9/30 concluida em 47s; loss_treino=0.9485, F1_val=0.8076, AP_VOC_val=0.8759
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.8928 (classification=0.4691, bbox_regression=0.4238), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.7858, LOSS_CLASSIFICATION=0.3832, LOSS_BBOX_REGRESSION=0.4026, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5584 MiB, energia GPU=1430 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=1.0756 (classification=0.6232, bbox_regression=0.4524), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9800, LOSS_CLASSIFICATION=0.5547, LOSS_BBOX_REGRESSION=0.4253, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 10 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2589 MiB, RAM pico=5584 MiB, energia GPU=1297 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=0.8382 (classification=0.4048, bbox_regression=0.4334), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=1.0603 (classification=0.6154, bbox_regression=0.4449), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9402, LOSS_CLASSIFICATION=0.5152, LOSS_BBOX_REGRESSION=0.4250, BOXES=5735.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2638 MiB
[RTN] tracker > rodada 10 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2638 MiB, RAM pico=5594 MiB, energia GPU=2354 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.6729 (classification=0.3185, bbox_regression=0.3543), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.7199 (classification=0.3794, bbox_regression=0.3404), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=1.0157, LOSS_CLASSIFICATION=0.6492, LOSS_BBOX_REGRESSION=0.3665, BOXES=806.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 10 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2520 MiB, RAM pico=5588 MiB, energia GPU=2225 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=1.0648 (classification=0.6450, bbox_regression=0.4198), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.6508 (classification=0.2799, bbox_regression=0.3709), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8536, LOSS_CLASSIFICATION=0.4567, LOSS_BBOX_REGRESSION=0.3970, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2645 MiB, RAM pico=5581 MiB, energia GPU=2019 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.04s, RAM pico=5335 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=14.52 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=32, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=33, acertos(IoU 0.1)=25
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=21, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=28, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=24, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 10: PRECISION=0.8389, RECALL=0.8170, F1=0.8278, AP_TESE=0.7530, AP_VOC=0.8750, AP50=0.5388, F1_IOU50=0.6424, THRESHOLD=0.5000, PREDICTIONS=298.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.4500, F1_BEST_THRESHOLD=0.8323
[RTN] fl/ckpt > sem melhora: AP atual=0.8750, melhor=0.8759 (rodada 9)
[RTN] fl/srv > rodada 10/30 concluida em 47s; loss_treino=0.9209, F1_val=0.8278, AP_VOC_val=0.8750
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.6900 (classification=0.3103, bbox_regression=0.3797), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7730, LOSS_CLASSIFICATION=0.3783, LOSS_BBOX_REGRESSION=0.3947, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5638 MiB, energia GPU=1465 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=0.8631 (classification=0.4660, bbox_regression=0.3971), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9367, LOSS_CLASSIFICATION=0.5235, LOSS_BBOX_REGRESSION=0.4131, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 11 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2590 MiB, RAM pico=5606 MiB, energia GPU=1300 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.9409 (classification=0.5088, bbox_regression=0.4321), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=1.4021 (classification=0.9640, bbox_regression=0.4381), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=1.0240, LOSS_CLASSIFICATION=0.6111, LOSS_BBOX_REGRESSION=0.4129, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 11 cliente 2: treino=10.2s (10.2s/epoca), VRAM pico=2636 MiB, RAM pico=5623 MiB, energia GPU=2249 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.5955 (classification=0.2140, bbox_regression=0.3815), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=0.6134 (classification=0.2643, bbox_regression=0.3490), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8040, LOSS_CLASSIFICATION=0.4545, LOSS_BBOX_REGRESSION=0.3495, BOXES=853.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 11 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2522 MiB, RAM pico=5599 MiB, energia GPU=2127 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=0.9710 (classification=0.6098, bbox_regression=0.3612), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=0.8758 (classification=0.4680, bbox_regression=0.4078), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8678, LOSS_CLASSIFICATION=0.4789, LOSS_BBOX_REGRESSION=0.3889, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2647 MiB, RAM pico=5542 MiB, energia GPU=2032 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.05s, RAM pico=5344 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=15.97 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=22, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 11: PRECISION=0.7901, RECALL=0.8856, F1=0.8351, AP_TESE=0.8205, AP_VOC=0.8981, AP50=0.5624, F1_IOU50=0.6502, THRESHOLD=0.5000, PREDICTIONS=343.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8447
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8759 -> 0.8981 na rodada 11; limiar escolhido=0.55
[RTN] fl/srv > rodada 11/30 concluida em 46s; loss_treino=0.8871, F1_val=0.8351, AP_VOC_val=0.8981
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.7223 (classification=0.3661, bbox_regression=0.3562), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7533, LOSS_CLASSIFICATION=0.3655, LOSS_BBOX_REGRESSION=0.3878, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 12 cliente 0: treino=7.0s (7.0s/epoca), VRAM pico=2549 MiB, RAM pico=5646 MiB, energia GPU=1482 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.9722 (classification=0.5756, bbox_regression=0.3966), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9633, LOSS_CLASSIFICATION=0.5604, LOSS_BBOX_REGRESSION=0.4028, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 12 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2593 MiB, RAM pico=5616 MiB, energia GPU=1356 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=0.9567 (classification=0.5296, bbox_regression=0.4271), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=0.8203 (classification=0.4040, bbox_regression=0.4164), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9138, LOSS_CLASSIFICATION=0.5024, LOSS_BBOX_REGRESSION=0.4114, BOXES=5778.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 12 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2640 MiB, RAM pico=5648 MiB, energia GPU=2399 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.5387 (classification=0.1828, bbox_regression=0.3560), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=0.6111 (classification=0.3324, bbox_regression=0.2787), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.8228, LOSS_CLASSIFICATION=0.4901, LOSS_BBOX_REGRESSION=0.3326, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2519 MiB
[RTN] tracker > rodada 12 cliente 3: treino=10.3s (10.3s/epoca), VRAM pico=2519 MiB, RAM pico=5594 MiB, energia GPU=2193 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.7843 (classification=0.4439, bbox_regression=0.3404), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=0.6768 (classification=0.3372, bbox_regression=0.3396), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.8619, LOSS_CLASSIFICATION=0.4851, LOSS_BBOX_REGRESSION=0.3768, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2642 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.9s (9.9s/epoca), VRAM pico=2642 MiB, RAM pico=5600 MiB, energia GPU=2132 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.04s, RAM pico=5341 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=17.42 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 12: PRECISION=0.7542, RECALL=0.8824, F1=0.8133, AP_TESE=0.8173, AP_VOC=0.8834, AP50=0.5785, F1_IOU50=0.6476, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8304
[RTN] fl/ckpt > sem melhora: AP atual=0.8834, melhor=0.8981 (rodada 11)
[RTN] fl/srv > rodada 12/30 concluida em 48s; loss_treino=0.8631, F1_val=0.8133, AP_VOC_val=0.8834
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.8014 (classification=0.4009, bbox_regression=0.4005), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7607, LOSS_CLASSIFICATION=0.3757, LOSS_BBOX_REGRESSION=0.3850, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 13 cliente 0: treino=7.0s (7.0s/epoca), VRAM pico=2549 MiB, RAM pico=5645 MiB, energia GPU=1505 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=0.7878 (classification=0.4040, bbox_regression=0.3838), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9149, LOSS_CLASSIFICATION=0.5177, LOSS_BBOX_REGRESSION=0.3972, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 13 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5641 MiB, energia GPU=1338 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.9816 (classification=0.5787, bbox_regression=0.4029), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.9414 (classification=0.5249, bbox_regression=0.4165), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=1.0329, LOSS_CLASSIFICATION=0.6301, LOSS_BBOX_REGRESSION=0.4028, BOXES=5847.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 13 cliente 2: treino=11.2s (11.2s/epoca), VRAM pico=2640 MiB, RAM pico=5634 MiB, energia GPU=2440 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=0.7697 (classification=0.3739, bbox_regression=0.3958), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.9846 (classification=0.6145, bbox_regression=0.3701), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7247, LOSS_CLASSIFICATION=0.3799, LOSS_BBOX_REGRESSION=0.3448, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 13 cliente 3: treino=10.3s (10.3s/epoca), VRAM pico=2525 MiB, RAM pico=5613 MiB, energia GPU=2154 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.6268 (classification=0.2652, bbox_regression=0.3616), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.7681 (classification=0.3855, bbox_regression=0.3826), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7579, LOSS_CLASSIFICATION=0.3826, LOSS_BBOX_REGRESSION=0.3753, BOXES=3233.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2647 MiB, RAM pico=5592 MiB, energia GPU=2104 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.04s, RAM pico=5352 MiB (+10; modelos em memoria=969 MiB), comunicacao acumulada=18.88 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 13: PRECISION=0.8085, RECALL=0.8693, F1=0.8378, AP_TESE=0.7948, AP_VOC=0.8844, AP50=0.5754, F1_IOU50=0.6677, THRESHOLD=0.5000, PREDICTIONS=329.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8378
[RTN] fl/ckpt > sem melhora: AP atual=0.8844, melhor=0.8981 (rodada 11)
[RTN] fl/srv > rodada 13/30 concluida em 48s; loss_treino=0.8411, F1_val=0.8378, AP_VOC_val=0.8844
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.7393 (classification=0.3768, bbox_regression=0.3625), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7465, LOSS_CLASSIFICATION=0.3660, LOSS_BBOX_REGRESSION=0.3805, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 14 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5651 MiB, energia GPU=1435 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=0.8263 (classification=0.4401, bbox_regression=0.3862), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9232, LOSS_CLASSIFICATION=0.5305, LOSS_BBOX_REGRESSION=0.3928, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2592 MiB
[RTN] tracker > rodada 14 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2592 MiB, RAM pico=5538 MiB, energia GPU=1343 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.9856 (classification=0.5647, bbox_regression=0.4208), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=0.7638 (classification=0.3685, bbox_regression=0.3953), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9035, LOSS_CLASSIFICATION=0.5025, LOSS_BBOX_REGRESSION=0.4010, BOXES=5739.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 14 cliente 2: treino=11.2s (11.2s/epoca), VRAM pico=2640 MiB, RAM pico=5607 MiB, energia GPU=2390 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=0.6151 (classification=0.2870, bbox_regression=0.3281), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.8615 (classification=0.4986, bbox_regression=0.3629), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7638, LOSS_CLASSIFICATION=0.4219, LOSS_BBOX_REGRESSION=0.3419, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 14 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2522 MiB, RAM pico=5586 MiB, energia GPU=2167 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.7553 (classification=0.3521, bbox_regression=0.4032), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.8235 (classification=0.4120, bbox_regression=0.4116), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8655, LOSS_CLASSIFICATION=0.4949, LOSS_BBOX_REGRESSION=0.3706, BOXES=3240.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.9s (9.9s/epoca), VRAM pico=2643 MiB, RAM pico=5605 MiB, energia GPU=2141 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.04s, RAM pico=5357 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=20.33 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 14: PRECISION=0.7857, RECALL=0.8987, F1=0.8384, AP_TESE=0.8322, AP_VOC=0.8997, AP50=0.6138, F1_IOU50=0.6890, THRESHOLD=0.5000, PREDICTIONS=350.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8425
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8981 -> 0.8997 na rodada 14; limiar escolhido=0.60
[RTN] fl/srv > rodada 14/30 concluida em 48s; loss_treino=0.8408, F1_val=0.8384, AP_VOC_val=0.8997
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.7643 (classification=0.3856, bbox_regression=0.3786), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7353, LOSS_CLASSIFICATION=0.3608, LOSS_BBOX_REGRESSION=0.3745, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5653 MiB, energia GPU=1464 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.7325 (classification=0.3699, bbox_regression=0.3627), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8852, LOSS_CLASSIFICATION=0.4993, LOSS_BBOX_REGRESSION=0.3859, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 15 cliente 1: treino=6.2s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5624 MiB, energia GPU=1343 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=1.0090 (classification=0.5914, bbox_regression=0.4177), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=0.8858 (classification=0.4694, bbox_regression=0.4164), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.9198, LOSS_CLASSIFICATION=0.5235, LOSS_BBOX_REGRESSION=0.3964, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 15 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2635 MiB, RAM pico=5584 MiB, energia GPU=2281 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=0.6044 (classification=0.2672, bbox_regression=0.3372), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.7608 (classification=0.3814, bbox_regression=0.3794), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.6910, LOSS_CLASSIFICATION=0.3535, LOSS_BBOX_REGRESSION=0.3375, BOXES=857.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 15 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2524 MiB, RAM pico=5561 MiB, energia GPU=2202 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.8876 (classification=0.5134, bbox_regression=0.3742), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.6840 (classification=0.3273, bbox_regression=0.3567), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7677, LOSS_CLASSIFICATION=0.4079, LOSS_BBOX_REGRESSION=0.3598, BOXES=3218.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2649 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.6s (9.5s/epoca), VRAM pico=2649 MiB, RAM pico=5576 MiB, energia GPU=2092 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.05s, RAM pico=5375 MiB (+54; modelos em memoria=969 MiB), comunicacao acumulada=21.78 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 15: PRECISION=0.7765, RECALL=0.8856, F1=0.8275, AP_TESE=0.8189, AP_VOC=0.8960, AP50=0.6513, F1_IOU50=0.6931, THRESHOLD=0.5000, PREDICTIONS=349.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8433
[RTN] fl/ckpt > sem melhora: AP atual=0.8960, melhor=0.8997 (rodada 14)
[RTN] fl/srv > rodada 15/30 concluida em 47s; loss_treino=0.7990, F1_val=0.8275, AP_VOC_val=0.8960
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.6472 (classification=0.3110, bbox_regression=0.3362), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7326, LOSS_CLASSIFICATION=0.3592, LOSS_BBOX_REGRESSION=0.3734, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5646 MiB, energia GPU=1457 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.7837 (classification=0.4072, bbox_regression=0.3765), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.9066, LOSS_CLASSIFICATION=0.5255, LOSS_BBOX_REGRESSION=0.3811, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 16 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5571 MiB, energia GPU=1344 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=0.8326 (classification=0.4633, bbox_regression=0.3693), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8648 (classification=0.4813, bbox_regression=0.3835), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8823, LOSS_CLASSIFICATION=0.4896, LOSS_BBOX_REGRESSION=0.3928, BOXES=5754.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 16 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2639 MiB, RAM pico=5649 MiB, energia GPU=2274 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=0.6303 (classification=0.2903, bbox_regression=0.3400), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.6136 (classification=0.2643, bbox_regression=0.3492), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.6615, LOSS_CLASSIFICATION=0.3364, LOSS_BBOX_REGRESSION=0.3251, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 16 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2524 MiB, RAM pico=5645 MiB, energia GPU=2152 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.9360 (classification=0.5459, bbox_regression=0.3901), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.6574 (classification=0.3166, bbox_regression=0.3408), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7471, LOSS_CLASSIFICATION=0.3830, LOSS_BBOX_REGRESSION=0.3641, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2646 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2646 MiB, RAM pico=5620 MiB, energia GPU=2098 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.04s, RAM pico=5383 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=23.23 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=52, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 16: PRECISION=0.7887, RECALL=0.9150, F1=0.8472, AP_TESE=0.8423, AP_VOC=0.8979, AP50=0.6175, F1_IOU50=0.6929, THRESHOLD=0.5000, PREDICTIONS=355.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8472
[RTN] fl/ckpt > sem melhora: AP atual=0.8979, melhor=0.8997 (rodada 14)
[RTN] fl/srv > rodada 16/30 concluida em 46s; loss_treino=0.7804, F1_val=0.8472, AP_VOC_val=0.8979
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.6577 (classification=0.3093, bbox_regression=0.3484), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7293, LOSS_CLASSIFICATION=0.3594, LOSS_BBOX_REGRESSION=0.3699, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 17 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5658 MiB, energia GPU=1490 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=0.8823 (classification=0.4982, bbox_regression=0.3841), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8911, LOSS_CLASSIFICATION=0.5126, LOSS_BBOX_REGRESSION=0.3786, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 17 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5590 MiB, energia GPU=1327 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.8407 (classification=0.4681, bbox_regression=0.3726), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=0.7258 (classification=0.3788, bbox_regression=0.3470), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8698, LOSS_CLASSIFICATION=0.4806, LOSS_BBOX_REGRESSION=0.3892, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 17 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2639 MiB, RAM pico=5590 MiB, energia GPU=2350 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.4497 (classification=0.1801, bbox_regression=0.2696), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=0.7299 (classification=0.3809, bbox_regression=0.3489), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7023, LOSS_CLASSIFICATION=0.3741, LOSS_BBOX_REGRESSION=0.3282, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 17 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2524 MiB, RAM pico=5634 MiB, energia GPU=2240 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.6385 (classification=0.3039, bbox_regression=0.3346), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.7582 (classification=0.3934, bbox_regression=0.3647), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8265, LOSS_CLASSIFICATION=0.4684, LOSS_BBOX_REGRESSION=0.3581, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2651 MiB
[RTN] tracker > rodada 17 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2651 MiB, RAM pico=5577 MiB, energia GPU=2134 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.05s, RAM pico=5384 MiB (+47; modelos em memoria=969 MiB), comunicacao acumulada=24.68 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=35, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 17: PRECISION=0.8190, RECALL=0.8725, F1=0.8449, AP_TESE=0.8096, AP_VOC=0.8986, AP50=0.6284, F1_IOU50=0.7025, THRESHOLD=0.5000, PREDICTIONS=326.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8500
[RTN] fl/ckpt > sem melhora: AP atual=0.8986, melhor=0.8997 (rodada 14)
[RTN] fl/srv > rodada 17/30 concluida em 48s; loss_treino=0.8021, F1_val=0.8449, AP_VOC_val=0.8986
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.7833 (classification=0.3849, bbox_regression=0.3984), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7311, LOSS_CLASSIFICATION=0.3610, LOSS_BBOX_REGRESSION=0.3701, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 18 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5651 MiB, energia GPU=1495 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=0.8750 (classification=0.5036, bbox_regression=0.3714), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8807, LOSS_CLASSIFICATION=0.5064, LOSS_BBOX_REGRESSION=0.3743, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 18 cliente 1: treino=6.5s (6.5s/epoca), VRAM pico=2593 MiB, RAM pico=5559 MiB, energia GPU=1322 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.8348 (classification=0.4405, bbox_regression=0.3943), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.8167 (classification=0.4015, bbox_regression=0.4151), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8671, LOSS_CLASSIFICATION=0.4754, LOSS_BBOX_REGRESSION=0.3916, BOXES=5826.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 18 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2635 MiB, RAM pico=5594 MiB, energia GPU=2342 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.6764 (classification=0.3481, bbox_regression=0.3283), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.6919 (classification=0.3536, bbox_regression=0.3383), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.6787, LOSS_CLASSIFICATION=0.3452, LOSS_BBOX_REGRESSION=0.3335, BOXES=875.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 18 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5593 MiB, energia GPU=2155 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=6.4319 (classification=6.1686, bbox_regression=0.2633), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.6123 (classification=0.2802, bbox_regression=0.3321), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7869, LOSS_CLASSIFICATION=0.4319, LOSS_BBOX_REGRESSION=0.3550, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2648 MiB, RAM pico=5647 MiB, energia GPU=2098 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.04s, RAM pico=5384 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=26.14 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 18: PRECISION=0.7902, RECALL=0.8987, F1=0.8410, AP_TESE=0.8395, AP_VOC=0.9043, AP50=0.6462, F1_IOU50=0.7034, THRESHOLD=0.5000, PREDICTIONS=348.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8557
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8997 -> 0.9043 na rodada 18; limiar escolhido=0.60
[RTN] fl/srv > rodada 18/30 concluida em 48s; loss_treino=0.7858, F1_val=0.8410, AP_VOC_val=0.9043
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.6683 (classification=0.3154, bbox_regression=0.3529), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7234, LOSS_CLASSIFICATION=0.3548, LOSS_BBOX_REGRESSION=0.3686, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5638 MiB, energia GPU=1428 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=1.0694 (classification=0.6500, bbox_regression=0.4194), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8556, LOSS_CLASSIFICATION=0.4823, LOSS_BBOX_REGRESSION=0.3733, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2594 MiB
[RTN] tracker > rodada 19 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2594 MiB, RAM pico=5627 MiB, energia GPU=1341 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=0.6953 (classification=0.3252, bbox_regression=0.3701), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.9214 (classification=0.5210, bbox_regression=0.4005), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8524, LOSS_CLASSIFICATION=0.4678, LOSS_BBOX_REGRESSION=0.3845, BOXES=5770.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 19 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2639 MiB, RAM pico=5650 MiB, energia GPU=2391 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=1.0523 (classification=0.6605, bbox_regression=0.3918), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.8096 (classification=0.3934, bbox_regression=0.4162), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.6897, LOSS_CLASSIFICATION=0.3662, LOSS_BBOX_REGRESSION=0.3236, BOXES=846.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 19 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2524 MiB, RAM pico=5560 MiB, energia GPU=2211 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.5982 (classification=0.2514, bbox_regression=0.3467), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.8339 (classification=0.4717, bbox_regression=0.3622), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7216, LOSS_CLASSIFICATION=0.3690, LOSS_BBOX_REGRESSION=0.3526, BOXES=3197.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 19 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2645 MiB, RAM pico=5555 MiB, energia GPU=2119 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.05s, RAM pico=5373 MiB (+42; modelos em memoria=969 MiB), comunicacao acumulada=27.59 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=52, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 19: PRECISION=0.7658, RECALL=0.9085, F1=0.8311, AP_TESE=0.8340, AP_VOC=0.9029, AP50=0.6700, F1_IOU50=0.6996, THRESHOLD=0.5000, PREDICTIONS=363.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8442
[RTN] fl/ckpt > sem melhora: AP atual=0.9029, melhor=0.9043 (rodada 18)
[RTN] fl/srv > rodada 19/30 concluida em 47s; loss_treino=0.7655, F1_val=0.8311, AP_VOC_val=0.9029
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.7257 (classification=0.3664, bbox_regression=0.3593), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7245, LOSS_CLASSIFICATION=0.3557, LOSS_BBOX_REGRESSION=0.3688, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2548 MiB, RAM pico=5652 MiB, energia GPU=1448 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.9146 (classification=0.5317, bbox_regression=0.3829), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8760, LOSS_CLASSIFICATION=0.5044, LOSS_BBOX_REGRESSION=0.3716, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5569 MiB, energia GPU=1320 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.8373 (classification=0.4565, bbox_regression=0.3808), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.7984 (classification=0.4501, bbox_regression=0.3483), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.9272, LOSS_CLASSIFICATION=0.5489, LOSS_BBOX_REGRESSION=0.3782, BOXES=5760.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 20 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2637 MiB, RAM pico=5568 MiB, energia GPU=2333 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.6051 (classification=0.2778, bbox_regression=0.3273), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.6394 (classification=0.2925, bbox_regression=0.3469), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.6866, LOSS_CLASSIFICATION=0.3625, LOSS_BBOX_REGRESSION=0.3241, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 20 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2522 MiB, RAM pico=5592 MiB, energia GPU=2219 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.7284 (classification=0.3542, bbox_regression=0.3742), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.7076 (classification=0.3491, bbox_regression=0.3585), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.6887, LOSS_CLASSIFICATION=0.3387, LOSS_BBOX_REGRESSION=0.3500, BOXES=3236.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2653 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2653 MiB, RAM pico=5613 MiB, energia GPU=2050 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.05s, RAM pico=5376 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=29.04 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 20: PRECISION=0.7581, RECALL=0.9216, F1=0.8319, AP_TESE=0.8530, AP_VOC=0.9035, AP50=0.6647, F1_IOU50=0.7080, THRESHOLD=0.5000, PREDICTIONS=372.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8548
[RTN] fl/ckpt > sem melhora: AP atual=0.9035, melhor=0.9043 (rodada 18)
[RTN] fl/srv > rodada 20/30 concluida em 47s; loss_treino=0.7793, F1_val=0.8319, AP_VOC_val=0.9035
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.7413 (classification=0.3643, bbox_regression=0.3769), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7163, LOSS_CLASSIFICATION=0.3500, LOSS_BBOX_REGRESSION=0.3664, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5642 MiB, energia GPU=1456 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=0.8939 (classification=0.5277, bbox_regression=0.3662), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8635, LOSS_CLASSIFICATION=0.4929, LOSS_BBOX_REGRESSION=0.3706, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 21 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2588 MiB, RAM pico=5629 MiB, energia GPU=1353 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.7163 (classification=0.3451, bbox_regression=0.3712), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=0.8445 (classification=0.4549, bbox_regression=0.3896), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8294, LOSS_CLASSIFICATION=0.4483, LOSS_BBOX_REGRESSION=0.3811, BOXES=5823.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 21 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2640 MiB, RAM pico=5620 MiB, energia GPU=2404 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.5460 (classification=0.2181, bbox_regression=0.3279), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=0.7575 (classification=0.3924, bbox_regression=0.3651), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8328, LOSS_CLASSIFICATION=0.5174, LOSS_BBOX_REGRESSION=0.3154, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 21 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2521 MiB, RAM pico=5554 MiB, energia GPU=2201 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.6430 (classification=0.2826, bbox_regression=0.3604), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=1.9716 (classification=1.6995, bbox_regression=0.2721), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7469, LOSS_CLASSIFICATION=0.4044, LOSS_BBOX_REGRESSION=0.3425, BOXES=3249.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2641 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2641 MiB, RAM pico=5567 MiB, energia GPU=2037 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.04s, RAM pico=5377 MiB (+37; modelos em memoria=969 MiB), comunicacao acumulada=30.49 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 21: PRECISION=0.7772, RECALL=0.9118, F1=0.8391, AP_TESE=0.8479, AP_VOC=0.9081, AP50=0.6636, F1_IOU50=0.7038, THRESHOLD=0.5000, PREDICTIONS=359.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8516
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9043 -> 0.9081 na rodada 21; limiar escolhido=0.60
[RTN] fl/srv > rodada 21/30 concluida em 48s; loss_treino=0.7994, F1_val=0.8391, AP_VOC_val=0.9081
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.7537 (classification=0.3782, bbox_regression=0.3755), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7202, LOSS_CLASSIFICATION=0.3538, LOSS_BBOX_REGRESSION=0.3664, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 22 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5653 MiB, energia GPU=1509 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.8488 (classification=0.4725, bbox_regression=0.3763), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8636, LOSS_CLASSIFICATION=0.4914, LOSS_BBOX_REGRESSION=0.3722, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2594 MiB
[RTN] tracker > rodada 22 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2594 MiB, RAM pico=5635 MiB, energia GPU=1381 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.8963 (classification=0.5053, bbox_regression=0.3910), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.9022 (classification=0.4987, bbox_regression=0.4035), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8405, LOSS_CLASSIFICATION=0.4601, LOSS_BBOX_REGRESSION=0.3803, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2636 MiB
[RTN] tracker > rodada 22 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2636 MiB, RAM pico=5569 MiB, energia GPU=2417 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.6359 (classification=0.3019, bbox_regression=0.3340), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=0.4964 (classification=0.1946, bbox_regression=0.3019), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.6830, LOSS_CLASSIFICATION=0.3727, LOSS_BBOX_REGRESSION=0.3103, BOXES=824.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2528 MiB
[RTN] tracker > rodada 22 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2528 MiB, RAM pico=5588 MiB, energia GPU=2202 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.8799 (classification=0.4850, bbox_regression=0.3949), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=1.1359 (classification=0.8765, bbox_regression=0.2594), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7143, LOSS_CLASSIFICATION=0.3617, LOSS_BBOX_REGRESSION=0.3526, BOXES=3191.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2647 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2647 MiB, RAM pico=5634 MiB, energia GPU=2077 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.04s, RAM pico=5383 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=31.94 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 22: PRECISION=0.7931, RECALL=0.9020, F1=0.8440, AP_TESE=0.8468, AP_VOC=0.9107, AP50=0.6941, F1_IOU50=0.7125, THRESHOLD=0.5000, PREDICTIONS=348.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8562
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9081 -> 0.9107 na rodada 22; limiar escolhido=0.60
[RTN] fl/srv > rodada 22/30 concluida em 48s; loss_treino=0.7599, F1_val=0.8440, AP_VOC_val=0.9107
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.9278 (classification=0.5456, bbox_regression=0.3822), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7205, LOSS_CLASSIFICATION=0.3558, LOSS_BBOX_REGRESSION=0.3646, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2549 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5690 MiB, energia GPU=1476 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.7467 (classification=0.3887, bbox_regression=0.3580), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8485, LOSS_CLASSIFICATION=0.4784, LOSS_BBOX_REGRESSION=0.3701, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 23 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5691 MiB, energia GPU=1330 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.7502 (classification=0.3807, bbox_regression=0.3695), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.8044 (classification=0.4161, bbox_regression=0.3884), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8537, LOSS_CLASSIFICATION=0.4766, LOSS_BBOX_REGRESSION=0.3771, BOXES=5777.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 23 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2635 MiB, RAM pico=5679 MiB, energia GPU=2337 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.5284 (classification=0.2404, bbox_regression=0.2880), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.6289 (classification=0.2987, bbox_regression=0.3302), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6497, LOSS_CLASSIFICATION=0.3319, LOSS_BBOX_REGRESSION=0.3178, BOXES=832.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 23 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2522 MiB, RAM pico=5588 MiB, energia GPU=2073 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.7220 (classification=0.3840, bbox_regression=0.3381), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.6176 (classification=0.2862, bbox_regression=0.3314), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7144, LOSS_CLASSIFICATION=0.3618, LOSS_BBOX_REGRESSION=0.3526, BOXES=3212.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2652 MiB, RAM pico=5603 MiB, energia GPU=2098 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.04s, RAM pico=5398 MiB (+12; modelos em memoria=969 MiB), comunicacao acumulada=33.40 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 23: PRECISION=0.7778, RECALL=0.9150, F1=0.8408, AP_TESE=0.8483, AP_VOC=0.9080, AP50=0.6530, F1_IOU50=0.6997, THRESHOLD=0.5000, PREDICTIONS=360.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8506
[RTN] fl/ckpt > sem melhora: AP atual=0.9080, melhor=0.9107 (rodada 22)
[RTN] fl/srv > rodada 23/30 concluida em 46s; loss_treino=0.7534, F1_val=0.8408, AP_VOC_val=0.9080
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.6212 (classification=0.2771, bbox_regression=0.3440), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7170, LOSS_CLASSIFICATION=0.3523, LOSS_BBOX_REGRESSION=0.3647, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5675 MiB, energia GPU=1419 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.7944 (classification=0.4264, bbox_regression=0.3680), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8642, LOSS_CLASSIFICATION=0.4923, LOSS_BBOX_REGRESSION=0.3719, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 24 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2588 MiB, RAM pico=5591 MiB, energia GPU=1301 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.7713 (classification=0.3960, bbox_regression=0.3754), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=1.2543 (classification=0.8470, bbox_regression=0.4073), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8403, LOSS_CLASSIFICATION=0.4585, LOSS_BBOX_REGRESSION=0.3817, BOXES=5767.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 24 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2636 MiB, RAM pico=5615 MiB, energia GPU=2353 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=0.6735 (classification=0.3091, bbox_regression=0.3644), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.4531 (classification=0.1723, bbox_regression=0.2808), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6715, LOSS_CLASSIFICATION=0.3461, LOSS_BBOX_REGRESSION=0.3253, BOXES=864.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2529 MiB
[RTN] tracker > rodada 24 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2529 MiB, RAM pico=5619 MiB, energia GPU=2056 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.7760 (classification=0.3947, bbox_regression=0.3814), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.8958 (classification=0.4873, bbox_regression=0.4086), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6935, LOSS_CLASSIFICATION=0.3423, LOSS_BBOX_REGRESSION=0.3512, BOXES=3249.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2648 MiB, RAM pico=5590 MiB, energia GPU=2084 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.04s, RAM pico=5396 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=34.85 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=53, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 24: PRECISION=0.7668, RECALL=0.9346, F1=0.8424, AP_TESE=0.8709, AP_VOC=0.9190, AP50=0.6969, F1_IOU50=0.7128, THRESHOLD=0.5000, PREDICTIONS=373.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8539
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9107 -> 0.9190 na rodada 24; limiar escolhido=0.60
[RTN] fl/srv > rodada 24/30 concluida em 46s; loss_treino=0.7521, F1_val=0.8424, AP_VOC_val=0.9190
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.6773 (classification=0.3157, bbox_regression=0.3616), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7194, LOSS_CLASSIFICATION=0.3535, LOSS_BBOX_REGRESSION=0.3659, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2550 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2550 MiB, RAM pico=5695 MiB, energia GPU=1490 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.7263 (classification=0.3899, bbox_regression=0.3364), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8761, LOSS_CLASSIFICATION=0.5032, LOSS_BBOX_REGRESSION=0.3729, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2592 MiB
[RTN] tracker > rodada 25 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2592 MiB, RAM pico=5602 MiB, energia GPU=1367 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.6373 (classification=0.3089, bbox_regression=0.3284), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8516 (classification=0.4657, bbox_regression=0.3859), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8321, LOSS_CLASSIFICATION=0.4506, LOSS_BBOX_REGRESSION=0.3815, BOXES=5742.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2640 MiB
[RTN] tracker > rodada 25 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2640 MiB, RAM pico=5623 MiB, energia GPU=2404 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.4992 (classification=0.1725, bbox_regression=0.3267), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.6746 (classification=0.3452, bbox_regression=0.3294), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6430, LOSS_CLASSIFICATION=0.3277, LOSS_BBOX_REGRESSION=0.3153, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2529 MiB
[RTN] tracker > rodada 25 cliente 3: treino=10.3s (10.3s/epoca), VRAM pico=2529 MiB, RAM pico=5489 MiB, energia GPU=2180 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.7593 (classification=0.4033, bbox_regression=0.3560), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.6031 (classification=0.2437, bbox_regression=0.3594), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7842, LOSS_CLASSIFICATION=0.4326, LOSS_BBOX_REGRESSION=0.3516, BOXES=3225.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2652 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2652 MiB, RAM pico=5535 MiB, energia GPU=2129 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.05s, RAM pico=5393 MiB (+54; modelos em memoria=969 MiB), comunicacao acumulada=36.30 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 25: PRECISION=0.8011, RECALL=0.9216, F1=0.8571, AP_TESE=0.8582, AP_VOC=0.9118, AP50=0.6582, F1_IOU50=0.7204, THRESHOLD=0.5000, PREDICTIONS=352.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8571
[RTN] fl/ckpt > sem melhora: AP atual=0.9118, melhor=0.9190 (rodada 24)
[RTN] fl/srv > rodada 25/30 concluida em 48s; loss_treino=0.7655, F1_val=0.8571, AP_VOC_val=0.9118
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.6797 (classification=0.3415, bbox_regression=0.3382), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7183, LOSS_CLASSIFICATION=0.3546, LOSS_BBOX_REGRESSION=0.3636, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2547 MiB
[RTN] tracker > rodada 26 cliente 0: treino=7.0s (7.0s/epoca), VRAM pico=2547 MiB, RAM pico=5657 MiB, energia GPU=1495 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.7363 (classification=0.3913, bbox_regression=0.3450), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8680, LOSS_CLASSIFICATION=0.4959, LOSS_BBOX_REGRESSION=0.3721, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2588 MiB
[RTN] tracker > rodada 26 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2588 MiB, RAM pico=5617 MiB, energia GPU=1359 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.8093 (classification=0.4400, bbox_regression=0.3694), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.8184 (classification=0.4218, bbox_regression=0.3967), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8421, LOSS_CLASSIFICATION=0.4690, LOSS_BBOX_REGRESSION=0.3731, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 26 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2635 MiB, RAM pico=5639 MiB, energia GPU=2337 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.8050 (classification=0.3803, bbox_regression=0.4247), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.5502 (classification=0.2416, bbox_regression=0.3086), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6706, LOSS_CLASSIFICATION=0.3434, LOSS_BBOX_REGRESSION=0.3272, BOXES=869.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 26 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2525 MiB, RAM pico=5603 MiB, energia GPU=2215 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.6640 (classification=0.3294, bbox_regression=0.3346), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.7309 (classification=0.3326, bbox_regression=0.3983), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6628, LOSS_CLASSIFICATION=0.3226, LOSS_BBOX_REGRESSION=0.3403, BOXES=3242.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 26 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2645 MiB, RAM pico=5633 MiB, energia GPU=2125 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.04s, RAM pico=5394 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=37.75 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 26: PRECISION=0.7680, RECALL=0.9085, F1=0.8323, AP_TESE=0.8502, AP_VOC=0.9127, AP50=0.6644, F1_IOU50=0.7006, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8571
[RTN] fl/ckpt > sem melhora: AP atual=0.9127, melhor=0.9190 (rodada 24)
[RTN] fl/srv > rodada 26/30 concluida em 48s; loss_treino=0.7462, F1_val=0.8323, AP_VOC_val=0.9127
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6858 (classification=0.3274, bbox_regression=0.3584), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7211, LOSS_CLASSIFICATION=0.3567, LOSS_BBOX_REGRESSION=0.3644, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5688 MiB, energia GPU=1478 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8043 (classification=0.4438, bbox_regression=0.3604), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8773, LOSS_CLASSIFICATION=0.5061, LOSS_BBOX_REGRESSION=0.3712, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2590 MiB
[RTN] tracker > rodada 27 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2590 MiB, RAM pico=5606 MiB, energia GPU=1305 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.8108 (classification=0.4159, bbox_regression=0.3950), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=1.0562 (classification=0.7298, bbox_regression=0.3264), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8295, LOSS_CLASSIFICATION=0.4524, LOSS_BBOX_REGRESSION=0.3771, BOXES=5757.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 27 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2639 MiB, RAM pico=5590 MiB, energia GPU=2267 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.5750 (classification=0.2660, bbox_regression=0.3089), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.6428 (classification=0.3029, bbox_regression=0.3399), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6645, LOSS_CLASSIFICATION=0.3563, LOSS_BBOX_REGRESSION=0.3082, BOXES=828.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2527 MiB
[RTN] tracker > rodada 27 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2527 MiB, RAM pico=5497 MiB, energia GPU=2194 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.6526 (classification=0.3026, bbox_regression=0.3500), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.6517 (classification=0.2985, bbox_regression=0.3532), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7667, LOSS_CLASSIFICATION=0.4198, LOSS_BBOX_REGRESSION=0.3469, BOXES=3235.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 27 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2645 MiB, RAM pico=5528 MiB, energia GPU=2099 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.05s, RAM pico=5397 MiB (+61; modelos em memoria=969 MiB), comunicacao acumulada=39.20 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 27: PRECISION=0.7737, RECALL=0.9052, F1=0.8343, AP_TESE=0.8468, AP_VOC=0.9089, AP50=0.6631, F1_IOU50=0.6958, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8492
[RTN] fl/ckpt > sem melhora: AP atual=0.9089, melhor=0.9190 (rodada 24)
[RTN] fl/srv > rodada 27/30 concluida em 46s; loss_treino=0.7665, F1_val=0.8343, AP_VOC_val=0.9089
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.6646 (classification=0.3243, bbox_regression=0.3402), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7151, LOSS_CLASSIFICATION=0.3501, LOSS_BBOX_REGRESSION=0.3650, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2549 MiB, RAM pico=5698 MiB, energia GPU=1480 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=1.1378 (classification=0.7327, bbox_regression=0.4051), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8750, LOSS_CLASSIFICATION=0.5025, LOSS_BBOX_REGRESSION=0.3725, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 28 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2589 MiB, RAM pico=5666 MiB, energia GPU=1323 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.8319 (classification=0.4336, bbox_regression=0.3983), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.7562 (classification=0.3880, bbox_regression=0.3682), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8254, LOSS_CLASSIFICATION=0.4444, LOSS_BBOX_REGRESSION=0.3810, BOXES=5799.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 28 cliente 2: treino=11.1s (11.1s/epoca), VRAM pico=2639 MiB, RAM pico=5589 MiB, energia GPU=2381 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.5744 (classification=0.2477, bbox_regression=0.3267), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.6966 (classification=0.3354, bbox_regression=0.3612), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7157, LOSS_CLASSIFICATION=0.3923, LOSS_BBOX_REGRESSION=0.3234, BOXES=837.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2527 MiB
[RTN] tracker > rodada 28 cliente 3: treino=10.3s (10.3s/epoca), VRAM pico=2527 MiB, RAM pico=5548 MiB, energia GPU=2250 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=4.0862 (classification=3.8630, bbox_regression=0.2232), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.6489 (classification=0.3082, bbox_regression=0.3407), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7909, LOSS_CLASSIFICATION=0.4426, LOSS_BBOX_REGRESSION=0.3483, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.8s (9.8s/epoca), VRAM pico=2645 MiB, RAM pico=5637 MiB, energia GPU=2145 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.04s, RAM pico=5402 MiB (+2; modelos em memoria=969 MiB), comunicacao acumulada=40.66 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 28: PRECISION=0.7960, RECALL=0.9183, F1=0.8528, AP_TESE=0.8563, AP_VOC=0.9110, AP50=0.6516, F1_IOU50=0.7132, THRESHOLD=0.5000, PREDICTIONS=353.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8567
[RTN] fl/ckpt > sem melhora: AP atual=0.9110, melhor=0.9190 (rodada 24)
[RTN] fl/srv > rodada 28/30 concluida em 48s; loss_treino=0.7818, F1_val=0.8528, AP_VOC_val=0.9110
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.6293 (classification=0.2989, bbox_regression=0.3304), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7287, LOSS_CLASSIFICATION=0.3635, LOSS_BBOX_REGRESSION=0.3652, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 29 cliente 0: treino=7.0s (7.0s/epoca), VRAM pico=2549 MiB, RAM pico=5703 MiB, energia GPU=1491 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=0.8239 (classification=0.4611, bbox_regression=0.3628), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8879, LOSS_CLASSIFICATION=0.5134, LOSS_BBOX_REGRESSION=0.3745, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2594 MiB
[RTN] tracker > rodada 29 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2594 MiB, RAM pico=5715 MiB, energia GPU=1314 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.6865 (classification=0.3389, bbox_regression=0.3476), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.8653 (classification=0.4729, bbox_regression=0.3924), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8196, LOSS_CLASSIFICATION=0.4436, LOSS_BBOX_REGRESSION=0.3760, BOXES=5777.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2637 MiB
[RTN] tracker > rodada 29 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2637 MiB, RAM pico=5689 MiB, energia GPU=2372 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=1.2051 (classification=0.9368, bbox_regression=0.2682), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.5087 (classification=0.2954, bbox_regression=0.2133), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7102, LOSS_CLASSIFICATION=0.3901, LOSS_BBOX_REGRESSION=0.3201, BOXES=830.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2524 MiB
[RTN] tracker > rodada 29 cliente 3: treino=10.2s (10.2s/epoca), VRAM pico=2524 MiB, RAM pico=5569 MiB, energia GPU=2209 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.7153 (classification=0.3383, bbox_regression=0.3771), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.5587 (classification=0.2447, bbox_regression=0.3141), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6793, LOSS_CLASSIFICATION=0.3273, LOSS_BBOX_REGRESSION=0.3520, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2649 MiB
[RTN] tracker > rodada 29 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2649 MiB, RAM pico=5628 MiB, energia GPU=2118 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.06s, RAM pico=5407 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=42.11 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 29: PRECISION=0.7983, RECALL=0.9183, F1=0.8541, AP_TESE=0.8607, AP_VOC=0.9132, AP50=0.6663, F1_IOU50=0.7112, THRESHOLD=0.5000, PREDICTIONS=352.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8541
[RTN] fl/ckpt > sem melhora: AP atual=0.9132, melhor=0.9190 (rodada 24)
[RTN] fl/srv > rodada 29/30 concluida em 48s; loss_treino=0.7579, F1_val=0.8541, AP_VOC_val=0.9132
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.7029 (classification=0.3394, bbox_regression=0.3635), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7237, LOSS_CLASSIFICATION=0.3585, LOSS_BBOX_REGRESSION=0.3653, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 30 cliente 0: treino=7.0s (7.0s/epoca), VRAM pico=2548 MiB, RAM pico=5665 MiB, energia GPU=1398 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9898 (classification=0.5836, bbox_regression=0.4063), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8795, LOSS_CLASSIFICATION=0.5045, LOSS_BBOX_REGRESSION=0.3750, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 30 cliente 1: treino=6.3s (6.3s/epoca), VRAM pico=2589 MiB, RAM pico=5619 MiB, energia GPU=1151 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.7481 (classification=0.3731, bbox_regression=0.3750), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.6364 (classification=0.2952, bbox_regression=0.3411), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8377, LOSS_CLASSIFICATION=0.4570, LOSS_BBOX_REGRESSION=0.3807, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 30 cliente 2: treino=11.0s (10.9s/epoca), VRAM pico=2636 MiB, RAM pico=5631 MiB, energia GPU=1856 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.4804 (classification=0.2013, bbox_regression=0.2791), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.6252 (classification=0.3053, bbox_regression=0.3199), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6210, LOSS_CLASSIFICATION=0.2992, LOSS_BBOX_REGRESSION=0.3218, BOXES=822.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 30 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2522 MiB, RAM pico=5724 MiB, energia GPU=2005 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.7920 (classification=0.4358, bbox_regression=0.3562), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.7919 (classification=0.4162, bbox_regression=0.3757), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6644, LOSS_CLASSIFICATION=0.3159, LOSS_BBOX_REGRESSION=0.3484, BOXES=3242.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2646 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2646 MiB, RAM pico=5572 MiB, energia GPU=2122 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.04s, RAM pico=5409 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=43.56 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=47, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 30: PRECISION=0.7821, RECALL=0.9150, F1=0.8434, AP_TESE=0.8549, AP_VOC=0.9130, AP50=0.6651, F1_IOU50=0.7048, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8525
[RTN] fl/ckpt > sem melhora: AP atual=0.9130, melhor=0.9190 (rodada 24)
[RTN] fl/srv > rodada 30/30 concluida em 47s; loss_treino=0.7361, F1_val=0.8434, AP_VOC_val=0.9130
[RTN] OK: treino federado (fedbn) | 1412.1s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 24 com limiar 0.60
[RTN] rtn/aval > teste c0 1/2: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c0 2/2: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste c1 1/4: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=38, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste c1 2/4: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste c1 3/4: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > teste c1 4/4: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=15, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste c2 1/7: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=47, acertos(IoU 0.1)=34
[RTN] rtn/aval > teste c2 2/7: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=17, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste c2 3/7: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=32, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste c2 4/7: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=53, acertos(IoU 0.1)=38
[RTN] rtn/aval > teste c2 5/7: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=54, acertos(IoU 0.1)=39
[RTN] rtn/aval > teste c2 6/7: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c2 7/7: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=29, acertos(IoU 0.1)=24
[RTN] rtn/aval > teste c3 1/12: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste c3 2/12: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c3 3/12: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 4/12: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=17, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste c3 5/12: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c3 6/12: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 7/12: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c3 8/12: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste c3 9/12: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 10/12: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste c3 11/12: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste c3 12/12: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste c4 1/15: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste c4 2/15: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c4 3/15: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste c4 4/15: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=24, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste c4 5/15: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste c4 6/15: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c4 7/15: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=21, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste c4 8/15: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste c4 9/15: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste c4 10/15: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c4 11/15: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=26, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste c4 12/15: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste c4 13/15: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=29, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste c4 14/15: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=27, acertos(IoU 0.1)=24
[RTN] rtn/aval > teste c4 15/15: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8031, RECALL=0.9235, F1=0.8591, AP_TESE=0.8733, AP_VOC=0.9252, AP50=0.7087, F1_IOU50=0.7409, THRESHOLD=0.5000, PREDICTIONS=706.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.60 (escolhido na validacao): PRECISION=0.8685, RECALL=0.8388, F1=0.8534, AP_TESE=0.8040, AP_VOC=0.9252, AP50=0.7087, F1_IOU50=0.7374, THRESHOLD=0.6000, PREDICTIONS=593.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.034s +- 0.011s, RAM +16 MiB (modelos em memoria=969 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.063s +- 0.002s, RAM +122 MiB (modelos em memoria=1662 MiB)
[RTN] OK: escalabilidade da agregacao | 1.0s
[codecarbon WARNING @ 10:19:38] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.56 GB (download 21.78 + upload 21.78) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.7 s |
[RTN] tracker > | tempo medio por epoca local | 8.7 s |
[RTN] tracker > | pico de VRAM num cliente | 2653 MiB |
[RTN] tracker > | pico de RAM (processo) | 5779 MiB |
[RTN] tracker > | energia da GPU nos clientes | 77.9 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.05 s |
[RTN] tracker > | pico de RAM na agregacao | +138 MiB medidos; 969 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.034, 10: 0.063 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 45: ok em 0.40 h
[RTN] sementes > ===== semente 46 (5/5) =====
[RTN] rtn/run > experimento federado: retinanet-fedbn
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/fedbn-3/input codigo=/nfs/tmp/bernardozschaber/fedbn-3/input output=/output/seed_46
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_FL_ESTRATEGIA': 'fedbn', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24', 'RETINA_OUTPUT_DIR': '/output/seed_46', 'RETINA_SEED': '46', 'RETINA_SEEDS': '42,43,44,45,46', 'RETINA_SEMENTE_FILHO': '1', 'RETINA_SPLIT_SEED': '42'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=4, shuffle=True, semente=46, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 40 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 59 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3/input | 13 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/fedbn-3/input/Dataset/Annotation.csv (113694 bytes)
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
[RTN] rtn/exp > checkpoint: /output/seed_46/retinanet_bacilos.pt
[RTN] fl/srv > estrategia=fedbn; modelo: 36,352,630 parametros, state_dict=145.6 MB; trafega por envio=145.2 MB (97/362 tensores; BatchNorm: 265 tensores, locais)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] rtn/dados > teste dos workers do DataLoader: ok (4 workers, lote (4, 3, 640, 640) em 0.4s)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 10:19:52] offline tracker init
[codecarbon WARNING @ 10:19:52] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/fedbn-3/input/tracker.py:267: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/seed_46/tracker
[RTN] OK: montar servidor e clientes | 2.8s
[RTN] INICIO: treino federado (fedbn)
[RTN] fl/srv > INICIO: fedbn, 5 clientes (lamina), 30 rodadas x 1 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/30; lotes=42
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[13, 7, 6, 14]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/fedbn-3/input/RetinaExperiment.py:278: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/30, lote 25/42: loss=2.4827 (classification=1.8458, bbox_regression=0.6370), lr=3.87e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.6677, LOSS_CLASSIFICATION=2.0559, LOSS_BBOX_REGRESSION=0.6118, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2545 MiB
[RTN] tracker > rodada 1 cliente 0: treino=7.9s (7.9s/epoca), VRAM pico=2545 MiB, RAM pico=3244 MiB, energia GPU=1552 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=38
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[10, 11, 4, 14]
[RTN] rtn/treino > epoca 1/30, lote 25/38: loss=2.2474 (classification=1.6660, bbox_regression=0.5814), lr=4.27e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.8665, LOSS_CLASSIFICATION=2.2699, LOSS_BBOX_REGRESSION=0.5967, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2588 MiB
[RTN] tracker > rodada 1 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2588 MiB, RAM pico=3367 MiB, energia GPU=1263 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=70
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[50, 23, 32, 3]
[RTN] rtn/treino > epoca 1/30, lote 25/70: loss=2.2908 (classification=1.7102, bbox_regression=0.5805), lr=2.33e-04
[RTN] rtn/treino > epoca 1/30, lote 50/70: loss=2.5525 (classification=1.9399, bbox_regression=0.6126), lr=4.64e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=4.2315, LOSS_CLASSIFICATION=3.6532, LOSS_BBOX_REGRESSION=0.5783, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2634 MiB
[RTN] tracker > rodada 1 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2634 MiB, RAM pico=3500 MiB, energia GPU=2243 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=66
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[1, 6, 1, 5]
[RTN] rtn/treino > epoca 1/30, lote 25/66: loss=2.7134 (classification=2.1189, bbox_regression=0.5945), lr=2.47e-04
[RTN] rtn/treino > epoca 1/30, lote 50/66: loss=2.4234 (classification=1.8428, bbox_regression=0.5806), lr=4.92e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=2.9548, LOSS_CLASSIFICATION=2.3734, LOSS_BBOX_REGRESSION=0.5814, BOXES=853.0000, lotes=66/66 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2518 MiB
[RTN] tracker > rodada 1 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2518 MiB, RAM pico=3742 MiB, energia GPU=2151 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 1/30; lotes=62
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[7, 7, 36, 1]
[RTN] rtn/treino > epoca 1/30, lote 25/62: loss=3.3294 (classification=2.6941, bbox_regression=0.6353), lr=2.63e-04
[RTN] rtn/treino > epoca 1/30, lote 50/62: loss=2.2981 (classification=1.6844, bbox_regression=0.6137), lr=5.23e-04
[RTN] rtn/treino > fim da epoca 1/30: loss_medio=3.1837, LOSS_CLASSIFICATION=2.5753, LOSS_BBOX_REGRESSION=0.6083, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=6.48e-04
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2647 MiB
[RTN] tracker > rodada 1 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2647 MiB, RAM pico=3812 MiB, energia GPU=2001 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 1 servidor: agregacao=0.05s, RAM pico=3897 MiB (+135; modelos em memoria=969 MiB), comunicacao acumulada=1.45 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=7, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=16, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=5, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=14, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=3, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=6, acertos(IoU 0.1)=3
[RTN] fl/valid > rodada 1: PRECISION=0.4270, RECALL=0.1242, F1=0.1924, AP_TESE=0.0599, AP_VOC=0.2382, AP50=0.0236, F1_IOU50=0.0506, THRESHOLD=0.5000, PREDICTIONS=89.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.3500, F1_BEST_THRESHOLD=0.3208
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.2382 na rodada 1; limiar escolhido=0.35
[RTN] fl/srv > rodada 1/30 concluida em 47s; loss_treino=3.2719, F1_val=0.1924, AP_VOC_val=0.2382
[RTN] fl/srv > ===== rodada 2/30 =====
[RTN] rtn/treino > inicio da epoca 2/30; lotes=42
[RTN] rtn/treino > epoca 2/30, lote 25/42: loss=1.4086 (classification=0.8082, bbox_regression=0.6004), lr=1.03e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.3946, LOSS_CLASSIFICATION=0.7968, LOSS_BBOX_REGRESSION=0.5978, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 2 cliente 0: treino=6.2s (6.2s/epoca), VRAM pico=2549 MiB, RAM pico=4600 MiB, energia GPU=1347 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=38
[RTN] rtn/treino > epoca 2/30, lote 25/38: loss=1.6442 (classification=1.0713, bbox_regression=0.5729), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.7304, LOSS_CLASSIFICATION=1.1466, LOSS_BBOX_REGRESSION=0.5838, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2593 MiB
[RTN] tracker > rodada 2 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2593 MiB, RAM pico=4529 MiB, energia GPU=1256 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=70
[RTN] rtn/treino > epoca 2/30, lote 25/70: loss=1.8185 (classification=1.2436, bbox_regression=0.5750), lr=8.79e-04
[RTN] rtn/treino > epoca 2/30, lote 50/70: loss=1.3883 (classification=0.8296, bbox_regression=0.5587), lr=1.11e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=1.7534, LOSS_CLASSIFICATION=1.1843, LOSS_BBOX_REGRESSION=0.5691, BOXES=5778.0000, lotes=70/70 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 2 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2639 MiB, RAM pico=4663 MiB, energia GPU=2335 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=66
[RTN] rtn/treino > epoca 2/30, lote 25/66: loss=2.6528 (classification=2.0453, bbox_regression=0.6076), lr=8.93e-04
[RTN] rtn/treino > epoca 2/30, lote 50/66: loss=2.0791 (classification=1.6260, bbox_regression=0.4531), lr=1.14e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.7567, LOSS_CLASSIFICATION=2.2016, LOSS_BBOX_REGRESSION=0.5551, BOXES=810.0000, lotes=66/66 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2519 MiB
[RTN] tracker > rodada 2 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2519 MiB, RAM pico=4843 MiB, energia GPU=2216 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 2/30; lotes=62
[RTN] rtn/treino > epoca 2/30, lote 25/62: loss=2.6689 (classification=2.0435, bbox_regression=0.6254), lr=9.09e-04
[RTN] rtn/treino > epoca 2/30, lote 50/62: loss=1.5283 (classification=0.9422, bbox_regression=0.5860), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 2/30: loss_medio=2.4633, LOSS_CLASSIFICATION=1.8820, LOSS_BBOX_REGRESSION=0.5813, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=1.29e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2644 MiB
[RTN] tracker > rodada 2 cliente 4: treino=9.4s (9.3s/epoca), VRAM pico=2644 MiB, RAM pico=5051 MiB, energia GPU=1996 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 2 servidor: agregacao=0.04s, RAM pico=5069 MiB (+142; modelos em memoria=969 MiB), comunicacao acumulada=2.90 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=22, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=21, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=43, acertos(IoU 0.1)=15
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=30, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=24, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=43, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=19, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=30, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=39, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=28, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=27, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=41, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=29, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=26, acertos(IoU 0.1)=13
[RTN] fl/valid > rodada 2: PRECISION=0.3784, RECALL=0.5948, F1=0.4625, AP_TESE=0.3994, AP_VOC=0.5192, AP50=0.1340, F1_IOU50=0.2186, THRESHOLD=0.5000, PREDICTIONS=481.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.5008
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.2382 -> 0.5192 na rodada 2; limiar escolhido=0.60
[RTN] fl/srv > rodada 2/30 concluida em 46s; loss_treino=2.0926, F1_val=0.4625, AP_VOC_val=0.5192
[RTN] fl/srv > ===== rodada 3/30 =====
[RTN] rtn/treino > inicio da epoca 3/30; lotes=42
[RTN] rtn/treino > epoca 3/30, lote 25/42: loss=1.3355 (classification=0.7626, bbox_regression=0.5729), lr=1.68e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.1933, LOSS_CLASSIFICATION=0.6250, LOSS_BBOX_REGRESSION=0.5683, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2549 MiB
[RTN] tracker > rodada 3 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5436 MiB, energia GPU=1465 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=38
[RTN] rtn/treino > epoca 3/30, lote 25/38: loss=1.2188 (classification=0.6495, bbox_regression=0.5694), lr=1.72e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4320, LOSS_CLASSIFICATION=0.8662, LOSS_BBOX_REGRESSION=0.5658, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2587 MiB
[RTN] tracker > rodada 3 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2587 MiB, RAM pico=5430 MiB, energia GPU=1304 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=70
[RTN] rtn/treino > epoca 3/30, lote 25/70: loss=1.3849 (classification=0.8276, bbox_regression=0.5572), lr=1.53e-03
[RTN] rtn/treino > epoca 3/30, lote 50/70: loss=1.3751 (classification=0.8235, bbox_regression=0.5516), lr=1.76e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.7192, LOSS_CLASSIFICATION=1.1753, LOSS_BBOX_REGRESSION=0.5439, BOXES=5847.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2640 MiB
[RTN] tracker > rodada 3 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2640 MiB, RAM pico=5441 MiB, energia GPU=2315 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=66
[RTN] rtn/treino > epoca 3/30, lote 25/66: loss=1.4141 (classification=0.8375, bbox_regression=0.5765), lr=1.54e-03
[RTN] rtn/treino > epoca 3/30, lote 50/66: loss=2.2249 (classification=1.6795, bbox_regression=0.5454), lr=1.78e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.6497, LOSS_CLASSIFICATION=1.1045, LOSS_BBOX_REGRESSION=0.5452, BOXES=848.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2524 MiB
[RTN] tracker > rodada 3 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2524 MiB, RAM pico=5358 MiB, energia GPU=2185 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 3/30; lotes=62
/nfs/tmp/bernardozschaber/fedbn-3/input/RetinaExperiment.py:269: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  self.scheduler.step()
[RTN] rtn/treino > epoca 3/30, lote 25/62: loss=1.1943 (classification=0.6198, bbox_regression=0.5745), lr=1.56e-03
[RTN] rtn/treino > epoca 3/30, lote 50/62: loss=1.1911 (classification=0.6328, bbox_regression=0.5583), lr=1.82e-03
[RTN] rtn/treino > fim da epoca 3/30: loss_medio=1.4128, LOSS_CLASSIFICATION=0.8533, LOSS_BBOX_REGRESSION=0.5595, BOXES=3233.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2645 MiB
[RTN] tracker > rodada 3 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2645 MiB, RAM pico=5423 MiB, energia GPU=2024 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 3 servidor: agregacao=0.04s, RAM pico=5361 MiB (+110; modelos em memoria=969 MiB), comunicacao acumulada=4.36 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=23, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=7, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=31, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=13, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=16, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] fl/valid > rodada 3: PRECISION=0.6734, RECALL=0.5458, F1=0.6029, AP_TESE=0.4848, AP_VOC=0.6919, AP50=0.2533, F1_IOU50=0.3430, THRESHOLD=0.5000, PREDICTIONS=248.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.4500, F1_BEST_THRESHOLD=0.6110
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.5192 -> 0.6919 na rodada 3; limiar escolhido=0.45
[RTN] fl/srv > rodada 3/30 concluida em 46s; loss_treino=1.5156, F1_val=0.6029, AP_VOC_val=0.6919
[RTN] fl/srv > ===== rodada 4/30 =====
[RTN] rtn/treino > inicio da epoca 4/30; lotes=42
[RTN] rtn/treino > epoca 4/30, lote 25/42: loss=1.0331 (classification=0.5071, bbox_regression=0.5260), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.0093, LOSS_CLASSIFICATION=0.4748, LOSS_BBOX_REGRESSION=0.5344, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2547 MiB
[RTN] tracker > rodada 4 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2547 MiB, RAM pico=5679 MiB, energia GPU=1446 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=38
[RTN] rtn/treino > epoca 4/30, lote 25/38: loss=1.1150 (classification=0.5696, bbox_regression=0.5454), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.3605, LOSS_CLASSIFICATION=0.8120, LOSS_BBOX_REGRESSION=0.5485, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2591 MiB
[RTN] tracker > rodada 4 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2591 MiB, RAM pico=5633 MiB, energia GPU=1302 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=70
[RTN] rtn/treino > epoca 4/30, lote 25/70: loss=1.2004 (classification=0.6611, bbox_regression=0.5393), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/70: loss=1.2346 (classification=0.7015, bbox_regression=0.5330), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.3094, LOSS_CLASSIFICATION=0.7822, LOSS_BBOX_REGRESSION=0.5272, BOXES=5739.0000, lotes=70/70 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2644 MiB
[RTN] tracker > rodada 4 cliente 2: treino=10.6s (10.5s/epoca), VRAM pico=2644 MiB, RAM pico=5673 MiB, energia GPU=2328 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=66
[RTN] rtn/treino > epoca 4/30, lote 25/66: loss=1.1130 (classification=0.5746, bbox_regression=0.5384), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/66: loss=1.3896 (classification=0.8871, bbox_regression=0.5026), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.4390, LOSS_CLASSIFICATION=0.9229, LOSS_BBOX_REGRESSION=0.5160, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2521 MiB
[RTN] tracker > rodada 4 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2521 MiB, RAM pico=5647 MiB, energia GPU=2136 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 4/30; lotes=62
[RTN] rtn/treino > epoca 4/30, lote 25/62: loss=1.1508 (classification=0.5681, bbox_regression=0.5828), lr=1.94e-03
[RTN] rtn/treino > epoca 4/30, lote 50/62: loss=1.0580 (classification=0.5386, bbox_regression=0.5194), lr=1.94e-03
[RTN] rtn/treino > fim da epoca 4/30: loss_medio=1.3042, LOSS_CLASSIFICATION=0.7735, LOSS_BBOX_REGRESSION=0.5307, BOXES=3240.0000, lotes=62/62 (nao finitos=0), lr=1.94e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 4 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2638 MiB, RAM pico=5676 MiB, energia GPU=1949 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 4 servidor: agregacao=0.04s, RAM pico=5383 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=5.81 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=22, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=23, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=23, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=33, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=17, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=15, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=43, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=17, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=27, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=15, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=12, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=44, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=26, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=31, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=27, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=24, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 4: PRECISION=0.5386, RECALL=0.7745, F1=0.6354, AP_TESE=0.6171, AP_VOC=0.7235, AP50=0.3371, F1_IOU50=0.4129, THRESHOLD=0.5000, PREDICTIONS=440.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.6486
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.6919 -> 0.7235 na rodada 4; limiar escolhido=0.60
[RTN] fl/srv > rodada 4/30 concluida em 45s; loss_treino=1.3006, F1_val=0.6354, AP_VOC_val=0.7235
[RTN] fl/srv > ===== rodada 5/30 =====
[RTN] rtn/treino > inicio da epoca 5/30; lotes=42
[RTN] rtn/treino > epoca 5/30, lote 25/42: loss=0.9299 (classification=0.4286, bbox_regression=0.5013), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=0.9689, LOSS_CLASSIFICATION=0.4575, LOSS_BBOX_REGRESSION=0.5114, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2546 MiB
[RTN] tracker > rodada 5 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2546 MiB, RAM pico=5728 MiB, energia GPU=1447 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=38
[RTN] rtn/treino > epoca 5/30, lote 25/38: loss=1.0447 (classification=0.5353, bbox_regression=0.5094), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.2121, LOSS_CLASSIFICATION=0.6856, LOSS_BBOX_REGRESSION=0.5265, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2592 MiB
[RTN] tracker > rodada 5 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2592 MiB, RAM pico=5598 MiB, energia GPU=1315 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=70
[RTN] rtn/treino > epoca 5/30, lote 25/70: loss=1.2006 (classification=0.6969, bbox_regression=0.5037), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/70: loss=1.1027 (classification=0.5962, bbox_regression=0.5065), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1909, LOSS_CLASSIFICATION=0.6819, LOSS_BBOX_REGRESSION=0.5090, BOXES=5802.0000, lotes=70/70 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2632 MiB
[RTN] tracker > rodada 5 cliente 2: treino=11.0s (11.0s/epoca), VRAM pico=2632 MiB, RAM pico=5602 MiB, energia GPU=2375 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=66
[RTN] rtn/treino > epoca 5/30, lote 25/66: loss=1.1244 (classification=0.6306, bbox_regression=0.4938), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/66: loss=1.2247 (classification=0.7250, bbox_regression=0.4996), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1099, LOSS_CLASSIFICATION=0.6194, LOSS_BBOX_REGRESSION=0.4905, BOXES=857.0000, lotes=66/66 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 5 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2521 MiB, RAM pico=5544 MiB, energia GPU=2122 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 5/30; lotes=62
[RTN] rtn/treino > epoca 5/30, lote 25/62: loss=1.2424 (classification=0.7159, bbox_regression=0.5265), lr=1.93e-03
[RTN] rtn/treino > epoca 5/30, lote 50/62: loss=0.9917 (classification=0.4861, bbox_regression=0.5056), lr=1.92e-03
[RTN] rtn/treino > fim da epoca 5/30: loss_medio=1.1701, LOSS_CLASSIFICATION=0.6699, LOSS_BBOX_REGRESSION=0.5001, BOXES=3218.0000, lotes=62/62 (nao finitos=0), lr=1.92e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] tracker > rodada 5 cliente 4: treino=9.4s (9.3s/epoca), VRAM pico=2647 MiB, RAM pico=5529 MiB, energia GPU=1910 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 5 servidor: agregacao=0.04s, RAM pico=5311 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=7.26 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=14, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=16, acertos(IoU 0.1)=15
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=23, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=7, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=28, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 5: PRECISION=0.7782, RECALL=0.6307, F1=0.6968, AP_TESE=0.5749, AP_VOC=0.7695, AP50=0.3415, F1_IOU50=0.4585, THRESHOLD=0.5000, PREDICTIONS=248.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.4500, F1_BEST_THRESHOLD=0.7015
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7235 -> 0.7695 na rodada 5; limiar escolhido=0.45
[RTN] fl/srv > rodada 5/30 concluida em 46s; loss_treino=1.1364, F1_val=0.6968, AP_VOC_val=0.7695
[RTN] fl/srv > ===== rodada 6/30 =====
[RTN] rtn/treino > inicio da epoca 6/30; lotes=42
[RTN] rtn/treino > epoca 6/30, lote 25/42: loss=0.8582 (classification=0.3906, bbox_regression=0.4675), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=0.8928, LOSS_CLASSIFICATION=0.4100, LOSS_BBOX_REGRESSION=0.4828, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2551 MiB
[RTN] tracker > rodada 6 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2551 MiB, RAM pico=5648 MiB, energia GPU=1417 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=38
[RTN] rtn/treino > epoca 6/30, lote 25/38: loss=1.1184 (classification=0.6215, bbox_regression=0.4970), lr=1.90e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.2468, LOSS_CLASSIFICATION=0.7386, LOSS_BBOX_REGRESSION=0.5081, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2593 MiB
[RTN] tracker > rodada 6 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2593 MiB, RAM pico=5576 MiB, energia GPU=1310 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=70
[RTN] rtn/treino > epoca 6/30, lote 25/70: loss=1.0402 (classification=0.5547, bbox_regression=0.4855), lr=1.91e-03
[RTN] rtn/treino > epoca 6/30, lote 50/70: loss=1.0555 (classification=0.5579, bbox_regression=0.4976), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.1010, LOSS_CLASSIFICATION=0.6091, LOSS_BBOX_REGRESSION=0.4919, BOXES=5754.0000, lotes=70/70 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2639 MiB
[RTN] tracker > rodada 6 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2639 MiB, RAM pico=5572 MiB, energia GPU=2351 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=66
[RTN] rtn/treino > epoca 6/30, lote 25/66: loss=0.9467 (classification=0.4751, bbox_regression=0.4716), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/66: loss=0.9881 (classification=0.5016, bbox_regression=0.4865), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0150, LOSS_CLASSIFICATION=0.5674, LOSS_BBOX_REGRESSION=0.4475, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 6 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2521 MiB, RAM pico=5528 MiB, energia GPU=2134 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 6/30; lotes=62
[RTN] rtn/treino > epoca 6/30, lote 25/62: loss=1.8980 (classification=1.3987, bbox_regression=0.4993), lr=1.90e-03
[RTN] rtn/treino > epoca 6/30, lote 50/62: loss=0.7499 (classification=0.2998, bbox_regression=0.4501), lr=1.89e-03
[RTN] rtn/treino > fim da epoca 6/30: loss_medio=1.0473, LOSS_CLASSIFICATION=0.5647, LOSS_BBOX_REGRESSION=0.4826, BOXES=3237.0000, lotes=62/62 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2647 MiB
[RTN] tracker > rodada 6 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2647 MiB, RAM pico=5575 MiB, energia GPU=1995 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 6 servidor: agregacao=0.03s, RAM pico=5335 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=8.71 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=14, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=17, acertos(IoU 0.1)=15
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 6: PRECISION=0.8700, RECALL=0.6340, F1=0.7335, AP_TESE=0.5899, AP_VOC=0.8309, AP50=0.4332, F1_IOU50=0.5255, THRESHOLD=0.5000, PREDICTIONS=223.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.4000, F1_BEST_THRESHOLD=0.7751
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7695 -> 0.8309 na rodada 6; limiar escolhido=0.40
[RTN] fl/srv > rodada 6/30 concluida em 46s; loss_treino=1.0570, F1_val=0.7335, AP_VOC_val=0.8309
[RTN] fl/srv > ===== rodada 7/30 =====
[RTN] rtn/treino > inicio da epoca 7/30; lotes=42
[RTN] rtn/treino > epoca 7/30, lote 25/42: loss=0.7872 (classification=0.3448, bbox_regression=0.4424), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.8569, LOSS_CLASSIFICATION=0.3981, LOSS_BBOX_REGRESSION=0.4588, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2546 MiB
[RTN] tracker > rodada 7 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2546 MiB, RAM pico=5575 MiB, energia GPU=1437 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=38
[RTN] rtn/treino > epoca 7/30, lote 25/38: loss=1.2042 (classification=0.7095, bbox_regression=0.4947), lr=1.86e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.1834, LOSS_CLASSIFICATION=0.6951, LOSS_BBOX_REGRESSION=0.4883, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2592 MiB
[RTN] tracker > rodada 7 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2592 MiB, RAM pico=5568 MiB, energia GPU=1313 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=70
[RTN] rtn/treino > epoca 7/30, lote 25/70: loss=1.1386 (classification=0.6732, bbox_regression=0.4654), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/70: loss=0.9097 (classification=0.4713, bbox_regression=0.4384), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=1.0520, LOSS_CLASSIFICATION=0.5825, LOSS_BBOX_REGRESSION=0.4694, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2639 MiB
[RTN] tracker > rodada 7 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2639 MiB, RAM pico=5566 MiB, energia GPU=2381 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=66
[RTN] rtn/treino > epoca 7/30, lote 25/66: loss=0.6548 (classification=0.2383, bbox_regression=0.4165), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/66: loss=0.8001 (classification=0.3738, bbox_regression=0.4263), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9167, LOSS_CLASSIFICATION=0.4960, LOSS_BBOX_REGRESSION=0.4207, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 7 cliente 3: treino=9.7s (9.7s/epoca), VRAM pico=2521 MiB, RAM pico=5461 MiB, energia GPU=2066 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 7/30; lotes=62
[RTN] rtn/treino > epoca 7/30, lote 25/62: loss=0.8332 (classification=0.4028, bbox_regression=0.4304), lr=1.87e-03
[RTN] rtn/treino > epoca 7/30, lote 50/62: loss=0.9171 (classification=0.4842, bbox_regression=0.4329), lr=1.85e-03
[RTN] rtn/treino > fim da epoca 7/30: loss_medio=0.9631, LOSS_CLASSIFICATION=0.5161, LOSS_BBOX_REGRESSION=0.4469, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.84e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2649 MiB
[RTN] tracker > rodada 7 cliente 4: treino=9.5s (9.4s/epoca), VRAM pico=2649 MiB, RAM pico=5482 MiB, energia GPU=2017 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 7 servidor: agregacao=0.05s, RAM pico=5333 MiB (+23; modelos em memoria=969 MiB), comunicacao acumulada=10.16 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=28, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=30, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=20, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=27, acertos(IoU 0.1)=25
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=23, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=20, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=13, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=11, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=27, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=26, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 7: PRECISION=0.7317, RECALL=0.7843, F1=0.7571, AP_TESE=0.7013, AP_VOC=0.8225, AP50=0.4265, F1_IOU50=0.5363, THRESHOLD=0.5000, PREDICTIONS=328.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.7658
[RTN] fl/ckpt > sem melhora: AP atual=0.8225, melhor=0.8309 (rodada 6)
[RTN] fl/srv > rodada 7/30 concluida em 46s; loss_treino=0.9885, F1_val=0.7571, AP_VOC_val=0.8225
[RTN] fl/srv > ===== rodada 8/30 =====
[RTN] rtn/treino > inicio da epoca 8/30; lotes=42
[RTN] rtn/treino > epoca 8/30, lote 25/42: loss=0.8661 (classification=0.4018, bbox_regression=0.4643), lr=1.81e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8326, LOSS_CLASSIFICATION=0.3992, LOSS_BBOX_REGRESSION=0.4334, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2550 MiB
[RTN] tracker > rodada 8 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5597 MiB, energia GPU=1457 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=38
[RTN] rtn/treino > epoca 8/30, lote 25/38: loss=1.0940 (classification=0.6327, bbox_regression=0.4613), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0549, LOSS_CLASSIFICATION=0.5925, LOSS_BBOX_REGRESSION=0.4624, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2591 MiB
[RTN] tracker > rodada 8 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2591 MiB, RAM pico=5569 MiB, energia GPU=1342 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=70
[RTN] rtn/treino > epoca 8/30, lote 25/70: loss=0.9471 (classification=0.4829, bbox_regression=0.4642), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/70: loss=1.2236 (classification=0.7683, bbox_regression=0.4553), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=1.0068, LOSS_CLASSIFICATION=0.5517, LOSS_BBOX_REGRESSION=0.4551, BOXES=5826.0000, lotes=70/70 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2635 MiB
[RTN] tracker > rodada 8 cliente 2: treino=11.2s (11.2s/epoca), VRAM pico=2635 MiB, RAM pico=5522 MiB, energia GPU=2428 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=66
[RTN] rtn/treino > epoca 8/30, lote 25/66: loss=0.7806 (classification=0.3848, bbox_regression=0.3958), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/66: loss=0.9430 (classification=0.5349, bbox_regression=0.4081), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.8545, LOSS_CLASSIFICATION=0.4522, LOSS_BBOX_REGRESSION=0.4022, BOXES=875.0000, lotes=66/66 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 8 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2522 MiB, RAM pico=5591 MiB, energia GPU=2096 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 8/30; lotes=62
[RTN] rtn/treino > epoca 8/30, lote 25/62: loss=5.7255 (classification=5.4188, bbox_regression=0.3066), lr=1.82e-03
[RTN] rtn/treino > epoca 8/30, lote 50/62: loss=0.7543 (classification=0.3651, bbox_regression=0.3892), lr=1.80e-03
[RTN] rtn/treino > fim da epoca 8/30: loss_medio=0.9139, LOSS_CLASSIFICATION=0.4891, LOSS_BBOX_REGRESSION=0.4248, BOXES=3213.0000, lotes=62/62 (nao finitos=0), lr=1.78e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2648 MiB
[RTN] tracker > rodada 8 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2648 MiB, RAM pico=5560 MiB, energia GPU=2066 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 8 servidor: agregacao=0.03s, RAM pico=5355 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=11.62 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=9, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 8: PRECISION=0.7543, RECALL=0.8627, F1=0.8049, AP_TESE=0.7926, AP_VOC=0.8684, AP50=0.4672, F1_IOU50=0.5854, THRESHOLD=0.5000, PREDICTIONS=350.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8255
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8309 -> 0.8684 na rodada 8; limiar escolhido=0.55
[RTN] fl/srv > rodada 8/30 concluida em 47s; loss_treino=0.9302, F1_val=0.8049, AP_VOC_val=0.8684
[RTN] fl/srv > ===== rodada 9/30 =====
[RTN] rtn/treino > inicio da epoca 9/30; lotes=42
[RTN] rtn/treino > epoca 9/30, lote 25/42: loss=0.7725 (classification=0.3696, bbox_regression=0.4029), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8062, LOSS_CLASSIFICATION=0.3904, LOSS_BBOX_REGRESSION=0.4159, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2545 MiB
[RTN] tracker > rodada 9 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2545 MiB, RAM pico=5610 MiB, energia GPU=1429 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=38
[RTN] rtn/treino > epoca 9/30, lote 25/38: loss=1.2310 (classification=0.7501, bbox_regression=0.4810), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9921, LOSS_CLASSIFICATION=0.5504, LOSS_BBOX_REGRESSION=0.4417, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2594 MiB
[RTN] tracker > rodada 9 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2594 MiB, RAM pico=5561 MiB, energia GPU=1327 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=70
[RTN] rtn/treino > epoca 9/30, lote 25/70: loss=0.8008 (classification=0.3631, bbox_regression=0.4376), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/70: loss=1.1282 (classification=0.6749, bbox_regression=0.4533), lr=1.74e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.9901, LOSS_CLASSIFICATION=0.5533, LOSS_BBOX_REGRESSION=0.4368, BOXES=5770.0000, lotes=70/70 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2638 MiB
[RTN] tracker > rodada 9 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2638 MiB, RAM pico=5561 MiB, energia GPU=2279 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=66
[RTN] rtn/treino > epoca 9/30, lote 25/66: loss=1.1131 (classification=0.6640, bbox_regression=0.4491), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/66: loss=0.9701 (classification=0.5288, bbox_regression=0.4413), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8545, LOSS_CLASSIFICATION=0.4777, LOSS_BBOX_REGRESSION=0.3768, BOXES=846.0000, lotes=66/66 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 9 cliente 3: treino=9.7s (9.6s/epoca), VRAM pico=2521 MiB, RAM pico=5496 MiB, energia GPU=2029 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 9/30; lotes=62
[RTN] rtn/treino > epoca 9/30, lote 25/62: loss=0.7899 (classification=0.3900, bbox_regression=0.3998), lr=1.76e-03
[RTN] rtn/treino > epoca 9/30, lote 50/62: loss=1.0569 (classification=0.6439, bbox_regression=0.4130), lr=1.73e-03
[RTN] rtn/treino > fim da epoca 9/30: loss_medio=0.8777, LOSS_CLASSIFICATION=0.4698, LOSS_BBOX_REGRESSION=0.4079, BOXES=3197.0000, lotes=62/62 (nao finitos=0), lr=1.72e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 9 cliente 4: treino=9.2s (9.2s/epoca), VRAM pico=2643 MiB, RAM pico=5504 MiB, energia GPU=2025 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 9 servidor: agregacao=0.03s, RAM pico=5379 MiB (+58; modelos em memoria=969 MiB), comunicacao acumulada=13.07 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=26, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=27, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 9: PRECISION=0.8350, RECALL=0.8105, F1=0.8226, AP_TESE=0.7485, AP_VOC=0.8567, AP50=0.5457, F1_IOU50=0.6600, THRESHOLD=0.5000, PREDICTIONS=297.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8226
[RTN] fl/ckpt > sem melhora: AP atual=0.8567, melhor=0.8684 (rodada 8)
[RTN] fl/srv > rodada 9/30 concluida em 44s; loss_treino=0.9053, F1_val=0.8226, AP_VOC_val=0.8567
[RTN] fl/srv > ===== rodada 10/30 =====
[RTN] rtn/treino > inicio da epoca 10/30; lotes=42
[RTN] rtn/treino > epoca 10/30, lote 25/42: loss=0.7627 (classification=0.3736, bbox_regression=0.3890), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8009, LOSS_CLASSIFICATION=0.3976, LOSS_BBOX_REGRESSION=0.4034, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2549 MiB
[RTN] tracker > rodada 10 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2549 MiB, RAM pico=5670 MiB, energia GPU=1418 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=38
[RTN] rtn/treino > epoca 10/30, lote 25/38: loss=1.0033 (classification=0.5740, bbox_regression=0.4292), lr=1.67e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.9745, LOSS_CLASSIFICATION=0.5501, LOSS_BBOX_REGRESSION=0.4243, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2590 MiB
[RTN] tracker > rodada 10 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2590 MiB, RAM pico=5609 MiB, energia GPU=1307 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=70
[RTN] rtn/treino > epoca 10/30, lote 25/70: loss=0.9094 (classification=0.4762, bbox_regression=0.4332), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/70: loss=0.8732 (classification=0.4861, bbox_regression=0.3871), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=1.0987, LOSS_CLASSIFICATION=0.6766, LOSS_BBOX_REGRESSION=0.4221, BOXES=5760.0000, lotes=70/70 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 10 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2636 MiB, RAM pico=5594 MiB, energia GPU=2350 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=66
[RTN] rtn/treino > epoca 10/30, lote 25/66: loss=0.7056 (classification=0.3211, bbox_regression=0.3845), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/66: loss=0.7333 (classification=0.3503, bbox_regression=0.3830), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8478, LOSS_CLASSIFICATION=0.4840, LOSS_BBOX_REGRESSION=0.3639, BOXES=854.0000, lotes=66/66 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2519 MiB
[RTN] tracker > rodada 10 cliente 3: treino=10.3s (10.3s/epoca), VRAM pico=2519 MiB, RAM pico=5567 MiB, energia GPU=2152 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 10/30; lotes=62
[RTN] rtn/treino > epoca 10/30, lote 25/62: loss=0.9553 (classification=0.5391, bbox_regression=0.4161), lr=1.69e-03
[RTN] rtn/treino > epoca 10/30, lote 50/62: loss=0.7918 (classification=0.4113, bbox_regression=0.3805), lr=1.66e-03
[RTN] rtn/treino > fim da epoca 10/30: loss_medio=0.8072, LOSS_CLASSIFICATION=0.4141, LOSS_BBOX_REGRESSION=0.3931, BOXES=3236.0000, lotes=62/62 (nao finitos=0), lr=1.64e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2653 MiB
[RTN] tracker > rodada 10 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2653 MiB, RAM pico=5590 MiB, energia GPU=2063 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 10 servidor: agregacao=0.04s, RAM pico=5394 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=14.52 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=35, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=46, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=13, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=11, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 10: PRECISION=0.7913, RECALL=0.8922, F1=0.8387, AP_TESE=0.8144, AP_VOC=0.8927, AP50=0.5700, F1_IOU50=0.6421, THRESHOLD=0.5000, PREDICTIONS=345.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8414
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8684 -> 0.8927 na rodada 10; limiar escolhido=0.55
[RTN] fl/srv > rodada 10/30 concluida em 47s; loss_treino=0.9122, F1_val=0.8387, AP_VOC_val=0.8927
[RTN] fl/srv > ===== rodada 11/30 =====
[RTN] rtn/treino > inicio da epoca 11/30; lotes=42
[RTN] rtn/treino > epoca 11/30, lote 25/42: loss=0.7529 (classification=0.3588, bbox_regression=0.3941), lr=1.59e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.7704, LOSS_CLASSIFICATION=0.3765, LOSS_BBOX_REGRESSION=0.3939, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 11 cliente 0: treino=6.9s (6.9s/epoca), VRAM pico=2547 MiB, RAM pico=5623 MiB, energia GPU=1472 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=38
[RTN] rtn/treino > epoca 11/30, lote 25/38: loss=1.0940 (classification=0.6879, bbox_regression=0.4061), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9655, LOSS_CLASSIFICATION=0.5517, LOSS_BBOX_REGRESSION=0.4138, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2589 MiB
[RTN] tracker > rodada 11 cliente 1: treino=6.2s (6.1s/epoca), VRAM pico=2589 MiB, RAM pico=5597 MiB, energia GPU=1338 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=70
[RTN] rtn/treino > epoca 11/30, lote 25/70: loss=0.7738 (classification=0.3699, bbox_regression=0.4039), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/70: loss=0.9611 (classification=0.5401, bbox_regression=0.4211), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.9191, LOSS_CLASSIFICATION=0.5015, LOSS_BBOX_REGRESSION=0.4176, BOXES=5823.0000, lotes=70/70 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2637 MiB
[RTN] tracker > rodada 11 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2637 MiB, RAM pico=5525 MiB, energia GPU=2281 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=66
[RTN] rtn/treino > epoca 11/30, lote 25/66: loss=0.6145 (classification=0.2575, bbox_regression=0.3570), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/66: loss=0.8805 (classification=0.4843, bbox_regression=0.3962), lr=1.58e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=1.0197, LOSS_CLASSIFICATION=0.6717, LOSS_BBOX_REGRESSION=0.3479, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2521 MiB
[RTN] tracker > rodada 11 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2521 MiB, RAM pico=5556 MiB, energia GPU=2135 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 11/30; lotes=62
[RTN] rtn/treino > epoca 11/30, lote 25/62: loss=0.7240 (classification=0.3310, bbox_regression=0.3930), lr=1.61e-03
[RTN] rtn/treino > epoca 11/30, lote 50/62: loss=3.1288 (classification=2.8370, bbox_regression=0.2917), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 11/30: loss_medio=0.8699, LOSS_CLASSIFICATION=0.4914, LOSS_BBOX_REGRESSION=0.3786, BOXES=3249.0000, lotes=62/62 (nao finitos=0), lr=1.55e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2640 MiB
[RTN] tracker > rodada 11 cliente 4: treino=9.4s (9.3s/epoca), VRAM pico=2640 MiB, RAM pico=5548 MiB, energia GPU=2040 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 11 servidor: agregacao=0.05s, RAM pico=5411 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=15.97 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=42, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=13, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 11: PRECISION=0.7879, RECALL=0.8497, F1=0.8176, AP_TESE=0.7786, AP_VOC=0.8744, AP50=0.5465, F1_IOU50=0.6447, THRESHOLD=0.5000, PREDICTIONS=330.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8251
[RTN] fl/ckpt > sem melhora: AP atual=0.8744, melhor=0.8927 (rodada 10)
[RTN] fl/srv > rodada 11/30 concluida em 46s; loss_treino=0.9159, F1_val=0.8176, AP_VOC_val=0.8744
[RTN] fl/srv > ===== rodada 12/30 =====
[RTN] rtn/treino > inicio da epoca 12/30; lotes=42
[RTN] rtn/treino > epoca 12/30, lote 25/42: loss=0.8765 (classification=0.4752, bbox_regression=0.4012), lr=1.50e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7633, LOSS_CLASSIFICATION=0.3752, LOSS_BBOX_REGRESSION=0.3880, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2550 MiB
[RTN] tracker > rodada 12 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5606 MiB, energia GPU=1457 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=38
[RTN] rtn/treino > epoca 12/30, lote 25/38: loss=0.9259 (classification=0.5150, bbox_regression=0.4109), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9558, LOSS_CLASSIFICATION=0.5489, LOSS_BBOX_REGRESSION=0.4068, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2589 MiB
[RTN] tracker > rodada 12 cliente 1: treino=6.4s (6.4s/epoca), VRAM pico=2589 MiB, RAM pico=5533 MiB, energia GPU=1378 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=70
[RTN] rtn/treino > epoca 12/30, lote 25/70: loss=0.9950 (classification=0.5668, bbox_regression=0.4282), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/70: loss=1.0322 (classification=0.5963, bbox_regression=0.4358), lr=1.49e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.9277, LOSS_CLASSIFICATION=0.5166, LOSS_BBOX_REGRESSION=0.4111, BOXES=5774.0000, lotes=70/70 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2638 MiB
[RTN] tracker > rodada 12 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2638 MiB, RAM pico=5603 MiB, energia GPU=2195 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=66
[RTN] rtn/treino > epoca 12/30, lote 25/66: loss=0.7195 (classification=0.3478, bbox_regression=0.3717), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/66: loss=0.6288 (classification=0.3025, bbox_regression=0.3264), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.7528, LOSS_CLASSIFICATION=0.4161, LOSS_BBOX_REGRESSION=0.3367, BOXES=824.0000, lotes=66/66 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2525 MiB
[RTN] tracker > rodada 12 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2525 MiB, RAM pico=5567 MiB, energia GPU=2151 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 12/30; lotes=62
[RTN] rtn/treino > epoca 12/30, lote 25/62: loss=0.9481 (classification=0.5419, bbox_regression=0.4062), lr=1.52e-03
[RTN] rtn/treino > epoca 12/30, lote 50/62: loss=1.4096 (classification=1.1323, bbox_regression=0.2773), lr=1.48e-03
[RTN] rtn/treino > fim da epoca 12/30: loss_medio=0.8406, LOSS_CLASSIFICATION=0.4581, LOSS_BBOX_REGRESSION=0.3825, BOXES=3191.0000, lotes=62/62 (nao finitos=0), lr=1.46e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2648 MiB
[RTN] tracker > rodada 12 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2648 MiB, RAM pico=5568 MiB, energia GPU=2038 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 12 servidor: agregacao=0.05s, RAM pico=5412 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=17.42 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=48, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=52, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=22, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=29, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=5, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=13, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 12: PRECISION=0.7541, RECALL=0.9020, F1=0.8214, AP_TESE=0.8305, AP_VOC=0.8941, AP50=0.6140, F1_IOU50=0.6518, THRESHOLD=0.5000, PREDICTIONS=366.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8362
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8927 -> 0.8941 na rodada 12; limiar escolhido=0.55
[RTN] fl/srv > rodada 12/30 concluida em 46s; loss_treino=0.8457, F1_val=0.8214, AP_VOC_val=0.8941
[RTN] fl/srv > ===== rodada 13/30 =====
[RTN] rtn/treino > inicio da epoca 13/30; lotes=42
[RTN] rtn/treino > epoca 13/30, lote 25/42: loss=0.9082 (classification=0.5121, bbox_regression=0.3961), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7553, LOSS_CLASSIFICATION=0.3736, LOSS_BBOX_REGRESSION=0.3817, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2545 MiB
[RTN] tracker > rodada 13 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2545 MiB, RAM pico=5564 MiB, energia GPU=1414 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=38
[RTN] rtn/treino > epoca 13/30, lote 25/38: loss=0.8043 (classification=0.4189, bbox_regression=0.3854), lr=1.40e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9208, LOSS_CLASSIFICATION=0.5257, LOSS_BBOX_REGRESSION=0.3951, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2593 MiB
[RTN] tracker > rodada 13 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2593 MiB, RAM pico=5559 MiB, energia GPU=1281 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=70
[RTN] rtn/treino > epoca 13/30, lote 25/70: loss=0.7620 (classification=0.3738, bbox_regression=0.3882), lr=1.43e-03
[RTN] rtn/treino > epoca 13/30, lote 50/70: loss=0.8364 (classification=0.4345, bbox_regression=0.4019), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.9097, LOSS_CLASSIFICATION=0.5080, LOSS_BBOX_REGRESSION=0.4017, BOXES=5777.0000, lotes=70/70 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2633 MiB
[RTN] tracker > rodada 13 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2633 MiB, RAM pico=5506 MiB, energia GPU=2252 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=66
[RTN] rtn/treino > epoca 13/30, lote 25/66: loss=0.6309 (classification=0.2978, bbox_regression=0.3331), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/66: loss=0.6858 (classification=0.3330, bbox_regression=0.3527), lr=1.39e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.7368, LOSS_CLASSIFICATION=0.3978, LOSS_BBOX_REGRESSION=0.3391, BOXES=832.0000, lotes=66/66 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 13 cliente 3: treino=10.0s (10.0s/epoca), VRAM pico=2521 MiB, RAM pico=5564 MiB, energia GPU=2185 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 13/30; lotes=62
[RTN] rtn/treino > epoca 13/30, lote 25/62: loss=0.7622 (classification=0.3979, bbox_regression=0.3643), lr=1.42e-03
[RTN] rtn/treino > epoca 13/30, lote 50/62: loss=0.6375 (classification=0.2917, bbox_regression=0.3458), lr=1.38e-03
[RTN] rtn/treino > fim da epoca 13/30: loss_medio=0.8262, LOSS_CLASSIFICATION=0.4499, LOSS_BBOX_REGRESSION=0.3763, BOXES=3212.0000, lotes=62/62 (nao finitos=0), lr=1.36e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2649 MiB
[RTN] tracker > rodada 13 cliente 4: treino=9.5s (9.4s/epoca), VRAM pico=2649 MiB, RAM pico=5519 MiB, energia GPU=2047 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 13 servidor: agregacao=0.04s, RAM pico=5412 MiB (+35; modelos em memoria=969 MiB), comunicacao acumulada=18.88 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=46, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=4, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 13: PRECISION=0.7657, RECALL=0.8758, F1=0.8171, AP_TESE=0.8062, AP_VOC=0.8872, AP50=0.5888, F1_IOU50=0.6616, THRESHOLD=0.5000, PREDICTIONS=350.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8328
[RTN] fl/ckpt > sem melhora: AP atual=0.8872, melhor=0.8941 (rodada 12)
[RTN] fl/srv > rodada 13/30 concluida em 46s; loss_treino=0.8282, F1_val=0.8171, AP_VOC_val=0.8872
[RTN] fl/srv > ===== rodada 14/30 =====
[RTN] rtn/treino > inicio da epoca 14/30; lotes=42
[RTN] rtn/treino > epoca 14/30, lote 25/42: loss=0.6790 (classification=0.3128, bbox_regression=0.3662), lr=1.30e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7475, LOSS_CLASSIFICATION=0.3691, LOSS_BBOX_REGRESSION=0.3783, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2551 MiB
[RTN] tracker > rodada 14 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2551 MiB, RAM pico=5564 MiB, energia GPU=1444 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=38
[RTN] rtn/treino > epoca 14/30, lote 25/38: loss=0.8014 (classification=0.4209, bbox_regression=0.3805), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.9169, LOSS_CLASSIFICATION=0.5246, LOSS_BBOX_REGRESSION=0.3923, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2590 MiB
[RTN] tracker > rodada 14 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5523 MiB, energia GPU=1329 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=70
[RTN] rtn/treino > epoca 14/30, lote 25/70: loss=0.8313 (classification=0.4289, bbox_regression=0.4024), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/70: loss=1.2416 (classification=0.8266, bbox_regression=0.4150), lr=1.29e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8863, LOSS_CLASSIFICATION=0.4850, LOSS_BBOX_REGRESSION=0.4013, BOXES=5767.0000, lotes=70/70 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2633 MiB
[RTN] tracker > rodada 14 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2633 MiB, RAM pico=5613 MiB, energia GPU=2186 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=66
[RTN] rtn/treino > epoca 14/30, lote 25/66: loss=0.7894 (classification=0.3946, bbox_regression=0.3947), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/66: loss=0.5416 (classification=0.2345, bbox_regression=0.3072), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.8087, LOSS_CLASSIFICATION=0.4654, LOSS_BBOX_REGRESSION=0.3433, BOXES=864.0000, lotes=66/66 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2526 MiB
[RTN] tracker > rodada 14 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2526 MiB, RAM pico=5553 MiB, energia GPU=2155 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 14/30; lotes=62
[RTN] rtn/treino > epoca 14/30, lote 25/62: loss=0.7991 (classification=0.4059, bbox_regression=0.3932), lr=1.32e-03
[RTN] rtn/treino > epoca 14/30, lote 50/62: loss=0.8986 (classification=0.4764, bbox_regression=0.4221), lr=1.28e-03
[RTN] rtn/treino > fim da epoca 14/30: loss_medio=0.7469, LOSS_CLASSIFICATION=0.3767, LOSS_BBOX_REGRESSION=0.3702, BOXES=3249.0000, lotes=62/62 (nao finitos=0), lr=1.26e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2649 MiB
[RTN] tracker > rodada 14 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2649 MiB, RAM pico=5566 MiB, energia GPU=2079 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 14 servidor: agregacao=0.04s, RAM pico=5419 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=20.33 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=46, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=52, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=13, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 14: PRECISION=0.7367, RECALL=0.9052, F1=0.8123, AP_TESE=0.8220, AP_VOC=0.8956, AP50=0.6393, F1_IOU50=0.6745, THRESHOLD=0.5000, PREDICTIONS=376.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8328
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8941 -> 0.8956 na rodada 14; limiar escolhido=0.60
[RTN] fl/srv > rodada 14/30 concluida em 47s; loss_treino=0.8200, F1_val=0.8123, AP_VOC_val=0.8956
[RTN] fl/srv > ===== rodada 15/30 =====
[RTN] rtn/treino > inicio da epoca 15/30; lotes=42
[RTN] rtn/treino > epoca 15/30, lote 25/42: loss=0.6893 (classification=0.3153, bbox_regression=0.3741), lr=1.19e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7333, LOSS_CLASSIFICATION=0.3564, LOSS_BBOX_REGRESSION=0.3768, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2548 MiB
[RTN] tracker > rodada 15 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2548 MiB, RAM pico=5625 MiB, energia GPU=1450 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=38
[RTN] rtn/treino > epoca 15/30, lote 25/38: loss=0.7585 (classification=0.4021, bbox_regression=0.3563), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.9022, LOSS_CLASSIFICATION=0.5149, LOSS_BBOX_REGRESSION=0.3874, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=453 MiB, pico=2593 MiB
[RTN] tracker > rodada 15 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2593 MiB, RAM pico=5584 MiB, energia GPU=1317 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=70
[RTN] rtn/treino > epoca 15/30, lote 25/70: loss=0.7125 (classification=0.3615, bbox_regression=0.3510), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/70: loss=0.9141 (classification=0.5159, bbox_regression=0.3982), lr=1.18e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8781, LOSS_CLASSIFICATION=0.4807, LOSS_BBOX_REGRESSION=0.3975, BOXES=5742.0000, lotes=70/70 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2637 MiB
[RTN] tracker > rodada 15 cliente 2: treino=10.5s (10.5s/epoca), VRAM pico=2637 MiB, RAM pico=5599 MiB, energia GPU=2195 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=66
[RTN] rtn/treino > epoca 15/30, lote 25/66: loss=0.5420 (classification=0.1953, bbox_regression=0.3467), lr=1.22e-03
[RTN] rtn/treino > epoca 15/30, lote 50/66: loss=0.7944 (classification=0.4392, bbox_regression=0.3551), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.7233, LOSS_CLASSIFICATION=0.3941, LOSS_BBOX_REGRESSION=0.3292, BOXES=826.0000, lotes=66/66 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2529 MiB
[RTN] tracker > rodada 15 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2529 MiB, RAM pico=5581 MiB, energia GPU=2170 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 15/30; lotes=62
[RTN] rtn/treino > epoca 15/30, lote 25/62: loss=0.7573 (classification=0.3910, bbox_regression=0.3664), lr=1.21e-03
[RTN] rtn/treino > epoca 15/30, lote 50/62: loss=0.7469 (classification=0.3733, bbox_regression=0.3736), lr=1.17e-03
[RTN] rtn/treino > fim da epoca 15/30: loss_medio=0.8275, LOSS_CLASSIFICATION=0.4602, LOSS_BBOX_REGRESSION=0.3673, BOXES=3225.0000, lotes=62/62 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2650 MiB
[RTN] tracker > rodada 15 cliente 4: treino=9.1s (9.1s/epoca), VRAM pico=2650 MiB, RAM pico=5553 MiB, energia GPU=2018 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 15 servidor: agregacao=0.03s, RAM pico=5437 MiB (+12; modelos em memoria=969 MiB), comunicacao acumulada=21.78 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=55, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=58, acertos(IoU 0.1)=35
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=23, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=26
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 15: PRECISION=0.7507, RECALL=0.9150, F1=0.8247, AP_TESE=0.8364, AP_VOC=0.8986, AP50=0.6308, F1_IOU50=0.6834, THRESHOLD=0.5000, PREDICTIONS=373.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8469
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8956 -> 0.8986 na rodada 15; limiar escolhido=0.55
[RTN] fl/srv > rodada 15/30 concluida em 45s; loss_treino=0.8115, F1_val=0.8247, AP_VOC_val=0.8986
[RTN] fl/srv > ===== rodada 16/30 =====
[RTN] rtn/treino > inicio da epoca 16/30; lotes=42
[RTN] rtn/treino > epoca 16/30, lote 25/42: loss=0.6705 (classification=0.3240, bbox_regression=0.3465), lr=1.08e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7271, LOSS_CLASSIFICATION=0.3552, LOSS_BBOX_REGRESSION=0.3719, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2545 MiB
[RTN] tracker > rodada 16 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2545 MiB, RAM pico=5541 MiB, energia GPU=1449 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=38
[RTN] rtn/treino > epoca 16/30, lote 25/38: loss=0.7745 (classification=0.4329, bbox_regression=0.3416), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.9011, LOSS_CLASSIFICATION=0.5197, LOSS_BBOX_REGRESSION=0.3814, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2586 MiB
[RTN] tracker > rodada 16 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2586 MiB, RAM pico=5558 MiB, energia GPU=1306 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=70
[RTN] rtn/treino > epoca 16/30, lote 25/70: loss=0.8240 (classification=0.4472, bbox_regression=0.3768), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/70: loss=0.8325 (classification=0.4236, bbox_regression=0.4088), lr=1.07e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.8796, LOSS_CLASSIFICATION=0.4937, LOSS_BBOX_REGRESSION=0.3858, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2635 MiB
[RTN] tracker > rodada 16 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2635 MiB, RAM pico=5598 MiB, energia GPU=2257 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=66
[RTN] rtn/treino > epoca 16/30, lote 25/66: loss=0.9427 (classification=0.4891, bbox_regression=0.4536), lr=1.11e-03
[RTN] rtn/treino > epoca 16/30, lote 50/66: loss=0.6190 (classification=0.2960, bbox_regression=0.3229), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7161, LOSS_CLASSIFICATION=0.3766, LOSS_BBOX_REGRESSION=0.3395, BOXES=869.0000, lotes=66/66 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 16 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2521 MiB, RAM pico=5597 MiB, energia GPU=2155 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 16/30; lotes=62
[RTN] rtn/treino > epoca 16/30, lote 25/62: loss=0.6919 (classification=0.3536, bbox_regression=0.3383), lr=1.10e-03
[RTN] rtn/treino > epoca 16/30, lote 50/62: loss=0.7430 (classification=0.3410, bbox_regression=0.4019), lr=1.06e-03
[RTN] rtn/treino > fim da epoca 16/30: loss_medio=0.7121, LOSS_CLASSIFICATION=0.3593, LOSS_BBOX_REGRESSION=0.3529, BOXES=3242.0000, lotes=62/62 (nao finitos=0), lr=1.04e-03
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 16 cliente 4: treino=9.7s (9.7s/epoca), VRAM pico=2642 MiB, RAM pico=5630 MiB, energia GPU=2118 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 16 servidor: agregacao=0.04s, RAM pico=5437 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=23.23 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=53, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 16: PRECISION=0.7709, RECALL=0.9020, F1=0.8313, AP_TESE=0.8280, AP_VOC=0.8988, AP50=0.6428, F1_IOU50=0.6928, THRESHOLD=0.5000, PREDICTIONS=358.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8463
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8986 -> 0.8988 na rodada 16; limiar escolhido=0.55
[RTN] fl/srv > rodada 16/30 concluida em 46s; loss_treino=0.7833, F1_val=0.8313, AP_VOC_val=0.8988
[RTN] fl/srv > ===== rodada 17/30 =====
[RTN] rtn/treino > inicio da epoca 17/30; lotes=42
[RTN] rtn/treino > epoca 17/30, lote 25/42: loss=0.6891 (classification=0.3248, bbox_regression=0.3643), lr=9.70e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.7266, LOSS_CLASSIFICATION=0.3554, LOSS_BBOX_REGRESSION=0.3712, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 17 cliente 0: treino=6.8s (6.8s/epoca), VRAM pico=2549 MiB, RAM pico=5637 MiB, energia GPU=1465 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=38
[RTN] rtn/treino > epoca 17/30, lote 25/38: loss=0.8156 (classification=0.4503, bbox_regression=0.3653), lr=9.63e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8834, LOSS_CLASSIFICATION=0.5056, LOSS_BBOX_REGRESSION=0.3778, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2590 MiB
[RTN] tracker > rodada 17 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2590 MiB, RAM pico=5616 MiB, energia GPU=1302 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=70
[RTN] rtn/treino > epoca 17/30, lote 25/70: loss=0.8377 (classification=0.4314, bbox_regression=0.4063), lr=9.96e-04
[RTN] rtn/treino > epoca 17/30, lote 50/70: loss=0.9749 (classification=0.6298, bbox_regression=0.3451), lr=9.57e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.8840, LOSS_CLASSIFICATION=0.4957, LOSS_BBOX_REGRESSION=0.3883, BOXES=5757.0000, lotes=70/70 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2637 MiB
[RTN] tracker > rodada 17 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2637 MiB, RAM pico=5611 MiB, energia GPU=2313 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=66
[RTN] rtn/treino > epoca 17/30, lote 25/66: loss=0.6020 (classification=0.2844, bbox_regression=0.3177), lr=9.94e-04
[RTN] rtn/treino > epoca 17/30, lote 50/66: loss=0.7365 (classification=0.3679, bbox_regression=0.3686), lr=9.52e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.6953, LOSS_CLASSIFICATION=0.3781, LOSS_BBOX_REGRESSION=0.3172, BOXES=828.0000, lotes=66/66 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2526 MiB
[RTN] tracker > rodada 17 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2526 MiB, RAM pico=5589 MiB, energia GPU=2174 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 17/30; lotes=62
[RTN] rtn/treino > epoca 17/30, lote 25/62: loss=0.6842 (classification=0.3205, bbox_regression=0.3637), lr=9.91e-04
[RTN] rtn/treino > epoca 17/30, lote 50/62: loss=0.6842 (classification=0.3224, bbox_regression=0.3619), lr=9.46e-04
[RTN] rtn/treino > fim da epoca 17/30: loss_medio=0.9210, LOSS_CLASSIFICATION=0.5643, LOSS_BBOX_REGRESSION=0.3567, BOXES=3235.0000, lotes=62/62 (nao finitos=0), lr=9.25e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2641 MiB
[RTN] tracker > rodada 17 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2641 MiB, RAM pico=5544 MiB, energia GPU=2052 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 17 servidor: agregacao=0.04s, RAM pico=5449 MiB (+7; modelos em memoria=969 MiB), comunicacao acumulada=24.68 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=41, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 17: PRECISION=0.7762, RECALL=0.8954, F1=0.8316, AP_TESE=0.8305, AP_VOC=0.8984, AP50=0.6522, F1_IOU50=0.7011, THRESHOLD=0.5000, PREDICTIONS=353.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8458
[RTN] fl/ckpt > sem melhora: AP atual=0.8984, melhor=0.8988 (rodada 16)
[RTN] fl/srv > rodada 17/30 concluida em 46s; loss_treino=0.8236, F1_val=0.8316, AP_VOC_val=0.8984
[RTN] fl/srv > ===== rodada 18/30 =====
[RTN] rtn/treino > inicio da epoca 18/30; lotes=42
[RTN] rtn/treino > epoca 18/30, lote 25/42: loss=0.6687 (classification=0.3230, bbox_regression=0.3457), lr=8.58e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7198, LOSS_CLASSIFICATION=0.3503, LOSS_BBOX_REGRESSION=0.3695, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2549 MiB
[RTN] tracker > rodada 18 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5584 MiB, energia GPU=1442 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=38
[RTN] rtn/treino > epoca 18/30, lote 25/38: loss=1.1430 (classification=0.7555, bbox_regression=0.3875), lr=8.51e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8911, LOSS_CLASSIFICATION=0.5161, LOSS_BBOX_REGRESSION=0.3751, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 18 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5538 MiB, energia GPU=1225 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=70
[RTN] rtn/treino > epoca 18/30, lote 25/70: loss=0.8664 (classification=0.4622, bbox_regression=0.4042), lr=8.85e-04
[RTN] rtn/treino > epoca 18/30, lote 50/70: loss=0.7885 (classification=0.4167, bbox_regression=0.3718), lr=8.45e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.8476, LOSS_CLASSIFICATION=0.4585, LOSS_BBOX_REGRESSION=0.3891, BOXES=5799.0000, lotes=70/70 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2638 MiB
[RTN] tracker > rodada 18 cliente 2: treino=10.4s (10.4s/epoca), VRAM pico=2638 MiB, RAM pico=5576 MiB, energia GPU=2299 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=66
[RTN] rtn/treino > epoca 18/30, lote 25/66: loss=0.5479 (classification=0.2206, bbox_regression=0.3273), lr=8.82e-04
[RTN] rtn/treino > epoca 18/30, lote 50/66: loss=0.6575 (classification=0.2938, bbox_regression=0.3637), lr=8.40e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7289, LOSS_CLASSIFICATION=0.3977, LOSS_BBOX_REGRESSION=0.3312, BOXES=837.0000, lotes=66/66 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2524 MiB
[RTN] tracker > rodada 18 cliente 3: treino=9.4s (9.3s/epoca), VRAM pico=2524 MiB, RAM pico=5636 MiB, energia GPU=2067 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 18/30; lotes=62
[RTN] rtn/treino > epoca 18/30, lote 25/62: loss=2.2437 (classification=2.0065, bbox_regression=0.2372), lr=8.80e-04
[RTN] rtn/treino > epoca 18/30, lote 50/62: loss=0.6798 (classification=0.3270, bbox_regression=0.3528), lr=8.35e-04
[RTN] rtn/treino > fim da epoca 18/30: loss_medio=0.7811, LOSS_CLASSIFICATION=0.4248, LOSS_BBOX_REGRESSION=0.3563, BOXES=3216.0000, lotes=62/62 (nao finitos=0), lr=8.14e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2642 MiB
[RTN] tracker > rodada 18 cliente 4: treino=9.1s (9.0s/epoca), VRAM pico=2642 MiB, RAM pico=5591 MiB, energia GPU=2003 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 18 servidor: agregacao=0.04s, RAM pico=5450 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=26.14 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=40, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=35
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=3, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 18: PRECISION=0.7818, RECALL=0.9248, F1=0.8473, AP_TESE=0.8649, AP_VOC=0.9148, AP50=0.6635, F1_IOU50=0.7036, THRESHOLD=0.5000, PREDICTIONS=362.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8531
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.8988 -> 0.9148 na rodada 18; limiar escolhido=0.55
[RTN] fl/srv > rodada 18/30 concluida em 44s; loss_treino=0.7912, F1_val=0.8473, AP_VOC_val=0.9148
[RTN] fl/srv > ===== rodada 19/30 =====
[RTN] rtn/treino > inicio da epoca 19/30; lotes=42
[RTN] rtn/treino > epoca 19/30, lote 25/42: loss=0.6345 (classification=0.3025, bbox_regression=0.3320), lr=7.48e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7276, LOSS_CLASSIFICATION=0.3584, LOSS_BBOX_REGRESSION=0.3692, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 19 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2546 MiB, RAM pico=5582 MiB, energia GPU=1419 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=38
[RTN] rtn/treino > epoca 19/30, lote 25/38: loss=0.8614 (classification=0.4999, bbox_regression=0.3615), lr=7.42e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8846, LOSS_CLASSIFICATION=0.5100, LOSS_BBOX_REGRESSION=0.3747, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2590 MiB
[RTN] tracker > rodada 19 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2590 MiB, RAM pico=5572 MiB, energia GPU=1215 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=70
[RTN] rtn/treino > epoca 19/30, lote 25/70: loss=0.7027 (classification=0.3475, bbox_regression=0.3553), lr=7.74e-04
[RTN] rtn/treino > epoca 19/30, lote 50/70: loss=0.8794 (classification=0.4765, bbox_regression=0.4030), lr=7.36e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.8441, LOSS_CLASSIFICATION=0.4621, LOSS_BBOX_REGRESSION=0.3820, BOXES=5777.0000, lotes=70/70 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2635 MiB
[RTN] tracker > rodada 19 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2635 MiB, RAM pico=5570 MiB, energia GPU=2315 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=66
[RTN] rtn/treino > epoca 19/30, lote 25/66: loss=0.9458 (classification=0.6778, bbox_regression=0.2680), lr=7.72e-04
[RTN] rtn/treino > epoca 19/30, lote 50/66: loss=0.6028 (classification=0.3768, bbox_regression=0.2260), lr=7.31e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7591, LOSS_CLASSIFICATION=0.4332, LOSS_BBOX_REGRESSION=0.3259, BOXES=830.0000, lotes=66/66 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2520 MiB
[RTN] tracker > rodada 19 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2520 MiB, RAM pico=5485 MiB, energia GPU=2132 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 19/30; lotes=62
[RTN] rtn/treino > epoca 19/30, lote 25/62: loss=0.7963 (classification=0.4121, bbox_regression=0.3842), lr=7.69e-04
[RTN] rtn/treino > epoca 19/30, lote 50/62: loss=0.5961 (classification=0.2713, bbox_regression=0.3248), lr=7.26e-04
[RTN] rtn/treino > fim da epoca 19/30: loss_medio=0.7043, LOSS_CLASSIFICATION=0.3458, LOSS_BBOX_REGRESSION=0.3585, BOXES=3231.0000, lotes=62/62 (nao finitos=0), lr=7.05e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2646 MiB
[RTN] tracker > rodada 19 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2646 MiB, RAM pico=5538 MiB, energia GPU=2073 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 19 servidor: agregacao=0.04s, RAM pico=5456 MiB (+51; modelos em memoria=969 MiB), comunicacao acumulada=27.59 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=33, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=48, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 19: PRECISION=0.8041, RECALL=0.8987, F1=0.8488, AP_TESE=0.8435, AP_VOC=0.9131, AP50=0.6680, F1_IOU50=0.7099, THRESHOLD=0.5000, PREDICTIONS=342.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8507
[RTN] fl/ckpt > sem melhora: AP atual=0.9131, melhor=0.9148 (rodada 18)
[RTN] fl/srv > rodada 19/30 concluida em 46s; loss_treino=0.7807, F1_val=0.8488, AP_VOC_val=0.9131
[RTN] fl/srv > ===== rodada 20/30 =====
[RTN] rtn/treino > inicio da epoca 20/30; lotes=42
[RTN] rtn/treino > epoca 20/30, lote 25/42: loss=0.6931 (classification=0.3275, bbox_regression=0.3656), lr=6.42e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.7194, LOSS_CLASSIFICATION=0.3516, LOSS_BBOX_REGRESSION=0.3678, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2548 MiB
[RTN] tracker > rodada 20 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2548 MiB, RAM pico=5638 MiB, energia GPU=1379 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=38
[RTN] rtn/treino > epoca 20/30, lote 25/38: loss=0.9365 (classification=0.5321, bbox_regression=0.4044), lr=6.35e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8479, LOSS_CLASSIFICATION=0.4771, LOSS_BBOX_REGRESSION=0.3707, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2588 MiB
[RTN] tracker > rodada 20 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2588 MiB, RAM pico=5601 MiB, energia GPU=1239 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=70
[RTN] rtn/treino > epoca 20/30, lote 25/70: loss=0.7889 (classification=0.4101, bbox_regression=0.3788), lr=6.67e-04
[RTN] rtn/treino > epoca 20/30, lote 50/70: loss=0.6766 (classification=0.3331, bbox_regression=0.3436), lr=6.29e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.8576, LOSS_CLASSIFICATION=0.4726, LOSS_BBOX_REGRESSION=0.3850, BOXES=5776.0000, lotes=70/70 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2633 MiB
[RTN] tracker > rodada 20 cliente 2: treino=10.6s (10.6s/epoca), VRAM pico=2633 MiB, RAM pico=5558 MiB, energia GPU=2317 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=66
[RTN] rtn/treino > epoca 20/30, lote 25/66: loss=0.4834 (classification=0.2034, bbox_regression=0.2800), lr=6.65e-04
[RTN] rtn/treino > epoca 20/30, lote 50/66: loss=0.7138 (classification=0.3947, bbox_regression=0.3191), lr=6.25e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.6364, LOSS_CLASSIFICATION=0.3132, LOSS_BBOX_REGRESSION=0.3232, BOXES=822.0000, lotes=66/66 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2522 MiB
[RTN] tracker > rodada 20 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2522 MiB, RAM pico=5559 MiB, energia GPU=2104 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 20/30; lotes=62
[RTN] rtn/treino > epoca 20/30, lote 25/62: loss=0.8666 (classification=0.4950, bbox_regression=0.3716), lr=6.62e-04
[RTN] rtn/treino > epoca 20/30, lote 50/62: loss=0.7708 (classification=0.3935, bbox_regression=0.3773), lr=6.20e-04
[RTN] rtn/treino > fim da epoca 20/30: loss_medio=0.6793, LOSS_CLASSIFICATION=0.3273, LOSS_BBOX_REGRESSION=0.3520, BOXES=3242.0000, lotes=62/62 (nao finitos=0), lr=6.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2643 MiB
[RTN] tracker > rodada 20 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2643 MiB, RAM pico=5604 MiB, energia GPU=2079 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 20 servidor: agregacao=0.05s, RAM pico=5461 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=29.04 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=53, acertos(IoU 0.1)=35
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 20: PRECISION=0.7927, RECALL=0.9248, F1=0.8537, AP_TESE=0.8617, AP_VOC=0.9204, AP50=0.6576, F1_IOU50=0.7149, THRESHOLD=0.5000, PREDICTIONS=357.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5000, F1_BEST_THRESHOLD=0.8537
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9148 -> 0.9204 na rodada 20; limiar escolhido=0.50
[RTN] fl/srv > rodada 20/30 concluida em 46s; loss_treino=0.7431, F1_val=0.8537, AP_VOC_val=0.9204
[RTN] fl/srv > ===== rodada 21/30 =====
[RTN] rtn/treino > inicio da epoca 21/30; lotes=42
[RTN] rtn/treino > epoca 21/30, lote 25/42: loss=0.6543 (classification=0.3085, bbox_regression=0.3459), lr=5.40e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7123, LOSS_CLASSIFICATION=0.3468, LOSS_BBOX_REGRESSION=0.3655, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2550 MiB
[RTN] tracker > rodada 21 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2550 MiB, RAM pico=5600 MiB, energia GPU=1412 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=38
[RTN] rtn/treino > epoca 21/30, lote 25/38: loss=0.7689 (classification=0.4098, bbox_regression=0.3592), lr=5.33e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8569, LOSS_CLASSIFICATION=0.4868, LOSS_BBOX_REGRESSION=0.3700, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 21 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2589 MiB, RAM pico=5576 MiB, energia GPU=1250 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=70
[RTN] rtn/treino > epoca 21/30, lote 25/70: loss=0.9362 (classification=0.5474, bbox_regression=0.3888), lr=5.63e-04
[RTN] rtn/treino > epoca 21/30, lote 50/70: loss=1.2279 (classification=0.8082, bbox_regression=0.4197), lr=5.28e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.8575, LOSS_CLASSIFICATION=0.4783, LOSS_BBOX_REGRESSION=0.3792, BOXES=5717.0000, lotes=70/70 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2636 MiB
[RTN] tracker > rodada 21 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2636 MiB, RAM pico=5515 MiB, energia GPU=2352 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=66
[RTN] rtn/treino > epoca 21/30, lote 25/66: loss=0.6634 (classification=0.3271, bbox_regression=0.3363), lr=5.61e-04
[RTN] rtn/treino > epoca 21/30, lote 50/66: loss=0.5454 (classification=0.3135, bbox_regression=0.2320), lr=5.24e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.6776, LOSS_CLASSIFICATION=0.3563, LOSS_BBOX_REGRESSION=0.3213, BOXES=813.0000, lotes=66/66 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2519 MiB
[RTN] tracker > rodada 21 cliente 3: treino=9.5s (9.5s/epoca), VRAM pico=2519 MiB, RAM pico=5538 MiB, energia GPU=2084 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 21/30; lotes=62
[RTN] rtn/treino > epoca 21/30, lote 25/62: loss=0.6385 (classification=0.2803, bbox_regression=0.3582), lr=5.59e-04
[RTN] rtn/treino > epoca 21/30, lote 50/62: loss=0.7699 (classification=0.4142, bbox_regression=0.3557), lr=5.19e-04
[RTN] rtn/treino > fim da epoca 21/30: loss_medio=0.7592, LOSS_CLASSIFICATION=0.4107, LOSS_BBOX_REGRESSION=0.3485, BOXES=3220.0000, lotes=62/62 (nao finitos=0), lr=5.00e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2647 MiB
[RTN] tracker > rodada 21 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2647 MiB, RAM pico=5559 MiB, energia GPU=2076 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 21 servidor: agregacao=0.05s, RAM pico=5459 MiB (+42; modelos em memoria=969 MiB), comunicacao acumulada=30.49 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=53, acertos(IoU 0.1)=35
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 21: PRECISION=0.7730, RECALL=0.9346, F1=0.8462, AP_TESE=0.8693, AP_VOC=0.9141, AP50=0.6658, F1_IOU50=0.6982, THRESHOLD=0.5000, PREDICTIONS=370.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8567
[RTN] fl/ckpt > sem melhora: AP atual=0.9141, melhor=0.9204 (rodada 20)
[RTN] fl/srv > rodada 21/30 concluida em 46s; loss_treino=0.7708, F1_val=0.8462, AP_VOC_val=0.9141
[RTN] fl/srv > ===== rodada 22/30 =====
[RTN] rtn/treino > inicio da epoca 22/30; lotes=42
[RTN] rtn/treino > epoca 22/30, lote 25/42: loss=0.6774 (classification=0.3105, bbox_regression=0.3669), lr=4.43e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7156, LOSS_CLASSIFICATION=0.3502, LOSS_BBOX_REGRESSION=0.3654, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2546 MiB
[RTN] tracker > rodada 22 cliente 0: treino=6.4s (6.4s/epoca), VRAM pico=2546 MiB, RAM pico=5634 MiB, energia GPU=1357 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=38
[RTN] rtn/treino > epoca 22/30, lote 25/38: loss=0.7601 (classification=0.4076, bbox_regression=0.3525), lr=4.38e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8589, LOSS_CLASSIFICATION=0.4907, LOSS_BBOX_REGRESSION=0.3682, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 22 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2588 MiB, RAM pico=5611 MiB, energia GPU=1237 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=70
[RTN] rtn/treino > epoca 22/30, lote 25/70: loss=0.8962 (classification=0.4843, bbox_regression=0.4118), lr=4.66e-04
[RTN] rtn/treino > epoca 22/30, lote 50/70: loss=0.7983 (classification=0.4234, bbox_regression=0.3748), lr=4.33e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.8194, LOSS_CLASSIFICATION=0.4403, LOSS_BBOX_REGRESSION=0.3791, BOXES=5738.0000, lotes=70/70 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2636 MiB
[RTN] tracker > rodada 22 cliente 2: treino=10.5s (10.4s/epoca), VRAM pico=2636 MiB, RAM pico=5545 MiB, energia GPU=2281 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=66
[RTN] rtn/treino > epoca 22/30, lote 25/66: loss=0.7445 (classification=0.3983, bbox_regression=0.3462), lr=4.64e-04
[RTN] rtn/treino > epoca 22/30, lote 50/66: loss=0.6352 (classification=0.2937, bbox_regression=0.3416), lr=4.29e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7144, LOSS_CLASSIFICATION=0.3902, LOSS_BBOX_REGRESSION=0.3241, BOXES=819.0000, lotes=66/66 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2528 MiB
[RTN] tracker > rodada 22 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2528 MiB, RAM pico=5554 MiB, energia GPU=2185 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 22/30; lotes=62
[RTN] rtn/treino > epoca 22/30, lote 25/62: loss=0.6100 (classification=0.2864, bbox_regression=0.3236), lr=4.61e-04
[RTN] rtn/treino > epoca 22/30, lote 50/62: loss=0.7144 (classification=0.3421, bbox_regression=0.3723), lr=4.24e-04
[RTN] rtn/treino > fim da epoca 22/30: loss_medio=0.7394, LOSS_CLASSIFICATION=0.3941, LOSS_BBOX_REGRESSION=0.3453, BOXES=3238.0000, lotes=62/62 (nao finitos=0), lr=4.07e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2650 MiB
[RTN] tracker > rodada 22 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2650 MiB, RAM pico=5597 MiB, energia GPU=2083 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 22 servidor: agregacao=0.03s, RAM pico=5469 MiB (+4; modelos em memoria=969 MiB), comunicacao acumulada=31.94 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=53, acertos(IoU 0.1)=35
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 22: PRECISION=0.8000, RECALL=0.9281, F1=0.8593, AP_TESE=0.8750, AP_VOC=0.9223, AP50=0.6811, F1_IOU50=0.7201, THRESHOLD=0.5000, PREDICTIONS=355.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8604
[RTN] fl/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.9204 -> 0.9223 na rodada 22; limiar escolhido=0.60
[RTN] fl/srv > rodada 22/30 concluida em 46s; loss_treino=0.7663, F1_val=0.8593, AP_VOC_val=0.9223
[RTN] fl/srv > ===== rodada 23/30 =====
[RTN] rtn/treino > inicio da epoca 23/30; lotes=42
[RTN] rtn/treino > epoca 23/30, lote 25/42: loss=0.7312 (classification=0.3588, bbox_regression=0.3725), lr=3.55e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7218, LOSS_CLASSIFICATION=0.3561, LOSS_BBOX_REGRESSION=0.3657, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2549 MiB
[RTN] tracker > rodada 23 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2549 MiB, RAM pico=5635 MiB, energia GPU=1347 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=38
[RTN] rtn/treino > epoca 23/30, lote 25/38: loss=0.7923 (classification=0.4359, bbox_regression=0.3564), lr=3.49e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8669, LOSS_CLASSIFICATION=0.4969, LOSS_BBOX_REGRESSION=0.3700, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2589 MiB
[RTN] tracker > rodada 23 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5661 MiB, energia GPU=1339 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=70
[RTN] rtn/treino > epoca 23/30, lote 25/70: loss=0.9726 (classification=0.5829, bbox_regression=0.3896), lr=3.75e-04
[RTN] rtn/treino > epoca 23/30, lote 50/70: loss=0.8369 (classification=0.4656, bbox_regression=0.3714), lr=3.45e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.8323, LOSS_CLASSIFICATION=0.4575, LOSS_BBOX_REGRESSION=0.3749, BOXES=5805.0000, lotes=70/70 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2634 MiB
[RTN] tracker > rodada 23 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2634 MiB, RAM pico=5597 MiB, energia GPU=2353 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=66
[RTN] rtn/treino > epoca 23/30, lote 25/66: loss=0.4707 (classification=0.1939, bbox_regression=0.2768), lr=3.73e-04
[RTN] rtn/treino > epoca 23/30, lote 50/66: loss=0.5479 (classification=0.2291, bbox_regression=0.3188), lr=3.41e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.6422, LOSS_CLASSIFICATION=0.3220, LOSS_BBOX_REGRESSION=0.3202, BOXES=828.0000, lotes=66/66 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2532 MiB
[RTN] tracker > rodada 23 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2532 MiB, RAM pico=5558 MiB, energia GPU=2136 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 23/30; lotes=62
[RTN] rtn/treino > epoca 23/30, lote 25/62: loss=0.6299 (classification=0.2795, bbox_regression=0.3504), lr=3.71e-04
[RTN] rtn/treino > epoca 23/30, lote 50/62: loss=0.7098 (classification=0.3344, bbox_regression=0.3754), lr=3.37e-04
[RTN] rtn/treino > fim da epoca 23/30: loss_medio=0.7144, LOSS_CLASSIFICATION=0.3624, LOSS_BBOX_REGRESSION=0.3520, BOXES=3200.0000, lotes=62/62 (nao finitos=0), lr=3.21e-04
[RTN] rtn/treino > memoria CUDA: alocada=447 MiB, pico=2645 MiB
[RTN] tracker > rodada 23 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2645 MiB, RAM pico=5564 MiB, energia GPU=2085 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 23 servidor: agregacao=0.03s, RAM pico=5478 MiB (+10; modelos em memoria=969 MiB), comunicacao acumulada=33.40 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 23: PRECISION=0.7833, RECALL=0.9216, F1=0.8468, AP_TESE=0.8600, AP_VOC=0.9164, AP50=0.6843, F1_IOU50=0.7117, THRESHOLD=0.5000, PREDICTIONS=360.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8534
[RTN] fl/ckpt > sem melhora: AP atual=0.9164, melhor=0.9223 (rodada 22)
[RTN] fl/srv > rodada 23/30 concluida em 46s; loss_treino=0.7489, F1_val=0.8468, AP_VOC_val=0.9164
[RTN] fl/srv > ===== rodada 24/30 =====
[RTN] rtn/treino > inicio da epoca 24/30; lotes=42
[RTN] rtn/treino > epoca 24/30, lote 25/42: loss=0.6942 (classification=0.3364, bbox_regression=0.3578), lr=2.74e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7153, LOSS_CLASSIFICATION=0.3497, LOSS_BBOX_REGRESSION=0.3655, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2549 MiB
[RTN] tracker > rodada 24 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2549 MiB, RAM pico=5657 MiB, energia GPU=1323 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=38
[RTN] rtn/treino > epoca 24/30, lote 25/38: loss=0.9990 (classification=0.6116, bbox_regression=0.3875), lr=2.69e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8693, LOSS_CLASSIFICATION=0.4980, LOSS_BBOX_REGRESSION=0.3713, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2589 MiB
[RTN] tracker > rodada 24 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2589 MiB, RAM pico=5554 MiB, energia GPU=1347 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=70
[RTN] rtn/treino > epoca 24/30, lote 25/70: loss=0.8300 (classification=0.4516, bbox_regression=0.3784), lr=2.92e-04
[RTN] rtn/treino > epoca 24/30, lote 50/70: loss=0.9104 (classification=0.5050, bbox_regression=0.4054), lr=2.65e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.8464, LOSS_CLASSIFICATION=0.4704, LOSS_BBOX_REGRESSION=0.3760, BOXES=5792.0000, lotes=70/70 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2639 MiB
[RTN] tracker > rodada 24 cliente 2: treino=10.7s (10.6s/epoca), VRAM pico=2639 MiB, RAM pico=5556 MiB, energia GPU=2312 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=66
[RTN] rtn/treino > epoca 24/30, lote 25/66: loss=0.6507 (classification=0.3093, bbox_regression=0.3414), lr=2.91e-04
[RTN] rtn/treino > epoca 24/30, lote 50/66: loss=0.6132 (classification=0.2905, bbox_regression=0.3227), lr=2.62e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.6314, LOSS_CLASSIFICATION=0.3140, LOSS_BBOX_REGRESSION=0.3174, BOXES=838.0000, lotes=66/66 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2526 MiB
[RTN] tracker > rodada 24 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2526 MiB, RAM pico=5587 MiB, energia GPU=2194 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 24/30; lotes=62
[RTN] rtn/treino > epoca 24/30, lote 25/62: loss=0.5480 (classification=0.2525, bbox_regression=0.2954), lr=2.89e-04
[RTN] rtn/treino > epoca 24/30, lote 50/62: loss=0.5979 (classification=0.3044, bbox_regression=0.2935), lr=2.58e-04
[RTN] rtn/treino > fim da epoca 24/30: loss_medio=0.7114, LOSS_CLASSIFICATION=0.3628, LOSS_BBOX_REGRESSION=0.3487, BOXES=3201.0000, lotes=62/62 (nao finitos=0), lr=2.44e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2645 MiB
[RTN] tracker > rodada 24 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2645 MiB, RAM pico=5613 MiB, energia GPU=2106 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 24 servidor: agregacao=0.04s, RAM pico=5476 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=34.85 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=13, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=43, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=54, acertos(IoU 0.1)=36
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 24: PRECISION=0.7560, RECALL=0.9314, F1=0.8346, AP_TESE=0.8716, AP_VOC=0.9154, AP50=0.6663, F1_IOU50=0.6852, THRESHOLD=0.5000, PREDICTIONS=377.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.6000, F1_BEST_THRESHOLD=0.8562
[RTN] fl/ckpt > sem melhora: AP atual=0.9154, melhor=0.9223 (rodada 22)
[RTN] fl/srv > rodada 24/30 concluida em 46s; loss_treino=0.7486, F1_val=0.8346, AP_VOC_val=0.9154
[RTN] fl/srv > ===== rodada 25/30 =====
[RTN] rtn/treino > inicio da epoca 25/30; lotes=42
[RTN] rtn/treino > epoca 25/30, lote 25/42: loss=0.7038 (classification=0.3644, bbox_regression=0.3394), lr=2.03e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.7264, LOSS_CLASSIFICATION=0.3605, LOSS_BBOX_REGRESSION=0.3660, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2548 MiB
[RTN] tracker > rodada 25 cliente 0: treino=6.7s (6.6s/epoca), VRAM pico=2548 MiB, RAM pico=5642 MiB, energia GPU=1356 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=38
[RTN] rtn/treino > epoca 25/30, lote 25/38: loss=0.8368 (classification=0.4814, bbox_regression=0.3554), lr=1.99e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8653, LOSS_CLASSIFICATION=0.4957, LOSS_BBOX_REGRESSION=0.3696, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2587 MiB
[RTN] tracker > rodada 25 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2587 MiB, RAM pico=5648 MiB, energia GPU=1331 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=70
[RTN] rtn/treino > epoca 25/30, lote 25/70: loss=0.6926 (classification=0.3285, bbox_regression=0.3642), lr=2.19e-04
[RTN] rtn/treino > epoca 25/30, lote 50/70: loss=0.8754 (classification=0.4855, bbox_regression=0.3899), lr=1.96e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.8083, LOSS_CLASSIFICATION=0.4329, LOSS_BBOX_REGRESSION=0.3754, BOXES=5800.0000, lotes=70/70 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2637 MiB
[RTN] tracker > rodada 25 cliente 2: treino=10.8s (10.8s/epoca), VRAM pico=2637 MiB, RAM pico=5636 MiB, energia GPU=2338 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=66
[RTN] rtn/treino > epoca 25/30, lote 25/66: loss=0.6979 (classification=0.3821, bbox_regression=0.3158), lr=2.18e-04
[RTN] rtn/treino > epoca 25/30, lote 50/66: loss=0.5392 (classification=0.2215, bbox_regression=0.3177), lr=1.93e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6760, LOSS_CLASSIFICATION=0.3579, LOSS_BBOX_REGRESSION=0.3181, BOXES=823.0000, lotes=66/66 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2522 MiB
[RTN] tracker > rodada 25 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2522 MiB, RAM pico=5581 MiB, energia GPU=2156 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 25/30; lotes=62
[RTN] rtn/treino > epoca 25/30, lote 25/62: loss=0.6554 (classification=0.3016, bbox_regression=0.3537), lr=2.16e-04
[RTN] rtn/treino > epoca 25/30, lote 50/62: loss=0.8963 (classification=0.5581, bbox_regression=0.3382), lr=1.90e-04
[RTN] rtn/treino > fim da epoca 25/30: loss_medio=0.6852, LOSS_CLASSIFICATION=0.3346, LOSS_BBOX_REGRESSION=0.3506, BOXES=3236.0000, lotes=62/62 (nao finitos=0), lr=1.78e-04
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2647 MiB
[RTN] tracker > rodada 25 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2647 MiB, RAM pico=5666 MiB, energia GPU=2048 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 25 servidor: agregacao=0.05s, RAM pico=5478 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=36.30 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=33
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 25: PRECISION=0.7944, RECALL=0.9216, F1=0.8533, AP_TESE=0.8645, AP_VOC=0.9155, AP50=0.6812, F1_IOU50=0.7201, THRESHOLD=0.5000, PREDICTIONS=355.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8630
[RTN] fl/ckpt > sem melhora: AP atual=0.9155, melhor=0.9223 (rodada 22)
[RTN] fl/srv > rodada 25/30 concluida em 46s; loss_treino=0.7449, F1_val=0.8533, AP_VOC_val=0.9155
[RTN] fl/srv > ===== rodada 26/30 =====
[RTN] rtn/treino > inicio da epoca 26/30; lotes=42
[RTN] rtn/treino > epoca 26/30, lote 25/42: loss=0.6348 (classification=0.2903, bbox_regression=0.3446), lr=1.43e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.7241, LOSS_CLASSIFICATION=0.3575, LOSS_BBOX_REGRESSION=0.3666, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2547 MiB
[RTN] tracker > rodada 26 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2547 MiB, RAM pico=5639 MiB, energia GPU=1374 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=38
[RTN] rtn/treino > epoca 26/30, lote 25/38: loss=0.7345 (classification=0.3843, bbox_regression=0.3503), lr=1.39e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8728, LOSS_CLASSIFICATION=0.5005, LOSS_BBOX_REGRESSION=0.3723, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2588 MiB
[RTN] tracker > rodada 26 cliente 1: treino=6.1s (6.1s/epoca), VRAM pico=2588 MiB, RAM pico=5607 MiB, energia GPU=1337 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=70
[RTN] rtn/treino > epoca 26/30, lote 25/70: loss=0.7992 (classification=0.4230, bbox_regression=0.3762), lr=1.56e-04
[RTN] rtn/treino > epoca 26/30, lote 50/70: loss=0.8013 (classification=0.4179, bbox_regression=0.3835), lr=1.36e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.8136, LOSS_CLASSIFICATION=0.4389, LOSS_BBOX_REGRESSION=0.3747, BOXES=5796.0000, lotes=70/70 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2634 MiB
[RTN] tracker > rodada 26 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2634 MiB, RAM pico=5555 MiB, energia GPU=2348 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=66
[RTN] rtn/treino > epoca 26/30, lote 25/66: loss=0.6531 (classification=0.2948, bbox_regression=0.3583), lr=1.55e-04
[RTN] rtn/treino > epoca 26/30, lote 50/66: loss=0.6744 (classification=0.3158, bbox_regression=0.3585), lr=1.34e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6128, LOSS_CLASSIFICATION=0.2946, LOSS_BBOX_REGRESSION=0.3182, BOXES=844.0000, lotes=66/66 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2521 MiB
[RTN] tracker > rodada 26 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2521 MiB, RAM pico=5531 MiB, energia GPU=2105 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 26/30; lotes=62
[RTN] rtn/treino > epoca 26/30, lote 25/62: loss=0.6595 (classification=0.3222, bbox_regression=0.3373), lr=1.54e-04
[RTN] rtn/treino > epoca 26/30, lote 50/62: loss=0.6860 (classification=0.3442, bbox_regression=0.3418), lr=1.32e-04
[RTN] rtn/treino > fim da epoca 26/30: loss_medio=0.6788, LOSS_CLASSIFICATION=0.3336, LOSS_BBOX_REGRESSION=0.3451, BOXES=3192.0000, lotes=62/62 (nao finitos=0), lr=1.22e-04
[RTN] rtn/treino > memoria CUDA: alocada=452 MiB, pico=2651 MiB
[RTN] tracker > rodada 26 cliente 4: treino=9.5s (9.4s/epoca), VRAM pico=2651 MiB, RAM pico=5629 MiB, energia GPU=2030 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 26 servidor: agregacao=0.04s, RAM pico=5482 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=37.75 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=49, acertos(IoU 0.1)=32
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 26: PRECISION=0.7943, RECALL=0.9085, F1=0.8476, AP_TESE=0.8537, AP_VOC=0.9153, AP50=0.6771, F1_IOU50=0.7165, THRESHOLD=0.5000, PREDICTIONS=350.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8571
[RTN] fl/ckpt > sem melhora: AP atual=0.9153, melhor=0.9223 (rodada 22)
[RTN] fl/srv > rodada 26/30 concluida em 45s; loss_treino=0.7304, F1_val=0.8476, AP_VOC_val=0.9153
[RTN] fl/srv > ===== rodada 27/30 =====
[RTN] rtn/treino > inicio da epoca 27/30; lotes=42
[RTN] rtn/treino > epoca 27/30, lote 25/42: loss=0.6752 (classification=0.3048, bbox_regression=0.3704), lr=9.38e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.7171, LOSS_CLASSIFICATION=0.3527, LOSS_BBOX_REGRESSION=0.3644, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2546 MiB
[RTN] tracker > rodada 27 cliente 0: treino=6.6s (6.6s/epoca), VRAM pico=2546 MiB, RAM pico=5667 MiB, energia GPU=1424 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=38
[RTN] rtn/treino > epoca 27/30, lote 25/38: loss=0.8564 (classification=0.4882, bbox_regression=0.3682), lr=9.12e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8799, LOSS_CLASSIFICATION=0.5066, LOSS_BBOX_REGRESSION=0.3734, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2593 MiB
[RTN] tracker > rodada 27 cliente 1: treino=6.0s (6.0s/epoca), VRAM pico=2593 MiB, RAM pico=5674 MiB, energia GPU=1297 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=70
[RTN] rtn/treino > epoca 27/30, lote 25/70: loss=0.8695 (classification=0.4814, bbox_regression=0.3881), lr=1.04e-04
[RTN] rtn/treino > epoca 27/30, lote 50/70: loss=1.3186 (classification=1.0480, bbox_regression=0.2706), lr=8.88e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.8478, LOSS_CLASSIFICATION=0.4717, LOSS_BBOX_REGRESSION=0.3761, BOXES=5770.0000, lotes=70/70 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2633 MiB
[RTN] tracker > rodada 27 cliente 2: treino=10.9s (10.9s/epoca), VRAM pico=2633 MiB, RAM pico=5636 MiB, energia GPU=2365 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=66
[RTN] rtn/treino > epoca 27/30, lote 25/66: loss=0.5269 (classification=0.2429, bbox_regression=0.2840), lr=1.03e-04
[RTN] rtn/treino > epoca 27/30, lote 50/66: loss=0.5480 (classification=0.2930, bbox_regression=0.2549), lr=8.70e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6506, LOSS_CLASSIFICATION=0.3378, LOSS_BBOX_REGRESSION=0.3128, BOXES=836.0000, lotes=66/66 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2524 MiB
[RTN] tracker > rodada 27 cliente 3: treino=10.1s (10.1s/epoca), VRAM pico=2524 MiB, RAM pico=5592 MiB, energia GPU=2194 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 27/30; lotes=62
[RTN] rtn/treino > epoca 27/30, lote 25/62: loss=0.7439 (classification=0.4105, bbox_regression=0.3334), lr=1.02e-04
[RTN] rtn/treino > epoca 27/30, lote 50/62: loss=0.7611 (classification=0.3917, bbox_regression=0.3695), lr=8.50e-05
[RTN] rtn/treino > fim da epoca 27/30: loss_medio=0.6854, LOSS_CLASSIFICATION=0.3384, LOSS_BBOX_REGRESSION=0.3470, BOXES=3245.0000, lotes=62/62 (nao finitos=0), lr=7.74e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 27 cliente 4: treino=9.5s (9.5s/epoca), VRAM pico=2643 MiB, RAM pico=5591 MiB, energia GPU=2011 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 27 servidor: agregacao=0.04s, RAM pico=5485 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=39.20 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=11, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=39, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=35
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 27: PRECISION=0.7682, RECALL=0.9314, F1=0.8419, AP_TESE=0.8707, AP_VOC=0.9165, AP50=0.6859, F1_IOU50=0.7149, THRESHOLD=0.5000, PREDICTIONS=371.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8611
[RTN] fl/ckpt > sem melhora: AP atual=0.9165, melhor=0.9223 (rodada 22)
[RTN] fl/srv > rodada 27/30 concluida em 46s; loss_treino=0.7494, F1_val=0.8419, AP_VOC_val=0.9165
[RTN] fl/srv > ===== rodada 28/30 =====
[RTN] rtn/treino > inicio da epoca 28/30; lotes=42
[RTN] rtn/treino > epoca 28/30, lote 25/42: loss=0.7585 (classification=0.3934, bbox_regression=0.3651), lr=5.68e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7247, LOSS_CLASSIFICATION=0.3604, LOSS_BBOX_REGRESSION=0.3643, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2546 MiB
[RTN] tracker > rodada 28 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2546 MiB, RAM pico=5652 MiB, energia GPU=1454 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=38
[RTN] rtn/treino > epoca 28/30, lote 25/38: loss=0.7832 (classification=0.4238, bbox_regression=0.3594), lr=5.49e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8648, LOSS_CLASSIFICATION=0.4918, LOSS_BBOX_REGRESSION=0.3730, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 28 cliente 1: treino=6.2s (6.2s/epoca), VRAM pico=2588 MiB, RAM pico=5588 MiB, energia GPU=1339 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=70
[RTN] rtn/treino > epoca 28/30, lote 25/70: loss=0.7533 (classification=0.3928, bbox_regression=0.3605), lr=6.45e-05
[RTN] rtn/treino > epoca 28/30, lote 50/70: loss=0.8288 (classification=0.4329, bbox_regression=0.3959), lr=5.32e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.8178, LOSS_CLASSIFICATION=0.4395, LOSS_BBOX_REGRESSION=0.3783, BOXES=5800.0000, lotes=70/70 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 28 cliente 2: treino=10.7s (10.7s/epoca), VRAM pico=2634 MiB, RAM pico=5563 MiB, energia GPU=2350 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=66
[RTN] rtn/treino > epoca 28/30, lote 25/66: loss=0.5193 (classification=0.2233, bbox_regression=0.2959), lr=6.38e-05
[RTN] rtn/treino > epoca 28/30, lote 50/66: loss=0.5655 (classification=0.2395, bbox_regression=0.3260), lr=5.19e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.6472, LOSS_CLASSIFICATION=0.3311, LOSS_BBOX_REGRESSION=0.3160, BOXES=781.0000, lotes=66/66 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2526 MiB
[RTN] tracker > rodada 28 cliente 3: treino=9.9s (9.9s/epoca), VRAM pico=2526 MiB, RAM pico=5586 MiB, energia GPU=2152 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 28/30; lotes=62
[RTN] rtn/treino > epoca 28/30, lote 25/62: loss=0.6237 (classification=0.2775, bbox_regression=0.3461), lr=6.30e-05
[RTN] rtn/treino > epoca 28/30, lote 50/62: loss=0.8105 (classification=0.4453, bbox_regression=0.3652), lr=5.05e-05
[RTN] rtn/treino > fim da epoca 28/30: loss_medio=0.7220, LOSS_CLASSIFICATION=0.3756, LOSS_BBOX_REGRESSION=0.3464, BOXES=3207.0000, lotes=62/62 (nao finitos=0), lr=4.53e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2649 MiB
[RTN] tracker > rodada 28 cliente 4: treino=9.6s (9.6s/epoca), VRAM pico=2649 MiB, RAM pico=5578 MiB, energia GPU=1962 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 28 servidor: agregacao=0.04s, RAM pico=5488 MiB (+0; modelos em memoria=969 MiB), comunicacao acumulada=40.66 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=23
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 28: PRECISION=0.7769, RECALL=0.9216, F1=0.8430, AP_TESE=0.8620, AP_VOC=0.9191, AP50=0.6899, F1_IOU50=0.7175, THRESHOLD=0.5000, PREDICTIONS=363.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8571
[RTN] fl/ckpt > sem melhora: AP atual=0.9191, melhor=0.9223 (rodada 22)
[RTN] fl/srv > rodada 28/30 concluida em 46s; loss_treino=0.7483, F1_val=0.8430, AP_VOC_val=0.9191
[RTN] fl/srv > ===== rodada 29/30 =====
[RTN] rtn/treino > inicio da epoca 29/30; lotes=42
[RTN] rtn/treino > epoca 29/30, lote 25/42: loss=0.7784 (classification=0.4021, bbox_regression=0.3763), lr=3.22e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.7303, LOSS_CLASSIFICATION=0.3644, LOSS_BBOX_REGRESSION=0.3659, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2546 MiB
[RTN] tracker > rodada 29 cliente 0: treino=6.5s (6.5s/epoca), VRAM pico=2546 MiB, RAM pico=5670 MiB, energia GPU=1122 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=38
[RTN] rtn/treino > epoca 29/30, lote 25/38: loss=1.3230 (classification=0.9264, bbox_regression=0.3966), lr=3.11e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8890, LOSS_CLASSIFICATION=0.5159, LOSS_BBOX_REGRESSION=0.3731, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2590 MiB
[RTN] tracker > rodada 29 cliente 1: treino=5.9s (5.9s/epoca), VRAM pico=2590 MiB, RAM pico=5644 MiB, energia GPU=1003 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=70
[RTN] rtn/treino > epoca 29/30, lote 25/70: loss=0.7959 (classification=0.4308, bbox_regression=0.3650), lr=3.69e-05
[RTN] rtn/treino > epoca 29/30, lote 50/70: loss=0.5886 (classification=0.3213, bbox_regression=0.2673), lr=3.01e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.8186, LOSS_CLASSIFICATION=0.4441, LOSS_BBOX_REGRESSION=0.3745, BOXES=5729.0000, lotes=70/70 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2636 MiB
[RTN] tracker > rodada 29 cliente 2: treino=10.3s (10.3s/epoca), VRAM pico=2636 MiB, RAM pico=5642 MiB, energia GPU=1758 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=66
[RTN] rtn/treino > epoca 29/30, lote 25/66: loss=0.7403 (classification=0.3728, bbox_regression=0.3675), lr=3.65e-05
[RTN] rtn/treino > epoca 29/30, lote 50/66: loss=0.4820 (classification=0.1674, bbox_regression=0.3146), lr=2.94e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6713, LOSS_CLASSIFICATION=0.3487, LOSS_BBOX_REGRESSION=0.3226, BOXES=834.0000, lotes=66/66 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2523 MiB
[RTN] tracker > rodada 29 cliente 3: treino=9.8s (9.8s/epoca), VRAM pico=2523 MiB, RAM pico=5662 MiB, energia GPU=1673 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 29/30; lotes=62
[RTN] rtn/treino > epoca 29/30, lote 25/62: loss=0.6790 (classification=0.3155, bbox_regression=0.3636), lr=3.60e-05
[RTN] rtn/treino > epoca 29/30, lote 50/62: loss=0.7144 (classification=0.3663, bbox_regression=0.3480), lr=2.87e-05
[RTN] rtn/treino > fim da epoca 29/30: loss_medio=0.6724, LOSS_CLASSIFICATION=0.3257, LOSS_BBOX_REGRESSION=0.3467, BOXES=3211.0000, lotes=62/62 (nao finitos=0), lr=2.59e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2643 MiB
[RTN] tracker > rodada 29 cliente 4: treino=9.4s (9.4s/epoca), VRAM pico=2643 MiB, RAM pico=5613 MiB, energia GPU=1599 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 29 servidor: agregacao=0.03s, RAM pico=5490 MiB (+2; modelos em memoria=969 MiB), comunicacao acumulada=42.11 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=13, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=37, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=51, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=34, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 29: PRECISION=0.7699, RECALL=0.9183, F1=0.8376, AP_TESE=0.8617, AP_VOC=0.9181, AP50=0.7136, F1_IOU50=0.7243, THRESHOLD=0.5000, PREDICTIONS=365.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8621
[RTN] fl/ckpt > sem melhora: AP atual=0.9181, melhor=0.9223 (rodada 22)
[RTN] fl/srv > rodada 29/30 concluida em 45s; loss_treino=0.7473, F1_val=0.8376, AP_VOC_val=0.9181
[RTN] fl/srv > ===== rodada 30/30 =====
[RTN] rtn/treino > inicio da epoca 30/30; lotes=42
[RTN] rtn/treino > epoca 30/30, lote 25/42: loss=0.7727 (classification=0.3851, bbox_regression=0.3876), lr=2.05e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7389, LOSS_CLASSIFICATION=0.3727, LOSS_BBOX_REGRESSION=0.3662, BOXES=1952.0000, lotes=42/42 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2547 MiB
[RTN] tracker > rodada 30 cliente 0: treino=6.7s (6.7s/epoca), VRAM pico=2547 MiB, RAM pico=5654 MiB, energia GPU=1125 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=38
[RTN] rtn/treino > epoca 30/30, lote 25/38: loss=0.9473 (classification=0.5661, bbox_regression=0.3812), lr=2.02e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8758, LOSS_CLASSIFICATION=0.5044, LOSS_BBOX_REGRESSION=0.3714, BOXES=2064.0000, lotes=38/38 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2588 MiB
[RTN] tracker > rodada 30 cliente 1: treino=5.8s (5.8s/epoca), VRAM pico=2588 MiB, RAM pico=5624 MiB, energia GPU=984 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=70
[RTN] rtn/treino > epoca 30/30, lote 25/70: loss=0.6402 (classification=0.2862, bbox_regression=0.3540), lr=2.21e-05
[RTN] rtn/treino > epoca 30/30, lote 50/70: loss=0.7619 (classification=0.3517, bbox_regression=0.4102), lr=1.99e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.8228, LOSS_CLASSIFICATION=0.4437, LOSS_BBOX_REGRESSION=0.3791, BOXES=5746.0000, lotes=70/70 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2633 MiB
[RTN] tracker > rodada 30 cliente 2: treino=10.1s (10.1s/epoca), VRAM pico=2633 MiB, RAM pico=5574 MiB, energia GPU=1730 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=66
[RTN] rtn/treino > epoca 30/30, lote 25/66: loss=0.4731 (classification=0.1938, bbox_regression=0.2793), lr=2.19e-05
[RTN] rtn/treino > epoca 30/30, lote 50/66: loss=0.5225 (classification=0.2487, bbox_regression=0.2739), lr=1.98e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.7122, LOSS_CLASSIFICATION=0.3988, LOSS_BBOX_REGRESSION=0.3134, BOXES=853.0000, lotes=66/66 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2522 MiB
[RTN] tracker > rodada 30 cliente 3: treino=9.6s (9.6s/epoca), VRAM pico=2522 MiB, RAM pico=5618 MiB, energia GPU=1642 J, download=145.2 MB, upload=145.2 MB
[RTN] rtn/treino > inicio da epoca 30/30; lotes=62
[RTN] rtn/treino > epoca 30/30, lote 25/62: loss=0.6620 (classification=0.3153, bbox_regression=0.3467), lr=2.17e-05
[RTN] rtn/treino > epoca 30/30, lote 50/62: loss=0.7355 (classification=0.3649, bbox_regression=0.3706), lr=1.97e-05
[RTN] rtn/treino > fim da epoca 30/30: loss_medio=0.6947, LOSS_CLASSIFICATION=0.3457, LOSS_BBOX_REGRESSION=0.3490, BOXES=3208.0000, lotes=62/62 (nao finitos=0), lr=1.94e-05
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2634 MiB
[RTN] tracker > rodada 30 cliente 4: treino=9.0s (9.0s/epoca), VRAM pico=2634 MiB, RAM pico=5649 MiB, energia GPU=1547 J, download=145.2 MB, upload=145.2 MB
[RTN] tracker > rodada 30 servidor: agregacao=0.03s, RAM pico=5492 MiB (+2; modelos em memoria=969 MiB), comunicacao acumulada=43.56 GB
[RTN] rtn/aval > validacao c0 1/1: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao c1 1/2: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c1 2/2: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=12, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c2 1/8: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=34, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao c2 2/8: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao c2 3/8: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=50, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao c2 4/8: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao c2 5/8: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 6/8: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao c2 7/8: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao c2 8/8: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao c3 1/5: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c3 2/5: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao c3 3/5: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao c3 4/5: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao c3 5/5: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao c4 1/4: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 2/4: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 3/4: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao c4 4/4: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] fl/valid > rodada 30: PRECISION=0.7883, RECALL=0.9248, F1=0.8511, AP_TESE=0.8639, AP_VOC=0.9194, AP50=0.6898, F1_IOU50=0.7158, THRESHOLD=0.5000, PREDICTIONS=359.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.8656
[RTN] fl/ckpt > sem melhora: AP atual=0.9194, melhor=0.9223 (rodada 22)
[RTN] fl/srv > rodada 30/30 concluida em 44s; loss_treino=0.7626, F1_val=0.8511, AP_VOC_val=0.9194
[RTN] OK: treino federado (fedbn) | 1375.1s
[RTN] fl/teste > avaliacao final no conjunto de teste
[RTN] fl/ckpt > checkpoint da rodada 22 com limiar 0.60
[RTN] rtn/aval > teste c0 1/2: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c0 2/2: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c1 1/4: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=38, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste c1 2/4: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste c1 3/4: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=13, acertos(IoU 0.1)=6
[RTN] rtn/aval > teste c1 4/4: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste c2 1/7: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=42, acertos(IoU 0.1)=29
[RTN] rtn/aval > teste c2 2/7: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=18, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste c2 3/7: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=32, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste c2 4/7: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=45, acertos(IoU 0.1)=34
[RTN] rtn/aval > teste c2 5/7: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=53, acertos(IoU 0.1)=39
[RTN] rtn/aval > teste c2 6/7: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste c2 7/7: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=28, acertos(IoU 0.1)=24
[RTN] rtn/aval > teste c3 1/12: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste c3 2/12: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c3 3/12: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 4/12: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=17, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste c3 5/12: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c3 6/12: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 7/12: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c3 8/12: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=9
[RTN] rtn/aval > teste c3 9/12: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste c3 10/12: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste c3 11/12: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste c3 12/12: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste c4 1/15: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=30, acertos(IoU 0.1)=27
[RTN] rtn/aval > teste c4 2/15: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c4 3/15: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste c4 4/15: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=22, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste c4 5/15: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste c4 6/15: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste c4 7/15: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=19, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste c4 8/15: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=10, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste c4 9/15: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste c4 10/15: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=12, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste c4 11/15: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=26, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste c4 12/15: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=4, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste c4 13/15: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=30, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste c4 14/15: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=23, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste c4 15/15: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=32, acertos(IoU 0.1)=27
[RTN] fl/teste > limiar 0.50 (tese): PRECISION=0.8112, RECALL=0.8958, F1=0.8514, AP_TESE=0.8509, AP_VOC=0.9188, AP50=0.7126, F1_IOU50=0.7415, THRESHOLD=0.5000, PREDICTIONS=678.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > limiar 0.60 (escolhido na validacao): PRECISION=0.8765, RECALL=0.8322, F1=0.8538, AP_TESE=0.7985, AP_VOC=0.9188, AP50=0.7126, F1_IOU50=0.7335, THRESHOLD=0.6000, PREDICTIONS=583.0000, GROUND_TRUTH=614.0000
[RTN] fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369
[RTN] INICIO: escalabilidade da agregacao
[RTN] tracker > escalabilidade N=5: agregacao=0.030s +- 0.002s, RAM +51 MiB (modelos em memoria=969 MiB)
[RTN] tracker > escalabilidade N=10: agregacao=0.055s +- 0.001s, RAM +124 MiB (modelos em memoria=1662 MiB)
[RTN] OK: escalabilidade da agregacao | 0.9s
[codecarbon WARNING @ 10:42:53] Tracker already stopped or never started.
[RTN] tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os totais acumulados: 0.000 kWh
[RTN] tracker > ===== resumo de custo =====
[RTN] tracker > | parametros do modelo | 36,352,630 |
[RTN] tracker > | tamanho do modelo (fp32) | 145.6 MB |
[RTN] tracker > | comunicacao total | 43.56 GB (download 21.78 + upload 21.78) |
[RTN] tracker > | treino local medio por cliente/rodada | 8.5 s |
[RTN] tracker > | tempo medio por epoca local | 8.5 s |
[RTN] tracker > | pico de VRAM num cliente | 2653 MiB |
[RTN] tracker > | pico de RAM (processo) | 5728 MiB |
[RTN] tracker > | energia da GPU nos clientes | 75.6 Wh (nvml-contador) |
[RTN] tracker > | agregacao media por rodada | 0.04 s |
[RTN] tracker > | pico de RAM na agregacao | +142 MiB medidos; 969 MiB de modelos (N recebidos + global + novo) |
[RTN] tracker > | escalabilidade (N: s) | 5: 0.030, 10: 0.055 |
[RTN] tracker > | CodeCarbon (run inteiro) | 0.000 kWh, nan kgCO2eq |
[RTN] rtn/run > execucao finalizada
[RTN] sementes > semente 46: ok em 0.39 h
[RTN] sementes > fim: 5/5 ok
