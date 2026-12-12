# Ponto de entrada na Flautim 2.0 (main.py, autodetectado).
# Experimento federado do RetinaNet: FedAvg com DP SEM RUIDO (controle).
#
# O codigo e o mesmo das outras pastas (federado.py + dp.py); este
# arquivo so fixa a estrategia e a configuracao da DP. Desenho e
# variaveis RETINA_DP_*: ver dp.py e retinanet/federado/README.md.
#
# Configuracao v2 da DP (depois dos runs de 10/12, em que o modelo nao
# aprendeu: ruido ~2000x maior que o sinal em cada passo). Ver
# retinanet/federado/RESULTADOS_DP.md.
import json
import os

os.environ.setdefault("RETINA_FL_ESTRATEGIA", "fedavg")
os.environ.setdefault("RETINA_DP", "1")
# CONTROLE: sigma = 0. Mesma configuracao do fedavg_dp (corte por amostra,
# BatchNorm congelado, so as camadas finais treinando), mas SEM ruido.
# Nao ha garantia de privacidade (epsilon infinito); serve para separar o
# efeito do ruido do efeito do corte/congelamento/hiperparametros.
os.environ.setdefault("RETINA_DP_RUIDO", "0")
# Unidade de privacidade = imagem: 1 recorte por imagem por epoca.
os.environ.setdefault("RETINA_CROPS_PER_IMAGE", "1")
# Lote = todas as imagens do cliente (taxa de amostragem 1): o ruido por
# coordenada cai com o tamanho do lote (sigma*C/B). Cada epoca local vira
# 1 passo; 4 epocas x 30 rodadas = 120 passos por cliente.
os.environ.setdefault("RETINA_DP_LOTE", "cliente")
os.environ.setdefault("RETINA_DP_MICROLOTE", "8")
os.environ.setdefault("RETINA_FL_EPOCAS_LOCAIS", "4")
# So as camadas finais das cabecas (+ GroupNorm das cabecas): ~128 mil
# parametros em vez de 4,85 milhoes; a norma do ruido cresce com a raiz
# do numero de parametros.
os.environ.setdefault("RETINA_DP_TREINAVEL", "ultimas")
# Sem momentum (ele acumulava o ruido) e lr proprio para gradientes
# cortados (norma <= 1 por passo).
os.environ.setdefault(
    "RETINA_PARAMS_JSON", json.dumps({"momentum": 0.0, "learning_rate": 0.05})
)

import federado  # noqa: E402  (le a configuracao do ambiente ao importar)

if __name__ == "__main__":
    federado.main()
