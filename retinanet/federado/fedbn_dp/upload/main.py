# Ponto de entrada na Flautim 2.0 (main.py, autodetectado).
# Experimento federado do RetinaNet: FedBN com privacidade diferencial
# (DP-SGD com Opacus no treino local de cada cliente). Com DP o BatchNorm
# fica congelado; o que fica local sao as GroupNorm treinaveis das cabecas.
#
# O codigo e o mesmo das outras pastas (federado.py + dp.py); este
# arquivo so fixa a estrategia e liga a DP. Desenho e variaveis
# RETINA_DP_*: ver dp.py e retinanet/federado/README.md.
import os

os.environ.setdefault("RETINA_FL_ESTRATEGIA", "fedbn")
os.environ.setdefault("RETINA_DP", "1")
# Unidade de privacidade = imagem: 1 recorte por imagem por epoca e 8
# epocas locais, o mesmo numero de passos dos experimentos sem DP
# (1 epoca x 8 recortes).
os.environ.setdefault("RETINA_CROPS_PER_IMAGE", "1")
os.environ.setdefault("RETINA_FL_EPOCAS_LOCAIS", "8")

import federado  # noqa: E402  (le a configuracao do ambiente ao importar)

if __name__ == "__main__":
    federado.main()
