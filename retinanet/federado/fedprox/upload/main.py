# Ponto de entrada na Flautim 2.0 (main.py, autodetectado).
# Experimento federado do RetinaNet com a estrategia fedprox:
#   FedProx (Li et al. 2020): FedAvg + termo proximal (mu/2)*||w - w_global||^2 na perda local (RETINA_FL_MU, padrao 0.01).
#
# Todo o codigo do treino federado esta em federado.py, igual nas quatro
# pastas (fedavg, fedprox, fednova, fedbn); so este arquivo muda.
# Variaveis RETINA_FL_* e o desenho do experimento: ver federado.py e
# retinanet/federado/README.md.
import os

os.environ.setdefault("RETINA_FL_ESTRATEGIA", "fedprox")
# Repeticoes com 5 sementes de treino no mesmo job (split fixo, semente 42);
# cada uma grava em /output/seed_<s>/. Para dividir em varios jobs, defina
# RETINA_SEEDS no job (ex.: "42,43" num e "44,45,46" no outro); para uma
# execucao unica sem subpastas, RETINA_SEEDS="" (vazio).
os.environ.setdefault("RETINA_SEEDS", "42,43,44,45,46")

import sementes  # noqa: E402

if __name__ == "__main__":
    if sementes.multiplas():
        sementes.rodar(__file__)
    import federado  # noqa: E402  (le a estrategia do ambiente ao importar)

    federado.main()
