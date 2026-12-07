"""Treino federado do RetinaNet (FedAvg, FedProx, FedNova, FedBN) na Flautim 2.0.

Parte do experimento centralizado que foi validado
(retinanet/centralizado/optunaFocalF1, job tbdataset3): mesmo dataset,
mesmos splits treino/validacao/teste (139/20/40, semente 42), mesmo
modelo, mesma perda, mesma avaliacao (protocolo da tese) e os
hiperparametros do vencedor daquela busca (trial 9). Muda so o treino:
os dados de treino sao divididos entre clientes e o servidor agrega.

Simulacao: os clientes treinam em sequencia, num processo so e na
mesma GPU, cada um com o seu proprio otimizador e os seus dados; o
"envio" do modelo e uma copia do state_dict na CPU, contabilizada em
bytes pelo tracker como se trafegasse pela rede (fp32, sem compressao).

Clientes (RETINA_FL_PARTICAO):
  - "lamina" (padrao): cada laminas S1..S8 pertence a um cliente, como
    se cada laboratorio tivesse as suas laminas (nao-IID: coloracao,
    foco e densidade de bacilos variam por lamina). As 8 laminas sao
    repartidas entre os N clientes equilibrando o numero de imagens de
    treino; so vale para N <= 8.
  - "iid": imagens sorteadas igualmente entre os clientes.
Validacao e teste usam as mesmas 20 e 40 imagens do centralizado. No
FedBN cada imagem de validacao/teste e avaliada pelo modelo do cliente
dono da lamina (o BN e local); nas demais, pelo modelo global.

Estrategias:
  - fedavg: media dos pesos ponderada pelo numero de imagens de treino.
  - fedprox: fedavg + termo (mu/2)*||w - w_global||^2 na perda local.
  - fednova: media das atualizacoes normalizadas pelo numero de passos
    locais (com a correcao do momentum do artigo, Wang et al. 2020).
  - fedbn: fedavg sem as camadas BatchNorm, que ficam locais em cada
    cliente (Li et al. 2021); o backbone ResNet-50 do RetinaNet v2 tem 53.

Taxa de aprendizado: o mesmo aquecimento + cosseno do centralizado,
estendido sobre todas as rodadas (o progresso de cada passo local e a
fracao do treino total); o otimizador (e o momentum) recomeca a cada
rodada, como em cliente real.

Orcamento padrao: 30 rodadas x 1 epoca local, o mesmo numero de
passagens pelos dados que as 30 epocas do retreino centralizado.
"""
import gc
import json
import math
import os
import platform
import re
import time
from collections import Counter, OrderedDict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torchvision.models.detection.retinanet as tv_retinanet
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models.detection import _utils as det_utils
from torchvision.ops import sigmoid_focal_loss

import RetinaDataset
import RetinaExperiment
import RetinaModel
import tracker as trk
from fl_common import CODE_DIR, OUTPUT_DIR, RetinaError, append_csv, etapa, log, log_erro

ESTRATEGIAS = ("fedavg", "fedprox", "fednova", "fedbn")
ESTRATEGIA = os.getenv("RETINA_FL_ESTRATEGIA", "fedavg").strip().lower()

# ------------------------------------------------------------------
# Dataset (igual ao centralizado)
# ------------------------------------------------------------------
DATASET_PATH = Path(os.getenv("RETINA_DATASET_PATH") or CODE_DIR / "Dataset")
TILE_SIZE = int(os.getenv("RETINA_TILE_SIZE", "640"))
TILE_OVERLAP = int(os.getenv("RETINA_TILE_OVERLAP", "128"))
CROPS_PER_IMAGE = int(os.getenv("RETINA_CROPS_PER_IMAGE", "8"))
TARGET_BOX = float(os.getenv("RETINA_TARGET_BOX", "40"))
SCALE = os.getenv("RETINA_SCALE")
SCALE = float(SCALE) if SCALE else None
NUM_WORKERS = int(os.getenv("RETINA_NUM_WORKERS", "0"))
SCORE_THRESHOLD = float(os.getenv("RETINA_SCORE_THRESHOLD", "0.5"))
EVAL_IOU = float(os.getenv("RETINA_EVAL_IOU", "0.1"))
MAX_IMAGES = os.getenv("RETINA_MAX_IMAGES")
MAX_IMAGES = int(MAX_IMAGES) if MAX_IMAGES else None
SEED = int(os.getenv("RETINA_SEED", "42"))
EXCLUDE_IMAGES = [
    nome.strip()
    for nome in os.getenv("RETINA_EXCLUDE_IMAGES", "S4F18.jpg").split(",")
    if nome.strip()
]

# ------------------------------------------------------------------
# Federado
# ------------------------------------------------------------------
N_CLIENTES = int(os.getenv("RETINA_FL_CLIENTES", "5"))
RODADAS = int(os.getenv("RETINA_FL_RODADAS", "30"))
EPOCAS_LOCAIS = int(os.getenv("RETINA_FL_EPOCAS_LOCAIS", "1"))
PARTICAO = os.getenv("RETINA_FL_PARTICAO", "lamina").strip().lower()
MU = float(os.getenv("RETINA_FL_MU", "0.01"))
VAL_EVERY = max(1, int(os.getenv("RETINA_FL_VAL_EVERY", "1")))
ESCALABILIDADE_N = [
    int(x) for x in os.getenv("RETINA_FL_ESCALABILIDADE", "5,10").split(",") if x.strip()
]
ESCALABILIDADE_REPETICOES = int(os.getenv("RETINA_FL_ESCALABILIDADE_REPETICOES", "3"))

# Vencedor da busca centralizada na Flautim 2.0 (optunaFocalF1, trial 9).
PARAMS = {
    "trainable_layers": 5,
    "warmup_steps": 300,
    "learning_rate": 0.0019415041246955004,
    "momentum": 0.9481744067950815,
    "weight_decay": 0.0003462732784236152,
    "grad_clip": 5.0,
    "batch_size": 4,
    "focal_alpha": 0.6,
    "focal_gamma": 1.5,
    "fg_iou": 0.4,
    "nms_thresh": 0.3,
    "merge_nms": 0.25,
}
if os.getenv("RETINA_PARAMS_JSON"):
    PARAMS.update(json.loads(os.environ["RETINA_PARAMS_JSON"]))


# ##################################################################
# Modelo (igual ao main.py do centralizado)
# ##################################################################
def aplicar_perda_focal(alpha, gamma):
    if not hasattr(tv_retinanet, "sigmoid_focal_loss"):
        raise RetinaError("esta versao do torchvision nao expoe sigmoid_focal_loss no modulo retinanet")
    tv_retinanet.sigmoid_focal_loss = partial(sigmoid_focal_loss, alpha=float(alpha), gamma=float(gamma))


def construir(dataset, params, model_path):
    aplicar_perda_focal(params["focal_alpha"], params["focal_gamma"])
    dataset.batch_size = int(params["batch_size"])
    model = RetinaModel.RetinaModel(
        tile_size=TILE_SIZE,
        architecture="retinanet",
        trainable_backbone_layers=int(params["trainable_layers"]),
        nms_thresh=float(params["nms_thresh"]),
    )
    model.detector.proposal_matcher = det_utils.Matcher(
        float(params["fg_iou"]), float(params["fg_iou"]) - 0.1, allow_low_quality_matches=True
    )
    experiment = RetinaExperiment.RetinaExperiment(
        model,
        dataset,
        epochs=RODADAS * EPOCAS_LOCAIS,
        learning_rate=float(params["learning_rate"]),
        momentum=float(params["momentum"]),
        weight_decay=float(params["weight_decay"]),
        warmup_steps=int(params["warmup_steps"]),
        grad_clip=float(params["grad_clip"]),
        merge_nms=float(params["merge_nms"]),
        score_threshold=SCORE_THRESHOLD,
        eval_iou=EVAL_IOU,
        model_path=model_path,
    )
    return model, experiment


def chaves_batchnorm(modelo):
    """Entradas do state_dict que pertencem a camadas BatchNorm."""
    chaves = set()
    for nome, modulo in modelo.named_modules():
        if isinstance(modulo, nn.modules.batchnorm._BatchNorm):
            for sufixo in modulo.state_dict().keys():
                chaves.add(f"{nome}.{sufixo}" if nome else sufixo)
    return chaves


def copiar_estado(modelo):
    return OrderedDict((k, v.detach().to("cpu", copy=True)) for k, v in modelo.state_dict().items())


# ##################################################################
# Clientes
# ##################################################################
def lamina(nome):
    achado = re.match(r"(S\d+)", nome)
    return achado.group(1) if achado else nome


def repartir_clientes(particoes, n, modo, semente):
    """{split: [nomes do cliente 0, ...]} e a descricao da divisao."""
    if modo == "lamina":
        laminas = sorted(
            {lamina(x) for nomes in particoes.values() for x in nomes},
            key=lambda l: (len(l), l),
        )
        if n > len(laminas):
            raise RetinaError(
                f"particao por lamina com {n} clientes, mas so ha {len(laminas)} laminas; "
                "use RETINA_FL_PARTICAO=iid ou menos clientes"
            )
        por_lamina = Counter(lamina(x) for x in particoes["train"])
        carga = [0] * n
        dono = {}
        # maior lamina primeiro, sempre para o cliente mais leve
        for nome in sorted(laminas, key=lambda l: (-por_lamina[l], len(l), l)):
            cliente = int(np.argmin(carga))
            dono[nome] = cliente
            carga[cliente] += por_lamina[nome]
        divisao = {
            split: [[x for x in nomes if dono[lamina(x)] == i] for i in range(n)]
            for split, nomes in particoes.items()
        }
        descricao = {
            i: sorted((l for l, c in dono.items() if c == i), key=lambda l: (len(l), l))
            for i in range(n)
        }
        return divisao, descricao
    if modo == "iid":
        sorteio = np.random.default_rng(semente)
        divisao = {}
        for split, nomes in particoes.items():
            embaralhados = list(nomes)
            sorteio.shuffle(embaralhados)
            divisao[split] = [embaralhados[i::n] for i in range(n)]
        return divisao, {i: ["iid"] for i in range(n)}
    raise RetinaError(f"RETINA_FL_PARTICAO desconhecida: {modo} (use lamina ou iid)")


class Cliente:
    def __init__(self, indice, nomes, dataset, comuns):
        self.indice = indice
        self.nomes = nomes
        self.n_treino = len(nomes["train"])
        self.treino = RetinaDataset.RetinaTorchDataset(
            nomes["train"], treinando=True, **{**comuns, "seed": SEED + 1 + indice}
        )
        self.validacao = RetinaDataset.RetinaTorchDataset(nomes["validation"], **comuns)
        self.teste = RetinaDataset.RetinaTorchDataset(nomes["test"], **comuns)
        self.dataset = dataset
        self.estado_bn = None  # FedBN

    def dataloader(self, rodada):
        gerador = torch.Generator()
        gerador.manual_seed(SEED * 1000 + rodada * 100 + self.indice)
        return DataLoader(
            self.treino,
            batch_size=self.dataset.batch_size,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
            collate_fn=RetinaDataset.juntar_lote,
            generator=gerador,
        )


# ##################################################################
# Taxa de aprendizado: aquecimento + cosseno sobre o treino todo
# ##################################################################
def fator_lr(progresso, aquecimento):
    if progresso < aquecimento:
        return 0.001 + (1 - 0.001) * progresso / aquecimento
    resto = min(1.0, (progresso - aquecimento) / max(1e-12, 1 - aquecimento))
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * resto))


# ##################################################################
# Agregacao (servidor)
# ##################################################################
def coeficiente_fednova(passos, momentum):
    """a_i do FedNova para SGD com momentum (Wang et al. 2020, eq. do apendice)."""
    if passos <= 0:
        return 1.0
    if momentum <= 0:
        return float(passos)
    rho = float(momentum)
    return (passos - rho * (1 - rho ** passos) / (1 - rho)) / (1 - rho)


def agregar(estrategia, estado_global, resultados, chaves_enviadas, chaves_parametro):
    """Novo estado global a partir dos estados locais dos clientes."""
    total = float(sum(r["n_treino"] for r in resultados))
    pesos = [r["n_treino"] / total for r in resultados]
    novo = OrderedDict(estado_global)
    if estrategia == "fednova":
        a = [r["a_fednova"] for r in resultados]
        tau_efetivo = sum(p * ai for p, ai in zip(pesos, a))
    for chave in chaves_enviadas:
        atual = estado_global[chave]
        locais = [r["estado"][chave] for r in resultados]
        if not atual.is_floating_point():
            # contadores (num_batches_tracked): maior valor
            novo[chave] = torch.stack(locais).max(dim=0).values
            continue
        if estrategia == "fednova" and chave in chaves_parametro:
            direcao = torch.zeros_like(atual)
            for p, ai, local in zip(pesos, a, locais):
                direcao.add_((atual - local) / ai, alpha=p)
            novo[chave] = atual - tau_efetivo * direcao
        else:
            media = torch.zeros_like(atual)
            for p, local in zip(pesos, locais):
                media.add_(local, alpha=p)
            novo[chave] = media
    return novo


