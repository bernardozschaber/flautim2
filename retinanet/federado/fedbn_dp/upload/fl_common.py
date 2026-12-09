"""Utilitarios comuns do experimento, no padrao do modelo do Pedro (Flautim 2.0).

Na Flautim 1 o contexto (`fl.init()`), o log da plataforma (`fl.log`) e a
pasta de saida (`context.filesystem.output_path`) vinham da biblioteca
`flautim`. Na Flautim 2.0 nao ha biblioteca: o stdout vira o log do job
(output.txt) e os arquivos gravados em OUTPUT_DIR viram os outputs.
"""
import contextlib
import csv
import math
import os
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import torch

# A Flautim 2.0 monta o upload em /workspace e recolhe as saidas de
# /output (onde tambem grava o output.txt). Sem /output (rodando local),
# usa a pasta "output" ao lado da pasta do codigo, como o modelo do Pedro.
# RETINA_OUTPUT_DIR sobrescreve as duas.
def _pasta_saida():
    if os.getenv("RETINA_OUTPUT_DIR"):
        return Path(os.environ["RETINA_OUTPUT_DIR"])
    if os.path.isdir("/output") and os.access("/output", os.W_OK):
        return Path("/output")
    return Path(__file__).resolve().parent.parent / "output"


OUTPUT_DIR = _pasta_saida()
CODE_DIR = Path(__file__).resolve().parent


class ParametersMixin:
    """Conversao entre state_dict do modelo e lista de ndarrays (igual ao do Pedro)."""

    def get_parameters(self):
        return [v.detach().cpu().numpy() for v in self.state_dict().values()]

    def set_parameters(self, parameters):
        state_dict = OrderedDict(
            (k, torch.tensor(v)) for k, v in zip(self.state_dict().keys(), parameters)
        )
        self.load_state_dict(state_dict, strict=True)


def append_csv(path, row: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ##################################################################
# LOG E DIAGNOSTICO (antes em RetinaDataset.py, usando fl.log)
# ##################################################################
class RetinaError(RuntimeError):
    """Erro do experimento com mensagem ja explicativa.

    Existe para separar, no traceback, o que e falha conhecida e
    diagnosticada (caminho errado, CSV sem coluna, imagem ilegivel)
    do que e bug de verdade.
    """


def log(message, details="", object="", plataforma=True):
    """Escreve no stdout, que a Flautim 2.0 guarda como log do job.

    `object` e `plataforma` ficam na assinatura para o codigo da
    Flautim 1 continuar valendo; sem o log separado da plataforma, toda
    linha vai para o mesmo stdout.
    """
    linha = f"[RTN] {message}"
    if details:
        linha += f" | {details}"
    print(linha, flush=True)


def log_erro(message, excecao=None, details=""):
    """Loga uma falha com tipo, mensagem e traceback completo."""
    if excecao is not None:
        details = f"{type(excecao).__name__}: {excecao}" + (f" | {details}" if details else "")
    log(f"ERRO: {message}", details=details)
    print(traceback.format_exc(), flush=True)


@contextlib.contextmanager
def etapa(nome, object=""):
    """Marca inicio/fim/falha de uma etapa, com o tempo gasto.

    No log, toda etapa aparece como um par "INICIO x" / "OK x" — se algo
    estourar no meio, a ultima linha "INICIO" sem "OK" diz onde o run parou.
    """
    log(f"INICIO: {nome}", object=object)
    t0 = time.time()
    try:
        yield
    except Exception as ex:
        log_erro(f"FALHOU na etapa '{nome}' apos {time.time() - t0:.1f}s", ex)
        raise
    log(f"OK: {nome}", details=f"{time.time() - t0:.1f}s", object=object)


# ##################################################################
# CPU DO POD
# ##################################################################
def cpus_disponiveis():
    """CPUs que o processo pode usar de fato: cota do cgroup e afinidade.

    os.cpu_count() devolve os nucleos do no inteiro (224 na plataforma),
    mas o pod tem cota de CPU (6 nos primeiros jobs). Com 112 threads o
    kernel pausa o processo na maior parte de cada janela: a agregacao
    federada, que leva 0,05 s, passou a levar 15-110 s.
    """
    limites = []
    if hasattr(os, "sched_getaffinity"):
        limites.append(len(os.sched_getaffinity(0)))
    try:  # cgroup v2: "<cota> <periodo>" ou "max <periodo>"
        cota, periodo = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if cota != "max":
            limites.append(math.ceil(int(cota) / int(periodo)))
    except Exception:
        try:  # cgroup v1
            cota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            periodo = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if cota > 0:
                limites.append(math.ceil(cota / periodo))
        except Exception:
            pass
    return max(1, min(limites)) if limites else (os.cpu_count() or 1)


def ajustar_cpu(workers_pedido="auto"):
    """Threads do torch e workers do DataLoader a partir da cota de CPU.

    RETINA_TORCH_THREADS sobrescreve as threads. workers_pedido "auto":
    CPUs da cota - 2 (sobra para o processo principal), no maximo 8.
    Devolve (threads, workers).
    """
    cpus = cpus_disponiveis()
    antes = torch.get_num_threads()
    pedido = os.environ.get("RETINA_TORCH_THREADS", "").strip()
    threads = int(pedido) if pedido else cpus
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(threads)
    except RuntimeError:
        pass  # so pode ser definido antes de qualquer trabalho paralelo
    log(f"rtn/run > threads do torch: {antes} -> {torch.get_num_threads()}"
        + (" (RETINA_TORCH_THREADS)" if pedido else f" (cota de CPU do pod: {cpus})"))

    automatico = str(workers_pedido).strip().lower() in ("", "auto")
    workers = min(8, max(0, cpus - 2)) if automatico else max(0, int(workers_pedido))
    log(f"rtn/run > workers do DataLoader de treino: {workers}"
        + (" (auto: CPUs da cota - 2, max 8)" if automatico else " (RETINA_NUM_WORKERS)"))
    return threads, workers
