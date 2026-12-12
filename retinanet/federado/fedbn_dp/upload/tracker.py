"""Tracker de custo computacional e de comunicacao (todos os experimentos).

Mede, por cliente e por rodada:
  - tempo de treino local (wall-clock), total e por epoca;
  - pico de memoria da GPU (alocada e reservada pelo PyTorch) e de RAM do
    processo;
  - energia da GPU: contador de energia da NVML (o mesmo que o nvidia-smi
    le); sem ele, integra a potencia amostrada (NVML ou nvidia-smi);
  - volume de comunicacao: bytes do modelo baixados e enviados.
No servidor:
  - tempo e pico de memoria da agregacao por rodada;
  - escalabilidade: tempo de agregacao com N=5 e N=10 clientes.
No run inteiro, se o CodeCarbon estiver instalado: energia total
(CPU + GPU + RAM) e emissoes estimadas.

Saidas em OUTPUT_DIR/tracker/: clientes.csv, clientes_epocas.csv,
servidor.csv, escalabilidade.csv, resumo.json (e o emissions.csv do
CodeCarbon). retinanet/ferramentas/pareto.py junta os resumo.json de
varios experimentos numa tabela e no grafico de Pareto
(mAP x custo total de comunicacao).

Nada aqui pode derrubar o treino: toda medicao que falha vira NaN e um
aviso no log.

Limitacoes:
  - a simulacao roda os clientes em sequencia num processo so: a RAM e a
    do processo (inclui o cache de imagens compartilhado); a VRAM e a do
    PyTorch, que e a do cliente (o pico e zerado antes de cada janela);
  - numa fatia MIG a NVML nao informa energia nem potencia: fica NaN;
  - a energia por janela e so a da GPU; CPU e RAM so entram no total do
    CodeCarbon.
"""
import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path

import torch

from fl_common import OUTPUT_DIR, append_csv, log

try:
    import psutil
except ImportError:  # pragma: no cover - o requirements instala
    psutil = None

NAN = float("nan")
MIB = 1024 ** 2


def bytes_do_estado(estado, chaves=None):
    """Bytes de um state_dict (ou de parte dele) como trafega: fp32, sem compressao."""
    chaves = estado.keys() if chaves is None else chaves
    return int(sum(estado[k].numel() * estado[k].element_size() for k in chaves))


# ##################################################################
# Energia e potencia da GPU
# ##################################################################
class _GPU:
    """Acesso a energia/potencia da GPU usada pelo PyTorch."""

    def __init__(self):
        self.nvml = None
        self.handle = None
        self.tem_energia = False
        self.tem_potencia = False
        self.fonte = "indisponivel"
        if not torch.cuda.is_available():
            return
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nvml = pynvml
            self.handle = self._handle_da_gpu_do_torch(pynvml)
            try:
                pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
                self.tem_energia = True
                self.fonte = "nvml-contador"
            except Exception:
                pass
            try:
                pynvml.nvmlDeviceGetPowerUsage(self.handle)
                self.tem_potencia = True
                if not self.tem_energia:
                    self.fonte = "nvml-potencia"
            except Exception:
                pass
        except Exception as erro:
            log(f"tracker > NVML indisponivel ({type(erro).__name__}: {erro})")
        if not (self.tem_energia or self.tem_potencia) and self._nvidia_smi() is not None:
            self.tem_potencia = True
            self.fonte = "nvidia-smi"
        log(f"tracker > energia da GPU: fonte={self.fonte}")

    @staticmethod
    def _handle_da_gpu_do_torch(pynvml):
        # A NVML ignora CUDA_VISIBLE_DEVICES: casa pelo UUID que o torch ve.
        uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        if uuid is not None:
            for prefixo in ("GPU-", "MIG-", ""):
                try:
                    return pynvml.nvmlDeviceGetHandleByUUID(f"{prefixo}{uuid}")
                except Exception:
                    continue
        return pynvml.nvmlDeviceGetHandleByIndex(0)

    def energia_mj(self):
        if not self.tem_energia:
            return None
        try:
            return float(self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle))
        except Exception:
            return None

    def potencia_w(self):
        if self.fonte == "nvidia-smi":
            return self._nvidia_smi()
        if not self.tem_potencia:
            return None
        try:
            return self.nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
        except Exception:
            return None

    @staticmethod
    def _nvidia_smi():
        try:
            saida = subprocess.run(
                ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-i", "0"],
                capture_output=True, text=True, timeout=5,
            )
            return float(saida.stdout.strip().splitlines()[0])
        except Exception:
            return None


_gpu = None


def gpu():
    global _gpu
    if _gpu is None:
        _gpu = _GPU()
    return _gpu


# ##################################################################
# Janela de medicao
# ##################################################################
class Medidor:
    """`with Medidor() as m:` mede tempo, picos de memoria e energia da janela.

    Depois do bloco, `m.resultado` tem:
      tempo_s, pico_vram_alocada_mib, pico_vram_reservada_mib,
      ram_inicio_mib, pico_ram_mib, delta_ram_mib,
      energia_gpu_j, potencia_media_w, fonte_energia
    """

    def __init__(self, intervalo=0.25):
        self.intervalo = intervalo
        self.resultado = {}
        self._parar = threading.Event()
        self._thread = None
        self._pico_rss = 0
        self._energia_integrada_j = 0.0
        self._amostras_potencia = 0

    def _rss(self):
        """RAM do processo; com workers do DataLoader, soma a dos filhos.

        Os workers herdam do processo principal (fork) o cache de imagens
        e o compartilham sem copiar. Somar o RSS contaria esse cache uma
        vez por worker, entao com filhos vivos usa o PSS (memoria
        compartilhada dividida entre quem a usa), quando o SO informa.
        """
        if psutil is None:
            return 0
        try:
            processo = psutil.Process(os.getpid())
            filhos = processo.children(recursive=True)
            if not filhos:
                return processo.memory_info().rss
            total = 0
            for p in [processo] + filhos:
                try:
                    info = p.memory_full_info()
                    total += getattr(info, "pss", info.rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            return total
        except Exception:
            return 0

    def _amostrar(self):
        anterior = time.perf_counter()
        integrar = gpu().energia_mj() is None and gpu().tem_potencia
        while not self._parar.wait(self.intervalo):
            self._pico_rss = max(self._pico_rss, self._rss())
            if integrar:
                agora = time.perf_counter()
                potencia = gpu().potencia_w()
                if potencia is not None:
                    self._energia_integrada_j += potencia * (agora - anterior)
                    self._amostras_potencia += 1
                anterior = agora

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._rss_inicio = self._rss()
        self._pico_rss = self._rss_inicio
        self._energia_inicio = gpu().energia_mj()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._amostrar, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, tipo, valor, tb):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tempo = time.perf_counter() - self._t0
        self._parar.set()
        self._thread.join(timeout=5)
        self._pico_rss = max(self._pico_rss, self._rss())

        energia_fim = gpu().energia_mj()
        if self._energia_inicio is not None and energia_fim is not None:
            energia = (energia_fim - self._energia_inicio) / 1000.0
        elif self._amostras_potencia:
            energia = self._energia_integrada_j
        else:
            energia = NAN
        cuda = torch.cuda.is_available()
        self.resultado = {
            "tempo_s": tempo,
            "pico_vram_alocada_mib": torch.cuda.max_memory_allocated() / MIB if cuda else NAN,
            "pico_vram_reservada_mib": torch.cuda.max_memory_reserved() / MIB if cuda else NAN,
            "ram_inicio_mib": self._rss_inicio / MIB if psutil else NAN,
            "pico_ram_mib": self._pico_rss / MIB if psutil else NAN,
            "delta_ram_mib": (self._pico_rss - self._rss_inicio) / MIB if psutil else NAN,
            "energia_gpu_j": energia,
            "potencia_media_w": energia / tempo if tempo > 0 and not math.isnan(energia) else NAN,
            "fonte_energia": gpu().fonte,
        }
        return False


# ##################################################################
# CodeCarbon (opcional, run inteiro)
# ##################################################################
class CodeCarbon:
    def __init__(self, pasta):
        self.tracker = None
        self._t0 = time.time()
        if os.getenv("RETINA_CODECARBON", "1") == "0":
            log("tracker > CodeCarbon desligado (RETINA_CODECARBON=0)")
            return
        try:
            from codecarbon import OfflineEmissionsTracker

            self.tracker = OfflineEmissionsTracker(
                country_iso_code=os.getenv("RETINA_CODECARBON_PAIS", "BRA"),
                output_dir=str(pasta),
                log_level="error",
                save_to_file=True,
            )
            self.tracker.start()
            log("tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)")
        except Exception as erro:
            self.tracker = None
            log(f"tracker > CodeCarbon indisponivel ({type(erro).__name__}: {erro})")

    def parar(self):
        if self.tracker is None:
            return {}
        import logging

        # O stop() da CodeCarbon (3.3.x) tem @suppress(Exception): se algo
        # falha la dentro ele so registra um WARNING e devolve None, sem
        # final_emissions_data. Com log_level="error" esse aviso sumia;
        # aqui ele aparece no log para sabermos o motivo.
        registro = logging.getLogger("codecarbon")
        nivel = registro.level
        registro.setLevel(logging.WARNING)
        emissoes = None
        try:
            emissoes = self.tracker.stop()
        except Exception as erro:  # noqa: BLE001
            log(f"tracker > CodeCarbon: erro no stop ({type(erro).__name__}: {erro})")
        finally:
            registro.setLevel(nivel)

        dados = getattr(self.tracker, "final_emissions_data", None)
        if dados is not None:
            return {
                "codecarbon_energia_total_kwh": float(dados.energy_consumed),
                "codecarbon_energia_cpu_kwh": float(dados.cpu_energy),
                "codecarbon_energia_gpu_kwh": float(dados.gpu_energy),
                "codecarbon_energia_ram_kwh": float(dados.ram_energy),
                "codecarbon_emissoes_kgco2eq": float(emissoes or 0.0),
                "codecarbon_duracao_s": float(dados.duration),
            }

        # Plano B: os totais que a CodeCarbon acumula a cada medicao
        # periodica (15 s). Perde no maximo o ultimo intervalo.
        try:
            t = self.tracker
            resumo = {
                "codecarbon_energia_total_kwh": float(t._total_energy.kWh),
                "codecarbon_energia_cpu_kwh": float(t._total_cpu_energy.kWh),
                "codecarbon_energia_gpu_kwh": float(t._total_gpu_energy.kWh),
                "codecarbon_energia_ram_kwh": float(t._total_ram_energy.kWh),
                "codecarbon_duracao_s": float(time.time() - self._t0),
                "codecarbon_parcial": True,
            }
            if getattr(t, "_total_emissions", 0.0):
                resumo["codecarbon_emissoes_kgco2eq"] = float(t._total_emissions)
            log(
                "tracker > CodeCarbon nao fechou o run (ver o aviso acima); usando os "
                f"totais acumulados: {resumo['codecarbon_energia_total_kwh']:.3f} kWh"
            )
            return resumo
        except Exception as erro:  # noqa: BLE001
            log(f"tracker > CodeCarbon falhou ao parar ({type(erro).__name__}: {erro})")
            return {}


# ##################################################################
# Registro
# ##################################################################
class Rastreador:
    def __init__(self, meta, pasta=None):
        self.pasta = Path(pasta or OUTPUT_DIR / "tracker")
        self.pasta.mkdir(parents=True, exist_ok=True)
        self.meta = dict(meta)
        self.clientes = []
        self.servidor = []
        self.escalabilidade = []
        gpu()
        self.codecarbon = CodeCarbon(self.pasta)
        self._t0 = time.time()
        log(f"tracker > saidas em {self.pasta}")

    def _gravar(self, arquivo, linha):
        try:
            append_csv(self.pasta / arquivo, linha)
        except Exception as erro:
            log(f"tracker > nao consegui gravar {arquivo} ({type(erro).__name__}: {erro})")

    def cliente(self, linha):
        self.clientes.append(linha)
        self._gravar("clientes.csv", linha)
        log(
            f"tracker > rodada {linha['rodada']} cliente {linha['cliente']}: "
            f"treino={linha['tempo_treino_s']:.1f}s ({linha['tempo_por_epoca_s']:.1f}s/epoca), "
            f"VRAM pico={linha['pico_vram_alocada_mib']:.0f} MiB, RAM pico={linha['pico_ram_mib']:.0f} MiB, "
            f"energia GPU={linha['energia_gpu_j']:.0f} J, download={linha['download_mb']:.1f} MB, "
            f"upload={linha['upload_mb']:.1f} MB"
        )

    def epoca(self, linha):
        self._gravar("clientes_epocas.csv", linha)

    def agregacao(self, linha):
        self.servidor.append(linha)
        self._gravar("servidor.csv", linha)
        log(
            f"tracker > rodada {linha['rodada']} servidor: agregacao={linha['tempo_agregacao_s']:.2f}s, "
            f"RAM pico={linha['pico_ram_mib']:.0f} MiB (+{linha['delta_ram_mib']:.0f}; "
            f"modelos em memoria={linha['memoria_modelos_mib']:.0f} MiB), "
            f"comunicacao acumulada={linha['comunicacao_acumulada_gb']:.2f} GB"
        )

    def escala(self, linha):
        self.escalabilidade.append(linha)
        self._gravar("escalabilidade.csv", linha)
        log(
            f"tracker > escalabilidade N={linha['n_clientes']}: agregacao="
            f"{linha['tempo_agregacao_medio_s']:.3f}s +- {linha['tempo_agregacao_desvio_s']:.3f}s, "
            f"RAM +{linha['delta_ram_mib']:.0f} MiB (modelos em memoria={linha['memoria_modelos_mib']:.0f} MiB)"
        )

    # --------------------------------------------------------------
    @staticmethod
    def _soma(linhas, chave):
        valores = [l[chave] for l in linhas if not math.isnan(float(l[chave]))]
        return float(sum(valores)) if valores else NAN

    @staticmethod
    def _maximo(linhas, chave):
        valores = [l[chave] for l in linhas if not math.isnan(float(l[chave]))]
        return float(max(valores)) if valores else NAN

    def finalizar(self, metricas_teste, extras=None):
        """Grava resumo.json e loga a tabela final."""
        c, s = self.clientes, self.servidor
        download = self._soma(c, "download_bytes")
        upload = self._soma(c, "upload_bytes")
        resumo = {
            **self.meta,
            "duracao_total_s": time.time() - self._t0,
            "comunicacao_download_gb": download / 1e9,
            "comunicacao_upload_gb": upload / 1e9,
            "comunicacao_total_gb": (download + upload) / 1e9,
            "tempo_treino_clientes_total_s": self._soma(c, "tempo_treino_s"),
            "tempo_treino_cliente_rodada_medio_s": self._soma(c, "tempo_treino_s") / max(1, len(c)),
            "tempo_por_epoca_medio_s": self._soma(c, "tempo_por_epoca_s") / max(1, len(c)),
            "pico_vram_cliente_mib": self._maximo(c, "pico_vram_alocada_mib"),
            "pico_vram_reservada_cliente_mib": self._maximo(c, "pico_vram_reservada_mib"),
            "pico_ram_cliente_mib": self._maximo(c, "pico_ram_mib"),
            "energia_gpu_clientes_total_wh": self._soma(c, "energia_gpu_j") / 3600.0,
            "tempo_agregacao_total_s": self._soma(s, "tempo_agregacao_s"),
            "tempo_agregacao_medio_s": self._soma(s, "tempo_agregacao_s") / max(1, len(s)),
            "pico_ram_agregacao_mib": self._maximo(s, "pico_ram_mib"),
            "delta_ram_agregacao_mib": self._maximo(s, "delta_ram_mib"),
            "memoria_modelos_agregacao_mib": self._maximo(s, "memoria_modelos_mib"),
            "escalabilidade": {
                str(l["n_clientes"]): l["tempo_agregacao_medio_s"] for l in self.escalabilidade
            },
            "fonte_energia_gpu": gpu().fonte,
            "metricas_teste": metricas_teste,
            **(extras or {}),
        }
        resumo.update(self.codecarbon.parar())
        with open(self.pasta / "resumo.json", "w") as arquivo:
            json.dump(resumo, arquivo, indent=2, default=float)

        log("tracker > ===== resumo de custo =====")
        linhas = [
            ("parametros do modelo", f"{resumo.get('parametros_modelo', 0):,}"),
            ("tamanho do modelo (fp32)", f"{resumo.get('tamanho_modelo_mb', NAN):.1f} MB"),
            ("comunicacao total", f"{resumo['comunicacao_total_gb']:.2f} GB "
             f"(download {resumo['comunicacao_download_gb']:.2f} + upload {resumo['comunicacao_upload_gb']:.2f})"),
            ("treino local medio por cliente/rodada", f"{resumo['tempo_treino_cliente_rodada_medio_s']:.1f} s"),
            ("tempo medio por epoca local", f"{resumo['tempo_por_epoca_medio_s']:.1f} s"),
            ("pico de VRAM num cliente", f"{resumo['pico_vram_cliente_mib']:.0f} MiB"),
            ("pico de RAM (processo)", f"{resumo['pico_ram_cliente_mib']:.0f} MiB"),
            ("energia da GPU nos clientes", f"{resumo['energia_gpu_clientes_total_wh']:.1f} Wh ({resumo['fonte_energia_gpu']})"),
            ("agregacao media por rodada", f"{resumo['tempo_agregacao_medio_s']:.2f} s"),
            ("pico de RAM na agregacao", f"+{resumo['delta_ram_agregacao_mib']:.0f} MiB medidos; "
             f"{resumo['memoria_modelos_agregacao_mib']:.0f} MiB de modelos (N recebidos + global + novo)"),
            ("escalabilidade (N: s)", ", ".join(f"{n}: {t:.3f}" for n, t in resumo["escalabilidade"].items())),
        ]
        if "codecarbon_energia_total_kwh" in resumo:
            linhas.append(("CodeCarbon (run inteiro)",
                           f"{resumo['codecarbon_energia_total_kwh']:.3f} kWh, "
                           f"{resumo.get('codecarbon_emissoes_kgco2eq', float('nan')):.3f} kgCO2eq"))
        for nome, valor in linhas:
            log(f"tracker > | {nome} | {valor} |")
        return resumo
