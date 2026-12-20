"""Repete um experimento com varias sementes dentro de um unico job.

Com RETINA_SEEDS="42,43,44" o main.py chama rodar(): para cada semente,
roda o experimento num processo filho com

  RETINA_SEED=<s>            muda o treino (inicializacao das cabecas,
                             recortes aleatorios, ordem dos lotes)
  RETINA_SPLIT_SEED=42       treino/validacao/teste e lamina->cliente
                             ficam iguais em todas as sementes
  RETINA_OUTPUT_DIR=<saida>/seed_<s>

e copia o stdout do filho para o log do job e para seed_<s>/output.txt
(o resultados_artigo.py le as linhas por imagem desse arquivo).

Sementes que ja tem test_metrics.json na pasta sao puladas: se o job
cair, basta reenviar com o mesmo RETINA_SEEDS. Uma semente que falha nao
impede as seguintes; o job termina com erro se alguma falhou.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

FILHO = "RETINA_SEMENTE_FILHO"


def lista():
    texto = os.getenv("RETINA_SEEDS", "").replace(" ", "")
    return [int(x) for x in texto.split(",") if x]


def multiplas():
    """True no processo pai quando RETINA_SEEDS esta definido."""
    return os.getenv(FILHO) != "1" and bool(lista())


def _saida_base():
    if os.getenv("RETINA_OUTPUT_DIR"):
        return Path(os.environ["RETINA_OUTPUT_DIR"])
    if os.path.isdir("/output") and os.access("/output", os.W_OK):
        return Path("/output")
    return Path(__file__).resolve().parent.parent / "output"


def _concluida(pasta):
    return (pasta / "test_metrics.json").is_file() or (pasta / "optuna/test_metrics.json").is_file()


def rodar(script):
    script = Path(script).resolve()
    base = _saida_base()
    base.mkdir(parents=True, exist_ok=True)
    sementes = lista()
    split = os.getenv("RETINA_SPLIT_SEED", "42")
    print(f"[RTN] sementes > {len(sementes)} sementes {sementes}, split fixo={split}, "
          f"saida={base}/seed_<s>", flush=True)
    resumo = []
    for k, semente in enumerate(sementes, 1):
        pasta = base / f"seed_{semente}"
        if _concluida(pasta):
            print(f"[RTN] sementes > semente {semente} ({k}/{len(sementes)}) ja concluida em "
                  f"{pasta}; pulando", flush=True)
            resumo.append({"semente": semente, "status": "ja_concluida"})
            continue
        pasta.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, FILHO: "1", "RETINA_SEED": str(semente),
               "RETINA_SPLIT_SEED": split, "RETINA_OUTPUT_DIR": str(pasta)}
        env.pop("RETINA_SEEDS", None)
        print(f"[RTN] sementes > ===== semente {semente} ({k}/{len(sementes)}) =====", flush=True)
        inicio = time.time()
        with open(pasta / "output.txt", "w") as log_filho:
            processo = subprocess.Popen(
                [sys.executable, "-u", str(script)], cwd=str(script.parent), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            assert processo.stdout is not None
            for linha in processo.stdout:
                sys.stdout.write(linha)
                log_filho.write(linha)
            codigo = processo.wait()
        duracao = time.time() - inicio
        status = "ok" if codigo == 0 and _concluida(pasta) else f"falhou (codigo {codigo})"
        print(f"[RTN] sementes > semente {semente}: {status} em {duracao / 3600:.2f} h", flush=True)
        resumo.append({"semente": semente, "status": status, "duracao_s": duracao})
        with open(base / "sementes.json", "w") as arquivo:
            json.dump(resumo, arquivo, indent=2)
    falhas = [r for r in resumo if r["status"].startswith("falhou")]
    print(f"[RTN] sementes > fim: {len(resumo) - len(falhas)}/{len(resumo)} ok", flush=True)
    raise SystemExit(1 if falhas else 0)
