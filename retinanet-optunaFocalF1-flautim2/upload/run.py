"""Atalho para jobs com o comando personalizado `python run.py`.

O ponto de entrada da Flautim 2.0 e o main.py (autodetectado). Jobs
duplicados de modelos antigos ainda chamam `python run.py`; este arquivo
so repassa a execucao para o main.py, sem mudar nada.
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "main.py"), run_name="__main__")
