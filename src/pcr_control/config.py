"""Configuração central do projeto: a FONTE ÚNICA dos parâmetros que você ajusta (tolerância de cada fase, tempos, rede, shield, planta lenta).

Ordem de busca do arquivo: --config <arquivo> (nos comandos)  >  variável de ambiente PCR_CONFIG  >  ./config.yaml (pasta onde você roda)  >
config.yaml na raiz do projeto  >  valores internos abaixo (idênticos aos que o código usava antes). O arquivo pode ser PARCIAL: o que faltar vem dos valores internos.

Não exige PyYAML: se ele não estiver instalado, usa um leitor simples embutido (chaves aninhadas, números, textos, listas [a, b, c] e comentários com #).
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

DEFAULTS: Dict[str, Any] = {
    # conjuntos de tolerância (desnaturação, anelamento, extensão) chamados pelo nome em --tolerancias
    "tolerancias_nomeadas": {"atuais": [1.3, 1.5, 1.5], "nominais": [1.0, 1.0, 1.2], "finais": [1.0, 1.0, 1.5]},
    "pcr_profile": {
        "temp_estabilizacao": 25.0, "tolerancia_estabilizacao_c": 2.0, "tempo_estabilizacao_s": 20.0,
        "temp_desnaturacao": 95.0, "tolerancia_desnaturacao_c": 1.3, "tempo_hold_desnaturacao_s": 30.0, "tempo_max_desnaturacao_s": 1200.0,
        "temp_anelamento": 55.0, "tolerancia_anelamento_c": 1.5, "tempo_hold_anelamento_s": 30.0, "tempo_max_anelamento_s": 1300.0,
        "temp_extensao": 72.0, "tolerancia_extensao_c": 1.5, "tempo_hold_extensao_s": 30.0, "tempo_max_extensao_s": 1200.0,
    },
    "thermal_model": {"Tamb": 26.19, "alpha": 0.00245, "beta_heat": 0.3637, "beta_cool": 0.0862, "dt": 1.0, "noise_std": 0.05},
    "dead_time": {"L_heat_s": 6.59, "L_cool_s": 13.0},
    "domain_randomization": {"alpha_min": 0.0020, "alpha_max": 0.0038},
    "safety_shield": {"temp_max_absoluta": 98.0, "u_emergencia": -0.5, "delta_u_max": 0.25, "margem_previsao": 0.8},
    "rede_simulada": {"atraso_min_s": 1.0, "atraso_max_s": 3.5, "prob_perda": 0.3},
}

_CONFIG: Optional[Dict[str, Any]] = None
_ORIGEM = "valores internos (sem config.yaml)"


# ---------------------------------------------------------------- leitor simples de YAML
def _sem_comentario(linha: str) -> str:
    aspas = None
    for i, c in enumerate(linha):
        if c in "\"'" and (i == 0 or linha[i - 1] != "\\"):
            aspas = None if aspas == c else (aspas or c)
        elif c == "#" and aspas is None:
            return linha[:i]
    return linha


def _valor(txt: str) -> Any:
    t = txt.strip()
    if t in ("null", "~", "None", ""):
        return None
    if t.lower() in ("true", "false"):
        return t.lower() == "true"
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        return t[1:-1]
    if t.startswith("[") and t.endswith("]"):
        return [_valor(x) for x in t[1:-1].split(",") if x.strip() != ""]
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        return t


def parse_yaml_simples(texto: str) -> Dict[str, Any]:
    raiz: Dict[str, Any] = {}
    pilha = [(-1, raiz)]
    for linha in texto.splitlines():
        s = _sem_comentario(linha).rstrip()
        if not s.strip():
            continue
        ind = len(s) - len(s.lstrip(" "))
        chave, _, resto = s.strip().partition(":")
        while pilha and ind <= pilha[-1][0]:
            pilha.pop()
        pai = pilha[-1][1]
        if resto.strip() == "":
            novo: Dict[str, Any] = {}
            pai[chave.strip()] = novo
            pilha.append((ind, novo))
        else:
            pai[chave.strip()] = _valor(resto)
    return raiz


def _ler_arquivo(caminho: Path) -> Dict[str, Any]:
    texto = caminho.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
    except ImportError:
        return parse_yaml_simples(texto)
    dados = yaml.safe_load(texto)
    return dados if isinstance(dados, dict) else {}


def _mesclar(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _mesclar(base[k], v)
        elif v is not None:
            base[k] = v
    return base


def _achar_arquivo(caminho: Optional[str]) -> Optional[Path]:
    if caminho:
        p = Path(caminho)
        if not p.exists():
            raise FileNotFoundError(f"arquivo de configuração não encontrado: {caminho}")
        return p
    cands = []
    if os.environ.get("PCR_CONFIG"):
        cands.append(Path(os.environ["PCR_CONFIG"]))
    cands += [Path.cwd() / "config.yaml", Path(__file__).resolve().parents[2] / "config.yaml"]
    return next((c for c in cands if c.exists()), None)


# ---------------------------------------------------------------- interface pública
def carregar_config(caminho: Optional[str] = None) -> Dict[str, Any]:
    global _CONFIG, _ORIGEM
    cfg = copy.deepcopy(DEFAULTS)
    arq = _achar_arquivo(caminho)
    if arq is not None:
        _mesclar(cfg, _ler_arquivo(arq))
        _ORIGEM = str(arq.resolve())
    else:
        _ORIGEM = "valores internos (sem config.yaml)"
    _CONFIG = cfg
    return cfg


def definir_config(caminho: Optional[str]) -> Dict[str, Any]:
    """Usada pelos comandos --config: carrega e passa a valer para todo o processo."""
    return carregar_config(caminho)


def obter_config() -> Dict[str, Any]:
    return _CONFIG if _CONFIG is not None else carregar_config(None)


def descrever_config() -> str:
    obter_config()
    return _ORIGEM


def resolver_tolerancias(valor: Any = None) -> Tuple[float, float, float]:
    """(desnaturação, anelamento, extensão) em °C.

    None ou 'perfil' -> as de pcr_profile (padrão: 1,3 / 1,5 / 1,5);  'atuais' | 'nominais' | 'finais' (ou outro nome em tolerancias_nomeadas);
    três números 'd,a,e' (ex.: '1.0,1.0,2.0') ou uma tupla/lista de 3 números.
    """
    cfg = obter_config()
    if valor is None or (isinstance(valor, str) and valor.strip().lower() in ("perfil", "config")):
        p = cfg["pcr_profile"]
        return (float(p["tolerancia_desnaturacao_c"]), float(p["tolerancia_anelamento_c"]), float(p["tolerancia_extensao_c"]))
    if isinstance(valor, (tuple, list)):
        if len(valor) != 3:
            raise ValueError("tolerâncias: forneça 3 valores (desnaturação, anelamento, extensão)")
        return (float(valor[0]), float(valor[1]), float(valor[2]))
    nome = str(valor).strip().lower()
    nomeadas = {k.lower(): v for k, v in cfg["tolerancias_nomeadas"].items()}
    if nome in nomeadas:
        t = nomeadas[nome]
        return (float(t[0]), float(t[1]), float(t[2]))
    partes = [x for x in nome.replace(";", ",").split(",") if x.strip()]
    if len(partes) == 3:
        try:
            return (float(partes[0]), float(partes[1]), float(partes[2]))
        except ValueError:
            pass
    raise ValueError(f"tolerâncias '{valor}' inválidas: use {sorted(nomeadas)}, 'perfil' ou três números 'd,a,e' (ex.: 1.0,1.0,2.0)")
