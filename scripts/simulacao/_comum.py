"""Funções comuns das simulações: um episódio de PPO ou de PID no MESMO ambiente (3 variáveis / 1 ação, shield clamp_only,
tolerâncias finais, 1 ciclo, partida fria), em qualquer nível de planta (recal / treino / pessimista) e qualquer rede (A-E).

O ambiente é o mesmo do `cli simular`/bancada (`criar_env_3var_1acao`): o PID enxerga a MESMA leitura que a rede (depois da fila do sensor)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from pcr_control.config import definir_config  # noqa: E402

if (RAIZ / "config.yaml").exists():
    definir_config(str(RAIZ / "config.yaml"))

from pcr_control.cli import perfil_pcr  # noqa: E402
from pcr_control.obs3var import criar_env_3var_1acao  # noqa: E402
from pcr_control.cenarios import NIVEIS, PlantaB, PlantaComRedeFixa  # noqa: E402
from pcr_control.pid import PIDController  # noqa: E402
from pcr_control.politica_numpy import PoliticaNumpy  # noqa: E402

TOL = (1.0, 1.0, 1.5)                      # tolerâncias finais (desnaturação, anelamento, extensão)
PATAMARES = (95.0, 55.0, 72.0)
REDES = "ABCDE"
_politicas: Dict[str, PoliticaNumpy] = {}


def faixas_de(nivel: Any) -> Dict[str, Any]:
    """`nivel`: nome de um nível de cenarios.NIVEIS, um dict de faixas ou um JSON (texto ou arquivo) com faixas."""
    if isinstance(nivel, dict):
        return {k: tuple(v) for k, v in nivel.items()}
    if nivel in NIVEIS:
        return NIVEIS[nivel]
    texto = Path(nivel).read_text() if Path(str(nivel)).exists() else str(nivel)
    return {k: tuple(v) for k, v in json.loads(texto).items()}


def criar_ambiente(nivel: Any, rede: str, semente: int, obs_modo: str = "19mais3v") -> Any:
    base = PlantaB(faixas=faixas_de(nivel), p_inicio_quente=0.0, semente=semente)
    planta = PlantaComRedeFixa(base, rede, semente=semente)
    return criar_env_3var_1acao(planta, perfil_pcr(1, TOL), "clamp_only", dt=1.0, filtro_mediano=3, tolerancias=TOL, semente=semente, obs_modo=obs_modo)


def _rodar(env: Any, semente: int, agir: Callable[[Any], float], max_passos: int = 3000) -> Dict[str, Any]:
    obs, _ = env.reset(seed=semente)
    infos = []
    info: Dict[str, Any] = {}
    for _ in range(max_passos):
        obs, _r, te, tr, info = env.step(np.array([float(agir(obs))], dtype=np.float32))
        infos.append(info)
        if te or tr:
            break
    fases = [str(x["fase_nome"]) for x in infos]
    return dict(ok=bool(info.get("sucesso")), passos=len(infos), dur_an=sum(f.startswith("anelamento") for f in fases),
                resets=int(sum(1 for x in infos if x.get("reset_hold"))), emergencia=bool(info.get("emergencia")))


def episodio_ppo(modelo_zip: str, nivel: Any, rede: str, semente: int) -> Dict[str, Any]:
    pol = _politicas.get(modelo_zip) or _politicas.setdefault(modelo_zip, PoliticaNumpy(modelo_zip))
    obs_modo = "19mais3v_fase" if pol.n_entradas == 25 else "19mais3v"     # modelo com memória de fase vê 25 números
    return _rodar(criar_ambiente(nivel, rede, semente, obs_modo), semente, pol.prever)


class PIDPorPatamar:
    """Ganhos {setpoint: (kp, ki, kd)}; o conjunto vale enquanto o setpoint da fase for o mais próximo."""

    def __init__(self, env: Any, ganhos: Dict[float, Tuple[float, float, float]]) -> None:
        self.env, self.g = env, ganhos
        self.pid = PIDController(*ganhos[55.0])
        self._sp: Optional[float] = None

    def __call__(self, _obs: Any = None) -> float:
        b = self.env.unwrapped
        sp = float(b.setpoint_atual)
        if self._sp is None or abs(sp - self._sp) > 1e-9:
            k = min(self.g, key=lambda x: abs(x - sp))
            self.pid.kp, self.pid.ki, self.pid.kd = self.g[k]
            self._sp = sp
        return self.pid.calcular(getattr(b, "_temp_vis", b.temp_atual), sp, b.dt_efetivo)


def ganhos_1c(kp: float, ki: float, kd: float) -> Dict[float, Tuple[float, float, float]]:
    return {p: (kp, ki, kd) for p in PATAMARES}


def ganhos_de_json(d: Dict[str, Any]) -> Dict[float, Tuple[float, float, float]]:
    return {float(k): tuple(v) for k, v in d.items()}


def episodio_pid(ganhos: Dict[float, Tuple[float, float, float]], nivel: Any, rede: str, semente: int) -> Dict[str, Any]:
    env = criar_ambiente(nivel, rede, semente)
    return _rodar(env, semente, PIDPorPatamar(env, ganhos))
