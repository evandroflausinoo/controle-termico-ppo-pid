"""Ambiente de 3 variáveis / 1 ação (observação de 24 entradas), usado pelo CLI e pelas simulações.

A observação de 24 números = os 19 ORIGINAIS (6 de temperatura/erro/alvo/velocidade + os 13 últimos comandos), INTACTOS, mais 5 resumos da
potência que a ponte H REALMENTE aplicou e do estado do cooler (a telemetria da rede). A rede decide só a potência da Peltier; o cooler
continua ligando pela regra do firmware (u < -0,3).

IMPORTANTE: o ambiente lê `u_aplicado_ultimo` e `cooler_ultimo` DA PLANTA e, se ela não os tiver, usa 0,0 sem avisar. Por isso a planta precisa
estar envolvida por `PlantaComRede` (no cenário A ela não degrada nada; só expõe a potência aplicada e o cooler): é o que `planta_com_telemetria`
garante.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

from pcr_control.env_3var import AcaoUnica, TermocicladorEnv2Acoes
from pcr_control.planta_bancada import PlantaComRede
from pcr_control.safety_shield import SafetyShield, ShieldedEnv

OBS_3VAR = 24
OBS_3VAR_FASE = 25           # 24 + tempo na fase atual / 600 s (memória de fase; modelos de 1 ação)
HISTORICO_3VAR = 40          # os buffers guardam 40 s; a observação usa os 13 últimos comandos e resumos de até 25 s


def planta_com_telemetria(planta: Any, semente: int = 0) -> Any:
    """Garante que a planta exponha a potência aplicada e o cooler. Já é um PlantaComRede (cenário B): devolve igual."""
    if isinstance(planta, PlantaComRede):
        return planta
    return PlantaComRede(planta, p_rede=0.0, semente=semente)       # p_rede = 0: sem degradação; só expõe u_aplicado_ultimo e cooler_ultimo


def montar_base_3var(planta: Any, perfil: Optional[list], dt: float = 1.0, filtro_mediano: int = 3,
                     tolerancias: Optional[Tuple[float, float, float]] = None, obs_modo: str = "19mais3v") -> Any:
    """AcaoUnica(TermocicladorEnv2Acoes): a rede só escolhe u; o cooler fica com a regra do firmware."""
    base = TermocicladorEnv2Acoes(planta, perfil=perfil, historico=HISTORICO_3VAR, obs_modo=obs_modo, penalidade_cruzada=0.0, custo_cooler=0.0,
                                  regra_firmware=True, dt=dt, filtro_mediano=filtro_mediano, tolerancias=tolerancias)
    return AcaoUnica(base)


def montar_base_3var_2acoes(planta: Any, perfil: Optional[list], dt: float = 1.0, filtro_mediano: int = 3,
                            tolerancias: Optional[Tuple[float, float, float]] = None, cooler_min_s: float = 0.0) -> Any:
    """3 variáveis / 2 AÇÕES: a rede escolhe [Peltier, cooler]; a regra do firmware fica DESLIGADA. Mesma observação de 24 números.
    (As penalidades de treino, cruzada e de custo do cooler, só existem na recompensa e não entram aqui.)"""
    return TermocicladorEnv2Acoes(planta, perfil=perfil, historico=HISTORICO_3VAR, obs_modo="19mais3v", penalidade_cruzada=0.0, custo_cooler=0.0,
                                  regra_firmware=False, dt=dt, filtro_mediano=filtro_mediano, tolerancias=tolerancias,
                                  cooler_min_s=cooler_min_s)


def criar_env_3var_1acao(planta: Any, perfil: Optional[list], shield_modo: str, dt: float = 1.0, filtro_mediano: int = 3,
                         tolerancias: Optional[Tuple[float, float, float]] = None, semente: int = 0, obs_modo: str = "19mais3v") -> Any:
    """Ambiente completo para o CLI: planta com telemetria + ambiente de 24 entradas + safety shield."""
    planta = planta_com_telemetria(planta, semente)
    base = montar_base_3var(planta, perfil, dt=dt, filtro_mediano=filtro_mediano, tolerancias=tolerancias, obs_modo=obs_modo)
    return ShieldedEnv(base, SafetyShield(modo=shield_modo), penalidade_intervencao=0.0, limitar_cooler=False)


def criar_env_3var_2acoes(planta: Any, perfil: Optional[list], shield_modo: str, dt: float = 1.0, filtro_mediano: int = 3,
                          tolerancias: Optional[Tuple[float, float, float]] = None, semente: int = 0, cooler_min_s: float = 0.0) -> Any:
    """Ambiente completo para o CLI com um modelo de 3 variáveis / 2 AÇÕES [Peltier, cooler] (cooler comandado pelo PC)."""
    planta = planta_com_telemetria(planta, semente)
    base = montar_base_3var_2acoes(planta, perfil, dt=dt, filtro_mediano=filtro_mediano, tolerancias=tolerancias, cooler_min_s=cooler_min_s)
    return ShieldedEnv(base, SafetyShield(modo=shield_modo), penalidade_intervencao=0.0, limitar_cooler=False)
