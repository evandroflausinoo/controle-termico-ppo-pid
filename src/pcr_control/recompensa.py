"""Recompensa do treino do PPO: a função base do ambiente mais correções que podem ser ligadas uma a uma.

A função base (`TermocicladorEnv._recompensa_treino`) cobra o erro em relação ao alvo atual. Isso cria um problema: ao fechar um
patamar o alvo salta (ex.: 95 -> 55 °C) e o custo por passo dispara. As correções abaixo compensam esse salto e punem sair da faixa.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParametrosLab:
    bonus_salto: float = 0.0     # bônus ao fechar uma fase = bonus_salto * (salto do alvo)^2  (anula o custo da rampa seguinte; ~30 equivale a ~100 s de rampa)
    cap_erro: float = 1e9        # teto (°C) do erro usado na recompensa base; 1e9 = sem teto
    pen_reset: float = 0.0       # ao zerar o hold: - pen_reset * hold_perdido/30  (na escala da recompensa base: ~+5 por passo na faixa)
    mascara_s: float = 0.0       # nos primeiros mascara_s segundos depois da virada do alvo, os termos de erro ficam desligados
    salto_max: float = 1e9       # teto (°C) do salto usado no bônus: bonus_salto * min(salto, salto_max)^2 (1e9 = sem teto)
    penal_timeout: float = 50.0  # descontada quando a fase estoura o tempo máximo
    # --- penalidade de ULTRAPASSAGEM PREVISTA (opcional; 0 = desligada) ---
    # Se, mantida a velocidade atual por `horizonte_prev_s` segundos, a temperatura cruzaria o alvo e passaria da tolerância, cobra
    # peso_prev * min((|erro previsto| - tol) / tol, teto_prev) por passo, só perto do alvo (|erro| <= zona_prev_tol * tol).
    # Objetivo: o agente aprender a FREAR antes de entrar na faixa, em vez de atravessá-la e voltar (reset do hold).
    peso_prev: float = 0.0
    horizonte_prev_s: float = 25.0
    zona_prev_tol: float = 8.0
    teto_prev: float = 10.0
    prev_so_resfriando: bool = False      # True: a penalidade vale só na DESCIDA (T acima do alvo e caindo); o aquecimento fica livre


def recompensa_lab(
    p: ParametrosLab, erro: float, temp: float, u: float, u_ant: float, velocidade: float, hold_antes: float,
    hold_depois: float, fase_avancou: bool, salto_alvo: float, desde_virada_s: float, timeout: bool, original,
    tol: float = 0.0,
) -> float:
    """`original` é a recompensa base, chamada como original(erro, temp, u, u_ant, velocidade)."""
    if desde_virada_s < p.mascara_s:
        r = -0.35 * abs(u - u_ant)                      # só o custo de atuação; o erro da rampa não é cobrado
    else:
        e = max(-p.cap_erro, min(p.cap_erro, erro))
        r = float(original(e, temp, u, u_ant, velocidade))
    if p.peso_prev > 0.0 and tol > 0.0 and not fase_avancou and abs(erro) <= p.zona_prev_tol * tol \
            and (not p.prev_so_resfriando or (velocidade < 0.0 and erro < 0.0)):
        e_prev = erro - p.horizonte_prev_s * velocidade          # erro previsto se a velocidade se mantiver
        if erro * e_prev < 0.0 and abs(e_prev) > tol:
            r -= p.peso_prev * min((abs(e_prev) - tol) / tol, p.teto_prev)
    if fase_avancou and p.bonus_salto > 0.0:
        r += p.bonus_salto * min(salto_alvo, p.salto_max) ** 2
    if hold_antes > 0.0 and hold_depois == 0.0 and not fase_avancou and p.pen_reset > 0.0:
        r -= p.pen_reset * min(hold_antes, 30.0) / 30.0
    if timeout:
        r -= p.penal_timeout
    return float(r)


# Pesos escolhidos por busca (Optuna, 40 tentativas) numa tarefa reduzida (55 -> 72 °C). Repetindo com 10 sementes de treino novas,
# 9 chegaram a >= 90 % de sucesso em simulação. Outras três configurações bem colocadas na busca não se repetiram.
PARAMETROS_FINAIS = ParametrosLab(bonus_salto=24.8617, cap_erro=10.0694, pen_reset=657.90)

# Hiperparâmetros do PPO encontrados na mesma busca
HIPERPARAMETROS_LABORATORIO = dict(
    learning_rate=0.000238418, lr_final_frac=0.1347, clip_range=0.2913, ent_coef=0.00228082,
    std_inicial=0.5117, std_final=None, n_envs=4, n_steps=int(512), n_epochs=int(10), batch_size=int(64),
    gamma=0.99, gae_lambda=0.9226,
)
