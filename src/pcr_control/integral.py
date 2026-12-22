"""Ação integral somada à saída do PPO para eliminar o ERRO DE REGIME nos patamares.

POR QUE EXISTE
  O PPO de 19 entradas não tem memória do erro: em alguns casos ele estaciona abaixo ou acima do alvo
  (na simulação: ~93,5 °C na desnaturação e ~1,9 °C acima de 55 °C no anelamento) e a janela
  de tolerância nunca fecha. Um termo integral resolve exatamente isso.

COMO FUNCIONA (validado em simulação com este mesmo código)
  u_final = clip( u_ppo + clip(ki * I, -limite, +limite), -1, 1 )
  I acumula o erro (alvo - temperatura que o controlador enxergou) SOMENTE quando:
    - o setpoint é um dos patamares (95, 55 ou 72 °C);
    - |erro| < 3 °C (perto do alvo: sem windup durante as rampas);
    - |velocidade| < 0,1 °C/passo (a temperatura praticamente parou).
  I zera a cada troca de setpoint e a cada episódio, e é limitado a +-150 (anti-windup).
  O termo é somado ANTES do shield, que continua protegendo (limite de variação, corte de 98 °C e,
  no modo 'completo', a frenagem preditiva).

OBSERVAÇÃO
  Lê só os números que o próprio PPO já recebe (erro, alvo e velocidade na observação de 19 entradas),
  então na rede ruim (--rede B) o erro integrado é o da leitura atrasada que o PPO vê.
  Use com --suavizacao 1 (foi assim que foi validado).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

ALVOS_PATAMAR: Tuple[float, ...] = (95.0, 55.0, 72.0)


class AcaoIntegral:
    def __init__(
        self,
        ki: float = 0.003,
        limite: float = 0.35,
        limite_integral: float = 150.0,
        erro_max_c: float = 3.0,
        velocidade_max_c_passo: float = 0.1,
    ) -> None:
        self.ki = float(ki)
        self.limite = float(limite)
        self.limite_integral = float(limite_integral)
        self.erro_max_c = float(erro_max_c)
        self.velocidade_max = float(velocidade_max_c_passo)
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0
        self.termo = 0.0                      # contribuição atual somada a u (aparece no log)
        self._setpoint_anterior: Optional[float] = None

    def aplicar(self, u: float, obs: Any, dt: float = 1.0) -> float:
        """Devolve u + termo integral (recortado em [-1, 1]). `obs` é a observação de 19 entradas do PPO."""
        # As contas são feitas em float32, a precisão da observação do PPO. Isso importa: com a leitura
        # quantizada em 0,25 °C o erro cai EXATAMENTE em 3,0 °C várias vezes, e o limite "< 3,0" dá resultados
        # diferentes em float32 e float64. A validação em simulação foi feita em float32.
        o = np.asarray(obs, dtype=np.float32).reshape(-1)
        erro = float(o[3] * np.float32(50.0))             # (alvo - temperatura) / 50  ->  °C
        setpoint = float(o[4] * np.float32(100.0))        # alvo / 100  ->  °C
        velocidade = float(o[5] * np.float32(2.0))        # (T - T anterior) / 2  ->  °C por passo
        if not (np.isfinite(erro) and np.isfinite(setpoint) and np.isfinite(velocidade)):
            self.termo = 0.0
            return float(np.clip(u, -1.0, 1.0))
        if self._setpoint_anterior is None or abs(setpoint - self._setpoint_anterior) > 0.5:
            self.integral = 0.0
        self._setpoint_anterior = setpoint
        em_patamar = min(abs(setpoint - alvo) for alvo in ALVOS_PATAMAR) < 0.5
        if em_patamar and abs(erro) < self.erro_max_c and abs(velocidade) < self.velocidade_max:
            passo = float(np.clip(dt, 0.5, 2.0))
            nova = np.float32(self.integral) + np.float32(erro) * np.float32(passo)
            self.integral = float(np.clip(nova, -self.limite_integral, self.limite_integral))
        self.termo = float(np.clip(self.ki * self.integral, -self.limite, self.limite))
        return float(np.clip(float(u) + self.termo, -1.0, 1.0))
