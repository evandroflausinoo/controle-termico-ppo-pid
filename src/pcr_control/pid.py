"""Controlador PID clássico para a planta térmica lenta do termociclador.

- Anti-windup real: a integral é CONGELADA enquanto a saída está saturada e o
  erro ainda empurra para dentro da saturação (integração condicional).
- Derivativo calculado sobre a MEDIDA (não sobre o erro): sem "kick" derivativo
  quando o setpoint muda de fase.
- A integral é zerada automaticamente sempre que o setpoint muda.

Este módulo não depende de nenhum outro módulo do pacote além de `float_seguro`.
"""

from __future__ import annotations

from typing import Optional

from pcr_control import float_seguro


class PIDController:
    def __init__(
        self,
        kp: float = 0.40,
        ki: float = 0.004,
        kd: float = 1.00,
        u_min: float = -1.0,
        u_max: float = 1.0,
        filtro_derivada: float = 0.7,
        banda_integral: Optional[float] = None,
    ) -> None:
        """
        filtro_derivada: 0 = derivada crua; 0,7 = média móvel exponencial (reduz o
                         ruído de quantização do DS18B20).
        banda_integral : se definida, só integra quando |erro| <= banda (°C).
        """
        if u_min >= u_max:
            raise ValueError("u_min deve ser menor que u_max")
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.u_min = float(u_min)
        self.u_max = float(u_max)
        self.filtro_derivada = float(filtro_derivada)
        self.banda_integral = None if banda_integral is None else float(banda_integral)
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self._integral = 0.0
        self._temp_anterior: Optional[float] = None
        self._derivada = 0.0
        self._setpoint: Optional[float] = None

    @property
    def integral(self) -> float:
        return self._integral

    def calcular(self, temp: float, setpoint: float, dt: float) -> float:
        """Devolve u em [u_min, u_max] (+ aquece, - resfria)."""
        temp = float_seguro(temp, self._temp_anterior if self._temp_anterior is not None else 25.0)
        setpoint = float_seguro(setpoint, 25.0)
        dt = max(float_seguro(dt, 1.0), 1.0e-3)

        # Troca de fase (novo setpoint): zera a integral.
        if self._setpoint is None or abs(setpoint - self._setpoint) > 1.0e-9:
            self._integral = 0.0
            self._setpoint = setpoint

        erro = setpoint - temp

        # Derivada sobre a medida (sinal negativo: medida subindo -> freia).
        if self._temp_anterior is None:
            self._temp_anterior = temp
        bruta = (temp - self._temp_anterior) / dt
        self._derivada = self.filtro_derivada * self._derivada + (1.0 - self.filtro_derivada) * bruta
        self._temp_anterior = temp

        proporcional = self.kp * erro
        derivativo = -self.kd * self._derivada

        # Anti-windup por congelamento: avalia a saturação com a integral atual.
        u_previo = proporcional + self._integral + derivativo
        empurra_saturacao = (u_previo > self.u_max and erro > 0.0) or (
            u_previo < self.u_min and erro < 0.0
        )
        dentro_da_banda = self.banda_integral is None or abs(erro) <= self.banda_integral
        if not empurra_saturacao and dentro_da_banda:
            self._integral += self.ki * erro * dt
            limite = max(abs(self.u_min), abs(self.u_max))
            self._integral = max(-limite, min(limite, self._integral))

        u = proporcional + self._integral + derivativo
        return float(max(self.u_min, min(self.u_max, u)))
