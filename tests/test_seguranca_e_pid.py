"""Testes da camada de segurança e do PID (sem hardware)."""
import math

import pytest

from pcr_control.config import definir_config
from pcr_control.pid import PIDController
from pcr_control.safety_shield import SafetyShield

definir_config(None)


@pytest.mark.parametrize("temp", [98.0, 99.5, 120.0])
def test_corte_termico_vence_qualquer_comando(temp):
    s = SafetyShield(modo="clamp_only")
    s.sincronizar(1.0)
    r = s.aplicar(1.0, temp, 95.0)
    assert r.u == pytest.approx(s.u_emergencia) and r.u < 0
    assert "temp_emergencia" in r.motivo


@pytest.mark.parametrize("ruim", [float("nan"), float("inf"), None])
def test_comando_invalido_vira_saida_segura(ruim):
    r = SafetyShield(modo="clamp_only").aplicar(ruim, 50.0, 95.0)
    assert math.isfinite(r.u) and r.u == 0.0 and r.interveio


def test_variacao_do_comando_e_limitada():
    s = SafetyShield(modo="clamp_only")
    s.sincronizar(0.0)
    anterior = 0.0
    for pedido in (1.0, -1.0, 1.0, 1.0):
        u = s.aplicar(pedido, 50.0, 95.0).u
        assert abs(u - anterior) <= s.slew_max + 1e-9
        anterior = u


def test_pid_saturado_nao_acumula_integral():
    pid = PIDController(kp=0.4, ki=0.006, kd=20.0)
    for _ in range(200):
        assert pid.calcular(25.0, 95.0, 1.0) == 1.0
    assert pid.integral == 0.0


def test_pid_zera_integral_ao_trocar_de_alvo():
    pid = PIDController(kp=0.1, ki=0.01, kd=0.0)
    for _ in range(10):
        pid.calcular(54.0, 55.0, 1.0)
    assert pid.integral > 0
    pid.calcular(72.0, 72.0, 1.0)
    assert pid.integral == 0.0
