"""Testes dos cenários de simulação: plantas, redes, penalidade e reprodutibilidade. Rodar: python -m pytest tests -q"""
import gymnasium as gym
import numpy as np
import pytest

from pcr_control.config import definir_config
from pcr_control import cenarios as B

definir_config(None)


def _planta(nivel, semente):
    return B.PlantaB(nivel=nivel, p_inicio_quente=0.0, semente=semente)


def test_niveis_existem_e_pessimista_e_mais_dificil():
    assert set(B.NIVEIS) == {"recal", "treino", "pessimista"}
    assert B.NIVEIS["pessimista"]["Tamb"][1] > B.NIVEIS["treino"]["Tamb"][1]
    assert B.NIVEIS["pessimista"]["bp"][2] < 1e-3          # sem efeito de resfriamento da Peltier


@pytest.mark.parametrize("nivel", ["recal", "treino", "pessimista"])
def test_planta_alcanca_95_e_e_reprodutivel(nivel):
    p1, p2 = _planta(nivel, 11), _planta(nivel, 11)
    t1, t2 = p1.reset(), p2.reset()
    assert t1 == t2 and p1.ef == p2.ef                       # mesma semente, mesma planta
    assert p1.comando_de_regime(p1.ef, 95.0) <= p1.COMANDO_MAXIMO_95      # a planta consegue chegar a 95 °C


def test_planta_muda_com_a_semente():
    a, b = _planta("treino", 1), _planta("treino", 2)
    a.reset(), b.reset()
    assert a.ef != b.ef


def test_rede_fixa_A_nao_degrada_e_E_degrada():
    pa = B.PlantaComRedeFixa(_planta("recal", 3), "A", semente=3)
    pe = B.PlantaComRedeFixa(_planta("recal", 3), "E", semente=3)
    pa.reset(), pe.reset()
    assert pa.rede is None and pe.rede is not None
    assert (pe.atraso_min, pe.atraso_max, pe.prob_perda) == B.REDES["E"]


def test_rede_mista_respeita_os_pesos():
    pl = B.PlantaComRedeMista(_planta("treino", 5), semente=5)
    contagem = {n: 0 for n in B.MISTURA_TREINO}
    for _ in range(600):
        pl.reset()
        contagem[pl.nome_rede] += 1
    for n, peso in B.MISTURA_TREINO.items():
        assert abs(contagem[n] / 600 - peso) < 0.07


class _EnvFalso(gym.Env):
    """Ambiente mínimo para testar a penalidade: devolve info controlada e recompensa 0."""
    observation_space = gym.spaces.Box(-1, 1, (1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, (1,), dtype=np.float32)

    def __init__(self, fase, temp):
        self.fase, self.temp = fase, temp

    def reset(self, *, seed=None, options=None):
        return np.zeros(1, np.float32), {}

    def step(self, a):
        return np.zeros(1, np.float32), 0.0, False, False, dict(fase_nome=self.fase, temp_real=self.temp, setpoint=55.0, tolerancia=1.0)


def _recompensa_apos(fase, temp, passos, peso=10.0):
    env = B.PenalidadeAcima(_EnvFalso(fase, temp), peso=peso, carencia_s=200.0, teto=5.0)
    env.reset()
    r = 0.0
    for _ in range(passos):
        r = env.step(np.zeros(1, np.float32))[1]
    return r


def test_penalidade_so_no_anelamento_depois_da_carencia_e_acima_da_faixa():
    assert _recompensa_apos("anelamento_1", 58.0, 150) == 0.0        # ainda na carência
    assert _recompensa_apos("anelamento_1", 58.0, 250) == pytest.approx(-10.0 * 2.0)       # 58 - 55 - 1 = 2 tolerâncias acima
    assert _recompensa_apos("anelamento_1", 55.5, 250) == 0.0        # dentro da faixa
    assert _recompensa_apos("extensao_1", 58.0, 250) == 0.0          # outra fase
    assert _recompensa_apos("anelamento_1", 80.0, 250) == pytest.approx(-10.0 * 5.0)       # teto
    assert _recompensa_apos("anelamento_1", 58.0, 250, peso=0.0) == 0.0


def test_fabrica_de_treino_tem_24_entradas_e_1_acao():
    env = B.fabricar_env(dict(ciclos_range=(1, 1)), 3)
    assert env.observation_space.shape == (24,) and env.action_space.shape == (1,)
    obs, _ = env.reset(seed=3)
    assert obs.shape == (24,) and np.isfinite(obs).all()
    assert isinstance(B.fabricar_env(dict(peso_acima=10.0, ciclos_range=(1, 1)), 3), B.PenalidadeAcima)


def test_episodio_pid_e_deterministico():
    import _comum as C
    g = C.ganhos_1c(0.4, 0.006, 20.0)
    a, b = C.episodio_pid(g, "recal", "A", 7), C.episodio_pid(g, "recal", "A", 7)
    assert a == b and a["ok"]


def test_observacao_com_memoria_de_fase():
    """19mais3v_fase = os 24 números da 19mais3v + tempo na fase / 600 s; as 24 primeiras entradas são idênticas às da 19mais3v."""
    import numpy as np
    from pcr_control.cenarios import fabricar_env

    e24 = fabricar_env(dict(nivel="treino", obs_modo="19mais3v"), 5)
    e25 = fabricar_env(dict(nivel="treino", obs_modo="19mais3v_fase"), 5)
    o24, _ = e24.reset(seed=5)
    o25, _ = e25.reset(seed=5)
    assert o24.shape == (24,) and o25.shape == (25,)
    assert np.allclose(o25[:24], o24) and o25[24] == 0.0
    for _ in range(50):
        o24, *_ = e24.step(np.array([0.3], dtype=np.float32))
        o25, *_ = e25.step(np.array([0.3], dtype=np.float32))
    assert np.allclose(o25[:24], o24)
    assert 0.0 < o25[24] <= 50.0 / 600.0 + 1e-6        # o cronômetro zera a cada troca de fase, por isso não é exatamente 50/600
