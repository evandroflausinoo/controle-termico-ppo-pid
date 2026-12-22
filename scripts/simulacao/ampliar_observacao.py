#!/usr/bin/env python3
r"""ampliar_observacao.py: prepara o treino com memória de fase. Copia um PPO de 24 entradas para um de 25 entradas, com os pesos
da 25ª entrada (tempo na fase / 600 s) em ZERO nas redes da política e do valor. Na avaliação determinística o comportamento é IDÊNTICO ao do modelo de
origem (verificado aqui com 2000 observações aleatórias); o treino é que decide se a nova entrada passa a ser usada. O estado do otimizador (Adam) NÃO é copiado.

    python scripts\simulacao\ampliar_observacao.py modelos\ppo_original.zip modelos\ppo_partida_25.zip
"""
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
import functools  # noqa: E402

import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from pcr_control.cenarios import fabricar_env  # noqa: E402
from pcr_control.politica_numpy import PoliticaNumpy  # noqa: E402


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    origem, destino = Path(sys.argv[1]), Path(sys.argv[2])
    # funções salvas no zip (lr, clip) podem não se desserializar em outro sistema; substitui por constantes (o ajuste fino as redefine)
    velho = PPO.load(str(origem), device="cpu", custom_objects=dict(learning_rate=5e-5, lr_schedule=lambda _: 5e-5, clip_range=lambda _: 0.2))
    assert velho.observation_space.shape == (24,), velho.observation_space.shape
    venv = DummyVecEnv([functools.partial(fabricar_env, dict(obs_modo="19mais3v_fase"), 1)])
    assert venv.observation_space.shape == (25,)
    novo = PPO("MlpPolicy", venv, n_steps=velho.n_steps, batch_size=velho.batch_size, n_epochs=velho.n_epochs, gamma=velho.gamma, gae_lambda=velho.gae_lambda,
               clip_range=0.2, ent_coef=velho.ent_coef, vf_coef=velho.vf_coef, max_grad_norm=velho.max_grad_norm,
               learning_rate=5e-5, policy_kwargs=velho.policy_kwargs, device="cpu", seed=0)
    sd_velho, sd_novo = velho.policy.state_dict(), novo.policy.state_dict()
    for k, v in sd_velho.items():
        if sd_novo[k].shape == v.shape:
            sd_novo[k] = v.clone()
        else:
            assert v.dim() == 2 and sd_novo[k].shape[1] == v.shape[1] + 1 and sd_novo[k].shape[0] == v.shape[0], (k, v.shape, sd_novo[k].shape)
            sd_novo[k] = torch.cat([v, torch.zeros(v.shape[0], 1)], dim=1)
            print(f"  ampliada {k}: {tuple(v.shape)} -> {tuple(sd_novo[k].shape)}")
    novo.policy.load_state_dict(sd_novo)
    destino.parent.mkdir(parents=True, exist_ok=True)
    novo.save(str(destino))
    p0, p1 = PoliticaNumpy(str(origem)), PoliticaNumpy(str(destino))
    rng = np.random.default_rng(0)
    dif = 0.0
    for _ in range(2000):
        x = rng.uniform(-3, 3, 24)
        dif = max(dif, abs(p0.prever(x) - p1.prever(np.append(x, rng.uniform(0, 3)))))
    print(f"maior diferença de ação em 2000 observações aleatórias (tempo na fase aleatório): {dif:.2e}")
    assert dif < 1e-5
    print(f"ok: {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
