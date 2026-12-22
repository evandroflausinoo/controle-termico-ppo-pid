#!/usr/bin/env python3
r"""treinar_ppo.py: ajuste fino do PPO em simulação, com plantas variadas e redes A a E misturadas (precisa de requirements-treino.txt).

  * planta: nível 'treino' de src/pcr_control/cenarios.py;
  * rede: sorteada a cada episódio (A 25 %, B 25 %, C 10 %, D 10 %, E 30 %);
  * --peso-acima > 0: desconta o tempo parado acima do alvo no anelamento, depois de uma carência.

    python scripts\treinar_ppo.py --teste-rapido
    python scripts\treinar_ppo.py --nome meu_ppo --semente 1

Com memória de fase, primeiro crie o modelo de partida de 25 entradas:

    python scripts\simulacao\ampliar_observacao.py modelos\ppo_original.zip modelos\ppo_partida_25.zip
    python scripts\treinar_ppo.py --nome meu_ppo_fase --iniciar-de modelos\ppo_partida_25.zip --obs-modo 19mais3v_fase

Saídas em modelos\<nome>: avaliacoes\aval_*.zip, <nome>_final.zip, <nome>_melhor.zip, avaliacao.csv e treino.json.
"""
from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

AQUI = Path(__file__).resolve().parent
for cand in (AQUI.parent / "src", Path.cwd() / "src"):
    if (cand / "pcr_control" / "__init__.py").exists():
        sys.path.insert(0, str(cand))
        break

from pcr_control.avaliacao_tarefa import avaliar_politica  # noqa: E402
from pcr_control.recompensa import HIPERPARAMETROS_LABORATORIO as H  # noqa: E402
from pcr_control.recompensa import PARAMETROS_FINAIS  # noqa: E402
from pcr_control.cenarios import fabricar_env  # noqa: E402

SEMENTES_AVALIACAO = 20000
SEMENTES_FINAIS = 7000


def pontuar(hist: List[Dict[str, float]]) -> float:
    """Nota do modelo: 0,6*média + 0,4*mínimo do sucesso nas 3 últimas avaliações - 0,03*resets - 0,02*|erro de regime|."""
    ult = hist[-3:]
    suc = [h["sucesso"] for h in ult]
    resets = float(np.mean([h.get("resets", 0.0) for h in ult]))
    erro = float(np.mean([h["abs_vies"] if np.isfinite(h.get("abs_vies", float("nan"))) else 0.0 for h in ult]))
    return float(0.6 * np.mean(suc) + 0.4 * np.min(suc) - 0.03 * resets - 0.02 * erro)


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Ajuste fino do PPO em simulação.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--iniciar-de", default=str(Path("modelos") / "ppo_original.zip"),
                    help="modelo de partida")
    ap.add_argument("--passos", type=int, default=400_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--semente", type=int, default=1)
    ap.add_argument("--nome", default="ppo_novo")
    ap.add_argument("--salvar-dir", default="modelos")
    ap.add_argument("--lr", type=float, default=5e-5, help="taxa de aprendizado inicial")
    ap.add_argument("--peso-prev", type=float, default=10.0, help="peso da penalidade de ultrapassagem prevista (só na descida)")
    ap.add_argument("--horizonte-prev", type=float, default=25.0)
    ap.add_argument("--peso-acima", type=float, default=0.0, help="penalidade de ficar ACIMA do alvo no anelamento (0 = desligada)")
    ap.add_argument("--carencia-acima", type=float, default=200.0, help="segundos de carência no anelamento antes de a penalidade valer")
    ap.add_argument("--penal-timeout", type=float, default=None, help="penalidade de estourar o tempo máximo da fase (padrão: 50). Valor alto torna parar numa fase mais caro do que completar o protocolo")
    ap.add_argument("--vecnorm-de", default=None, help="arquivo *_vecnormalize.pkl do modelo de partida: herda as estatisticas de normalizacao da recompensa (sem isto o normalizador comeca zerado e a rede de valor do modelo de partida, treinada em outra escala, e desajustada nas primeiras atualizacoes)")
    ap.add_argument("--obs-modo", default="19mais3v", choices=["19mais3v", "19mais3v_fase"], help="19mais3v = 24 números (padrão); 19mais3v_fase = 24 + tempo na fase/600 s (25 números; o modelo de partida precisa ter 25 entradas: use ampliar_observacao.py)")
    ap.add_argument("--cap-erro", type=float, default=1e9, help="teto do erro (°C) na recompensa; padrão 1e9 (sem teto)")
    ap.add_argument("--avaliar-cada", type=int, default=50_000)
    ap.add_argument("--plantas-avaliacao", type=int, default=16)
    ap.add_argument("--plantas-finais", type=int, default=20)
    ap.add_argument("--subprocessos", action="store_true", help="usa SubprocVecEnv (padrão: DummyVecEnv)")
    ap.add_argument("--teste-rapido", action="store_true", help="orçamento mínimo só para conferir se tudo roda")
    a = ap.parse_args()
    if a.teste_rapido:
        a.passos, a.avaliar_cada, a.plantas_avaliacao, a.plantas_finais, a.n_envs = 2048, 1024, 2, 2, 2
        a.nome += "_teste"

    import dataclasses
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    lr0 = float(a.lr)
    frac = float(H["lr_final_frac"])
    ent = float(H["ent_coef"])
    clip = float(H["clip_range"])
    n_steps, batch = int(H["n_steps"]), int(H["batch_size"])
    if a.teste_rapido:
        n_steps = 256
    if (n_steps * a.n_envs) % batch != 0:
        print(f"[ERRO] batch_size {batch} precisa dividir n_steps*n_envs = {n_steps * a.n_envs}")
        return 2
    assert abs(PARAMETROS_FINAIS.bonus_salto - 24.8617) < 1e-3 and abs(PARAMETROS_FINAIS.pen_reset - 657.9) < 1e-2, "recompensa final alterada"
    params_exec = dataclasses.replace(PARAMETROS_FINAIS, cap_erro=float(a.cap_erro), peso_prev=float(a.peso_prev), horizonte_prev_s=float(a.horizonte_prev), prev_so_resfriando=True)
    if a.penal_timeout is not None:
        params_exec = dataclasses.replace(params_exec, penal_timeout=float(a.penal_timeout))
    caminho_ini = Path(a.iniciar_de)
    if not caminho_ini.exists():
        print(f"[ERRO] modelo de partida não encontrado: {caminho_ini}")
        return 2
    a_env = dict(obs_modo=a.obs_modo, nivel="treino", p_quente=0.5, ciclos_range=(1, 3), params=params_exec, peso_acima=float(a.peso_acima), carencia_acima_s=float(a.carencia_acima))
    pasta = Path(a.salvar_dir) / a.nome
    pasta.mkdir(parents=True, exist_ok=True)
    fabricas = [functools.partial(fabricar_env, a_env, 1000 * (a.semente + 1) + i) for i in range(a.n_envs)]
    venv = SubprocVecEnv(fabricas) if (a.n_envs > 1 and a.subprocessos) else DummyVecEnv(fabricas)
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)
    if a.vecnorm_de:
        import copy
        import pickle
        with open(a.vecnorm_de, "rb") as f:
            _ini = pickle.load(f)
        venv.ret_rms = copy.deepcopy(_ini.ret_rms)
        print(f"[NORMALIZADOR] herdado de {Path(a.vecnorm_de).name}: media {venv.ret_rms.mean:.1f} | variancia {venv.ret_rms.var:.3g} | contagem {venv.ret_rms.count:.0f}", flush=True)
    n_obs, n_act = int(venv.observation_space.shape[0]), int(venv.action_space.shape[0])
    print("=" * 78)
    print(f"ajuste fino | {a.passos:,} passos | {a.n_envs} ambientes | semente {a.semente} | observação {n_obs} | ação {n_act}")
    print(f"  planta 'treino' + redes A-E misturadas | peso-acima {a.peso_acima:g} (carência {a.carencia_acima:g} s) | lr {lr0:g} | peso_prev {a.peso_prev:g}")
    print("=" * 78, flush=True)
    if n_obs != (25 if a.obs_modo == "19mais3v_fase" else 24) or n_act != 1:
        print(f"[ERRO] esperava observação {25 if a.obs_modo == '19mais3v_fase' else 24} / ação 1, recebi {n_obs} / {n_act}")
        return 2
    lr_fn = lambda restante: lr0 * (frac + (1.0 - frac) * restante)
    sha_inicio = sha256(caminho_ini)
    modelo = PPO.load(str(caminho_ini), env=venv, device="cpu", custom_objects=dict(learning_rate=lr_fn, lr_schedule=lr_fn, clip_range=clip, ent_coef=ent))
    modelo.set_random_seed(a.semente)
    print(f"[AJUSTE FINO] partindo de {caminho_ini.name} (sha256 {sha_inicio[:12]}...)", flush=True)
    modelo.set_logger(configure(str(pasta), ["stdout", "csv"]))

    fab_av = functools.partial(fabricar_env, a_env)
    plantas_av = list(range(SEMENTES_AVALIACAO, SEMENTES_AVALIACAO + a.plantas_avaliacao))
    historico: List[Dict[str, Any]] = []
    melhor: Dict[str, Any] = {"nota": -1e9}
    caminho_melhor = pasta / f"{a.nome}_melhor"

    class Avaliacao(BaseCallback):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__(verbose=0)
            self.proximo = 0

        def _avaliar(self) -> None:
            t0 = time.time()
            pred = lambda obs: self.model.predict(np.asarray(obs).reshape(1, -1), deterministic=True)[0][0]
            r = dict(avaliar_politica(pred, fab_av, plantas_av, None)); r["passos"] = int(self.num_timesteps); historico.append(r)
            nota = pontuar(historico)
            marca = ""
            if nota > melhor["nota"] and r["sucesso"] > 0:
                melhor.update(nota=nota, passos=int(self.num_timesteps), avaliacao=r)
                self.model.save(str(caminho_melhor)); marca = "   <== melhor até agora"
            (pasta / "avaliacoes").mkdir(exist_ok=True)
            self.model.save(str(pasta / "avaliacoes" / f"aval_{int(self.num_timesteps):08d}"))
            print(f"[avaliação @ {self.num_timesteps:9,d} | {time.time() - t0:4.0f}s] sucesso {r['sucesso']*100:5.1f}% | tempo {r['tempo']:5.0f}s | resets {r['resets']:.2f} | "
                  f"fases {r.get('fases_media', float('nan')):.1f} | nota {nota:+.3f}{marca}", flush=True)

        def _on_training_start(self) -> None:
            self._avaliar()
            self.proximo = a.avaliar_cada

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.proximo:
                self._avaliar()
                self.proximo += a.avaliar_cada
            return True

    iniciado = time.time()
    status = "concluido"
    try:
        modelo.learn(total_timesteps=a.passos, callback=CallbackList([Avaliacao(), CheckpointCallback(save_freq=max(1, 250_000 // a.n_envs), save_path=str(pasta), name_prefix="ckpt")]))
    except KeyboardInterrupt:
        status = "interrompido"
        print("\n[Ctrl+C] treino interrompido; salvando o que existe ...", flush=True)
    finally:
        caminho_final = pasta / f"{a.nome}_final"
        modelo.save(str(caminho_final)); venv.close()

    print("\nConfirmação rápida em plantas NOVAS (política determinística, planta 'treino'):", flush=True)
    confirmacao: Dict[str, Any] = {}
    for rotulo, caminho in (("final", caminho_final), ("melhor", caminho_melhor)):
        if not Path(str(caminho) + ".zip").exists():
            continue
        m = PPO.load(str(caminho), device="cpu")
        for nome_rede in ("A", "B", "E"):
            fab = functools.partial(fabricar_env, dict(a_env, mistura={nome_rede: 1.0}))
            r = avaliar_politica(lambda obs, m=m: m.predict(np.asarray(obs).reshape(1, -1), deterministic=True)[0][0], fab, list(range(SEMENTES_FINAIS, SEMENTES_FINAIS + a.plantas_finais)), None)
            confirmacao[f"{rotulo}_{nome_rede}"] = r
            print(f"  {rotulo:6s} rede {nome_rede}: sucesso {r['sucesso']*100:5.1f}% | tempo {r['tempo']:5.0f}s | resets {r['resets']:.2f}", flush=True)

    with open(pasta / "avaliacao.csv", "w", newline="", encoding="utf-8") as f:
        campos = sorted({k for h in historico for k in h}); w = csv.DictWriter(f, fieldnames=campos); w.writeheader(); w.writerows(historico)
    meta = dict(nome=a.nome, status=status, duracao_min=round((time.time() - iniciado) / 60, 1), argumentos=vars(a), melhor=melhor, confirmacao=confirmacao,
                iniciado_de=dict(caminho=str(caminho_ini), sha256=sha_inicio), versoes=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__),
                sha256_final=sha256(Path(str(caminho_final) + ".zip")))
    (pasta / "treino.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"\n{'=' * 78}\nTreino {status} em {meta['duracao_min']} min.\n  instantâneos .... {pasta / 'avaliacoes'}\n  final ........... {caminho_final}.zip\n{'=' * 78}")
    return 0 if status == "concluido" else 2


if __name__ == "__main__":
    sys.exit(main())
