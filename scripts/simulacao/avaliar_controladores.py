#!/usr/bin/env python3
r"""avaliar_controladores.py: avalia controladores NAS MESMAS plantas e redes (pareado).

    python scripts\simulacao\avaliar_controladores.py saida.json pessimista E 9100 80 ^
        ppo:original=modelos\ppo_original.zip pid:PID=0.4,0.006,20

  ppo:<nome>=<zip>              política PPO (NumPy)
  pid:<nome>=<kp>,<ki>,<kd>     PID com um conjunto de ganhos
  pid3:<nome>=<arquivo.json>    PID com 3 conjuntos {"95.0":[kp,ki,kd],"55.0":[...],"72.0":[...]}
Níveis de planta: recal | treino | pessimista (ou um JSON de faixas). As sementes 9000 em diante são de teste: não use para escolher modelo.
Saída: JSON com um registro por (controlador, rede, semente) - é o que permite a comparação pareada e o bootstrap."""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import _comum as C  # noqa: E402


def _ep(a):
    nome, tipo, spec, nivel, rede, s = a
    r = C.episodio_ppo(spec, nivel, rede, s) if tipo == "ppo" else C.episodio_pid(C.ganhos_de_json(spec), nivel, rede, s)
    return dict(ctrl=nome, rede=rede, s=s, ok=r["ok"], passos=r["passos"], dur_an=r["dur_an"], resets=r["resets"], emergencia=r["emergencia"])


def _parse(c):
    tipo, resto = c.split(":", 1)
    nome, v = resto.split("=", 1)
    if tipo == "ppo":
        return nome, "ppo", v
    if tipo == "pid":
        kp, ki, kd = map(float, v.split(","))
        return nome, "pid", {str(p): [kp, ki, kd] for p in C.PATAMARES}
    if tipo == "pid3":
        return nome, "pid", json.load(open(v))
    raise SystemExit(f"controlador desconhecido: {c}")


def main() -> int:
    if len(sys.argv) < 7:
        print(__doc__)
        return 1
    saida, nivel, redes, s0, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    ctrls = [_parse(c) for c in sys.argv[6:]]
    trab = [(nm, t, sp, nivel, r, s0 + i) for (nm, t, sp) in ctrls for r in redes for i in range(n)]
    t0 = time.time()
    with Pool(2) as p:
        R = p.map(_ep, trab, chunksize=4)
    json.dump(dict(nivel=nivel, sementes=[s0, n], resultados=R), open(saida, "w"))
    for nm, _, _ in ctrls:
        for r in redes:
            x = [y for y in R if y["ctrl"] == nm and y["rede"] == r]
            ok = [y for y in x if y["ok"]]
            print(f"{nivel:10s} {nm:12s} rede {r}: completou {len(ok)}/{len(x)} | anel>600s {sum(y['dur_an'] > 600 for y in x)} | mediana passos (ok) "
                  f"{np.median([y['passos'] for y in ok]) if ok else float('nan'):.0f}")
    print("tempo", round(time.time() - t0), "s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
