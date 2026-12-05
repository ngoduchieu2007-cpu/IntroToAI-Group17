# SUMO Environment — Tạ Quang Bửu × Lê Thanh Nghị

## 1. Setup

Install SUMO **1.28.0** (with `sumo`, `sumo-gui`, `netconvert` on PATH) and Python 3.8+. Run from this folder (`python3` on macOS if needed):

```sh
python -m pip install -r requirements.txt
python prepare.py
python check.py
```

`prepare.py` builds `map.net.xml` once per invocation; existing scenarios are preserved. Commit/share the generated map too so teammates can run without rebuilding. `check.py --full` runs all four full episodes; inspect warnings as well.

## 2. Open or run

```sh
netedit -s map.net.xml
python launch.py --scenario normal
sumo -c scenarios/normal/simulation.sumocfg
```

Scenarios: `light`, `normal`, `heavy`, `imbalanced`. Each is 3600 simulated seconds, step 0.2 s, seed 42, with 767 / 1849 / 3710 / 2190 scheduled vehicles respectively. GUI decoration is optional and does not affect simulation. Vehicle parameters and demand rates are in `prepare.py` (`TYPES`, `RATES`, `ROUTES`); generated `.rou.xml` files are self-contained. To generate new demand, use `python prepare.py --regenerate --seed 123` **in a separate copy** (overwrites scenarios).

## 3. Algorithm integration

```sh
python raw_traci.py
python example.py --adaptive
```

Use direct TraCI (`raw_traci.py`) or the optional adapter:

```python
from traffic_api import Session
with Session('normal', adaptive=True) as sim:
    obs = sim.observe()
    while not sim.done:
        mask = obs['control']['action_mask']
        action = next(i for i, allowed in enumerate(mask) if allowed)  # replace with policy
        obs, events, done = sim.step(action, include_vehicles=True)
```

`obs`: lanes, vehicle IDs, counts, speed, position, type, waiting time, occupancy (raw TraCI value), signal state, insertion backlog; `events`: departures, arrivals, collisions and teleports across the interval. Speed m/s, distance m, time s. `waiting_s` is current continuous wait; `accumulated_waiting_s` uses the configured episode-length memory. Empty-lane mean speed is `None`. Set `include_vehicles=False` for smaller observations.

`map_spec.json`: exact lane/edge IDs and controller `J`. Actions 0/1/2 = TQB NW / both LTN / TQB SE; static green phase indices 0/3/6. Adapter decisions default to 5 s, minimum green 10 s, yellow 3 s, all-red 5 s; obey mask (including in DQN target), transitions can span decisions. No max-green guarantee; policy handles fairness. Fixed-time baseline: `Session('normal')`, call `step()` without action. No RL policy or reward imposed. Direct TraCI users must handle phase transitions themselves. [TraCI docs](https://eclipse.dev/sumo/docs/TraCI/Interfacing_TraCI_from_Python.html).

## 4. Notes

Map is the previously run simplified compound junction (two branches omitted); geometry, vehicle behavior and demand are estimates, not field-calibrated. Standard lane-based driving. Automatic congestion teleport disabled to expose queues. Use identical input files, seed and horizon for all controllers; keep training seeds separate from benchmark. Check pending/unfinished vehicles when evaluating. Native SUMO runtime must pass `check.py` locally before handoff; offline tests are in `test_offline.py`.
