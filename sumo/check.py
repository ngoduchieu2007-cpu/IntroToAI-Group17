"""Run actual local SUMO smoke tests (all scenarios + phase switching)."""
import argparse
import subprocess
from pathlib import Path
from traffic_api import Session, ROOT, INCOMING, OUTGOING


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full', action='store_true', help='simulate each whole 3600 s episode')
    args = p.parse_args()
    if not (ROOT/'map.net.xml').is_file():
        raise SystemExit('Run python prepare.py first')
    for scenario in ('light','normal','heavy','imbalanced'):
        cmd = ['sumo','-c',str(ROOT/'scenarios'/scenario/'simulation.sumocfg'), '--duration-log.statistics','true','--no-step-log','true']
        if not args.full:
            cmd += ['--end','120']
        print('Testing', scenario, flush=True)
        subprocess.run(cmd, check=True)
    with Session('normal', adaptive=True) as sim:
        assert set(INCOMING+OUTGOING) <= set(sim.conn.lane.getIDList())
        obs = sim.observe()
        assert obs['signal_state'] == 'Grrr'
        for action, expected in [(0,'Grrr'),(0,'Grrr'),(1,'rrrr'),(1,'rGGr'),(1,'rGGr'),(1,'rGGr'),(2,'rrrr'),(2,'rrrG')]:
            obs, events, done = sim.step(action, include_vehicles=True)
            assert obs['signal_state'] == expected, (action, obs['signal_state'], expected)
            if events['colliding_ids'] or events['teleport_started_ids']:
                raise RuntimeError(f'Unexpected events: {events}')
        print('PASS: TraCI data and adaptive phase transitions')
    print('PASS: SUMO commands completed. Review simulator warnings separately.')


if __name__ == '__main__':
    main()
