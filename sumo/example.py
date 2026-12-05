"""Runnable API demonstration: fixed-time by default; --adaptive uses a toy rule."""
import argparse
import json
from traffic_api import Session


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenario', default='normal', choices=['light','normal','heavy','imbalanced'])
    p.add_argument('--adaptive', action='store_true')
    p.add_argument('--gui', action='store_true')
    p.add_argument('--seconds', type=int, default=60)
    args = p.parse_args()
    if args.seconds < 5 or args.seconds % 5:
        p.error('--seconds must be a positive multiple of 5')
    with Session(args.scenario, adaptive=args.adaptive, gui=args.gui) as sim:
        obs = sim.observe(False)
        for _ in range(args.seconds // 5):
            if sim.done:
                break
            action = None
            if args.adaptive:
                mask = obs['control']['action_mask']
                # Toy rule for integration testing only, not an RL algorithm.
                q = obs['lanes']
                scores = [q['tqb_nw_in_0']['halting'],
                          sum(q[k]['halting'] for k in q if k.startswith(('ltn_2_in_', 'ltn_3_in_'))),
                          q['tqb_se_in_0']['halting']]
                action = max((i for i in range(3) if mask[i]), key=lambda i: scores[i])
            obs, events, done = sim.step(action, include_vehicles=True)
            print(json.dumps({'observation': obs, 'events': events, 'done': done}, ensure_ascii=False))


if __name__ == '__main__':
    main()
