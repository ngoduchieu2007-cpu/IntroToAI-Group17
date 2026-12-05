"""Open an existing scenario in native SUMO-GUI (no regeneration)."""
import argparse
import shutil
import subprocess
from pathlib import Path
from prepare import ROOT, RATES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', choices=RATES, default='normal')
    parser.add_argument('--headless', action='store_true')
    args = parser.parse_args()
    binary = 'sumo' if args.headless else 'sumo-gui'
    if not shutil.which(binary):
        parser.error(f'{binary} not found on PATH')
    if not (ROOT / 'map.net.xml').is_file():
        parser.error('Run python prepare.py first')
    cfg = ROOT / 'scenarios' / args.scenario / 'simulation.sumocfg'
    command = [binary, '-c', str(cfg)]
    if not args.headless:
        command += ['--start', '--delay', '40']
        deco = ROOT / 'decoration.add.xml'
        if deco.exists():
            command += ['--additional-files', str(deco)]
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
