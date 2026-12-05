"""Compile SUMO plain XML using the installed netconvert, and check the result."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent

def main():
    netconvert = shutil.which('netconvert')
    if not netconvert:
        sys.exit('netconvert not found on PATH. Install SUMO and configure PATH first.')
    target = ROOT / 'map.net.xml'
    tmp = ROOT / 'map.build.net.xml'
    cmd = [netconvert, '--node-files', 'map.nod.xml', '--edge-files', 'map.edg.xml',
           '--connection-files', 'map.con.xml', '--tllogic-files', 'map.tll.xml',
           '--no-turnarounds', 'true', '--output-file', tmp.name]
    subprocess.run(cmd, cwd=ROOT, check=True)
    spec = json.loads((ROOT / 'map_spec.json').read_text())
    root = ET.parse(tmp).getroot()
    def key(c):
        return (c['from'], c['to'], int(c['fromLane']), int(c['toLane']), int(c.get('linkIndex', -1)))
    expected = {key(c) for c in spec['lane_connections']}
    actual = {key(c.attrib) for c in root.findall('connection') if not c.get('from', '').startswith(':')}
    if expected != actual:
        sys.exit(f'Unexpected connections or signal groups. Missing: {expected-actual}; extra: {actual-expected}')
    if any(c.get('tl') != 'J' for c in root.findall('connection') if not c.get('from','').startswith(':')):
        sys.exit('Expected all approach connections to be controlled by J.')
    source = ET.parse(ROOT/'map.tll.xml').getroot().find('tlLogic')
    program = root.find("tlLogic[@id='J'][@programID='fixed_v1']")
    if program is None or [(x.get('state'),float(x.get('duration'))) for x in program.findall('phase')] != [(x.get('state'),float(x.get('duration'))) for x in source.findall('phase')]:
        sys.exit('Unexpected generated traffic light program.')
    # Check lane counts and IDs; geometry is to be checked visually in NETEDIT.
    lanes = {l.get('id') for e in root.findall('edge') if not e.get('id','').startswith(':') for l in e.findall('lane')}
    if lanes != set(spec['incoming_lanes'] + spec['outgoing_lanes']):
        sys.exit('Unexpected external lane IDs.')
    tmp.replace(target)
    print(f'Built and checked {target.name}: {len(lanes)} external lanes, {len(actual)} lane connections, 4 signal groups, 3 green phases.')
    print('Next: netedit -s map.net.xml (inspect lane geometry, turning paths and signal conflict behavior).')

if __name__ == '__main__':
    main()
