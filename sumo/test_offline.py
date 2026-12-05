"""Offline regression tests. No SUMO executable or TraCI required."""
import unittest
import tempfile
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch
import prepare
from traffic_api import SignalController, SPEC, INCOMING, OUTGOING, GREEN, YELLOW, ALL_RED

class Lights:
    def __init__(self): self.states = []
    def setRedYellowGreenState(self, tls, state):
        assert tls == 'J'
        self.states.append(state)

class Conn:
    def __init__(self): self.trafficlight = Lights()

class TestOffline(unittest.TestCase):
    def test_network_sources(self):
        edges = ET.parse(prepare.ROOT/'map.edg.xml').getroot()
        lanes = {f"{e.get('id')}_{i}" for e in edges for i in range(int(e.get('numLanes')))}
        self.assertEqual(lanes, set(INCOMING+OUTGOING))
        pairs = {(c['from'], c['to'], str(c['fromLane']),str(c['toLane'])) for c in SPEC['lane_connections']}
        actual = {(c.get('from'),c.get('to'),c.get('fromLane'),c.get('toLane')) for c in ET.parse(prepare.ROOT/'map.con.xml').getroot()}
        self.assertEqual(pairs,actual)
        tl=ET.parse(prepare.ROOT/'map.tll.xml').getroot()
        logic=tl.find('tlLogic')
        phases=logic.findall('phase')
        for i in range(3):
            self.assertEqual([x.get('state') for x in phases[i*3:i*3+3]], [GREEN[i],YELLOW[i],ALL_RED])
        self.assertEqual({(x.get('from'),x.get('to'),x.get('fromLane'),x.get('toLane'),int(x.get('linkIndex'))) for x in tl.findall('connection')},
                         {(x['from'],x['to'],str(x['fromLane']),str(x['toLane']),x['linkIndex']) for x in SPEC['lane_connections']})

    def test_demands(self):
        pairs = {(x['from'],x['to']) for x in SPEC['lane_connections']}
        for scenario,count in zip(prepare.RATES,[767,1849,3710,2190]):
            path=prepare.ROOT/'scenarios'/scenario/'traffic.rou.xml'
            r=ET.parse(path).getroot()
            routes={x.get('id'):tuple(x.get('edges').split()) for x in r.findall('route')}
            self.assertTrue(set(routes.values())<=pairs)
            vehicles=r.findall('vehicle')
            self.assertEqual(len(vehicles),count)
            self.assertEqual(len({x.get('id') for x in vehicles}),count)
            times=[float(x.get('depart')) for x in vehicles]
            self.assertEqual(times,sorted(times))
            self.assertTrue(all(0<=t<=3600 for t in times))
            self.assertTrue(all(x.get('type') in prepare.TYPES and x.get('route') in routes for x in vehicles))
            with tempfile.TemporaryDirectory() as d:
                with patch.object(prepare,'ROOT',Path(d)):
                    self.assertEqual(prepare.generate(scenario,3600,42),count)
                    self.assertEqual(path.read_bytes(),(Path(d)/'scenarios'/scenario/path.name).read_bytes())

    def test_transitions_all_pairs(self):
        for old in range(3):
            for new in range(3):
                c=Conn(); ctrl=SignalController(c,.2)
                def tick(n):
                    for _ in range(n): ctrl.after_step()
                self.assertEqual(ctrl.mask(),[True,False,False])
                with self.assertRaises(ValueError): ctrl.request(1)
                tick(50)
                if old:
                    ctrl.request(old); tick(40); tick(50)
                self.assertEqual(ctrl.mask(),[True]*3)
                ctrl.request(new)
                if old == new:
                    self.assertEqual(c.trafficlight.states[-1],GREEN[old]); continue
                self.assertEqual(c.trafficlight.states[-1],YELLOW[old])
                self.assertEqual(ctrl.mask(),[i==new for i in range(3)])
                tick(14); self.assertEqual(c.trafficlight.states[-1],YELLOW[old])
                tick(1); self.assertEqual(c.trafficlight.states[-1],ALL_RED)
                tick(24); self.assertEqual(c.trafficlight.states[-1],ALL_RED)
                tick(1); self.assertEqual(c.trafficlight.states[-1],GREEN[new])
                tick(49); self.assertEqual(ctrl.mask(),[i==new for i in range(3)])
                tick(1); self.assertEqual(ctrl.mask(),[True]*3)

if __name__=='__main__': unittest.main()
