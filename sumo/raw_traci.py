"""Minimal direct TraCI usage, without the adapter (fixed-time program)."""
import traci
from traffic_api import config_path, INCOMING, TLS

traci.start(['sumo', '-c', str(config_path('normal'))])
try:
    for _ in range(6):
        for _ in range(25):  # 25 × 0.2 s = 5 simulated seconds
            traci.simulationStep()
        print('time:', traci.simulation.getTime())
        print('signal:', traci.trafficlight.getRedYellowGreenState(TLS))
        print('queues:', {lane: traci.lane.getLastStepHaltingNumber(lane) for lane in INCOMING})
        for v in traci.vehicle.getIDList()[:3]:
            print(v, traci.vehicle.getTypeID(v), traci.vehicle.getPosition(v),
                  traci.vehicle.getSpeed(v), traci.vehicle.getWaitingTime(v))
finally:
    traci.close()
