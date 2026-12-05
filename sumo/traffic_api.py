"""Small optional TraCI adapter; no RL policy or reward imposed."""
import json
import math
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / 'map_spec.json').read_text(encoding='utf-8'))
TLS = SPEC['traffic_light_id']
INCOMING = tuple(SPEC['incoming_lanes'])
OUTGOING = tuple(SPEC['outgoing_lanes'])
GREEN = ('Grrr', 'rGGr', 'rrrG')
YELLOW = ('yrrr', 'ryyr', 'rrry')
ALL_RED = 'rrrr'


def config_path(scenario='normal'):
    if scenario not in ('light', 'normal', 'heavy', 'imbalanced'):
        raise ValueError('Unknown scenario')
    return ROOT / 'scenarios' / scenario / 'simulation.sumocfg'


def snapshot(conn, include_vehicles=True):
    """Raw current observation; speeds m/s, positions m, times s."""
    lane_data = {}
    for lane in INCOMING + OUTGOING:
        ids = list(conn.lane.getLastStepVehicleIDs(lane))
        lane_data[lane] = {
            'vehicle_ids': ids,
            'count': conn.lane.getLastStepVehicleNumber(lane),
            'halting': conn.lane.getLastStepHaltingNumber(lane),
            'mean_speed_mps': conn.lane.getLastStepMeanSpeed(lane) if ids else None,
            'occupancy_raw': conn.lane.getLastStepOccupancy(lane),
            'length_m': conn.lane.getLength(lane),
            'waiting_s': conn.lane.getWaitingTime(lane),
            'max_current_wait_s': max((conn.vehicle.getWaitingTime(v) for v in ids), default=0.0),
        }
    data = {
        'time_s': conn.simulation.getTime(),
        'signal_state': conn.trafficlight.getRedYellowGreenState(TLS),
        'program_id': conn.trafficlight.getProgram(TLS),
        'lanes': lane_data,
        'active_count': conn.vehicle.getIDCount(),
        'pending_insertion_ids': list(conn.simulation.getPendingVehicles()),
    }
    if include_vehicles:
        data['vehicles'] = {v: {
            'type': conn.vehicle.getTypeID(v),
            'lane_id': conn.vehicle.getLaneID(v),
            'position_xy_m': list(conn.vehicle.getPosition(v)),
            'lane_position_m': conn.vehicle.getLanePosition(v),
            'speed_mps': conn.vehicle.getSpeed(v),
            'acceleration_mps2': conn.vehicle.getAcceleration(v),
            'length_m': conn.vehicle.getLength(v),
            'waiting_s': conn.vehicle.getWaitingTime(v),
            'accumulated_waiting_s': conn.vehicle.getAccumulatedWaitingTime(v),
            'time_loss_s': conn.vehicle.getTimeLoss(v),
            'route': list(conn.vehicle.getRoute(v)),
        } for v in conn.vehicle.getIDList()}
    return data


class SignalController:
    """Fixed-time decision steps, with explicit yellow/all-red transition.

    Every call to before_step precedes exactly one SUMO tick; after_step
    follows it. Action IDs are NOT SUMO phase indices. Invalid actions fail.
    No max green is enforced: the algorithm must address starvation.
    """
    def __init__(self, conn, dt, min_green=10.0, yellow=3.0, all_red=5.0):
        self.conn = conn
        self.min_ticks = self.to_ticks(min_green, dt)
        self.yellow_ticks = self.to_ticks(yellow, dt)
        self.red_ticks = self.to_ticks(all_red, dt)
        self.dt = dt
        self.current = 0
        self.target = None
        self.mode = 'green'
        self.elapsed = 0
        self._signal(GREEN[0])

    @staticmethod
    def to_ticks(seconds, dt):
        ticks = round(seconds / dt)
        if ticks <= 0 or not math.isclose(ticks * dt, seconds, abs_tol=1e-7):
            raise ValueError('Duration must be a positive multiple of SUMO step-length')
        return ticks

    def _signal(self, state):
        # TraCI "online" program holds the state until the next command.
        self.conn.trafficlight.setRedYellowGreenState(TLS, state)

    def mask(self):
        allowed = self.target if self.mode != 'green' else self.current
        return [i == allowed or (self.mode == 'green' and self.elapsed >= self.min_ticks)
                for i in range(len(GREEN))]

    def request(self, action):
        if action not in (0, 1, 2) or not self.mask()[action]:
            raise ValueError(f'Invalid action {action}; mask={self.mask()}')
        if self.mode == 'green' and action != self.current:
            self.target = action
            self.mode = 'yellow'
            self.elapsed = 0
            self._signal(YELLOW[self.current])

    def after_step(self):
        self.elapsed += 1
        if self.mode == 'yellow' and self.elapsed == self.yellow_ticks:
            self.mode = 'all_red'
            self.elapsed = 0
            self._signal(ALL_RED)
        elif self.mode == 'all_red' and self.elapsed == self.red_ticks:
            self.current, self.target = self.target, None
            self.mode = 'green'
            self.elapsed = 0
            self._signal(GREEN[self.current])

    def status(self):
        return {'mode': self.mode, 'current_action': self.current,
                'pending_action': self.target, 'elapsed_in_mode_s': self.elapsed * self.dt,
                'action_mask': self.mask()}


class Session:
    """One SUMO process per context; fixed-time or externally controlled."""
    def __init__(self, scenario='normal', *, adaptive=False, gui=False, extra_args=()):
        self.cfg = config_path(scenario)
        self.adaptive = adaptive
        self.gui = gui
        self.extra_args = list(extra_args)
        self.conn = None
        self.controller = None
        self.end = float(ET.parse(self.cfg).getroot().find('time/end').get('value'))

    def __enter__(self):
        import traci
        binary = 'sumo-gui' if self.gui else 'sumo'
        if not shutil.which(binary):
            raise RuntimeError(f'{binary} not on PATH')
        if not (ROOT / 'map.net.xml').is_file():
            raise RuntimeError('Run python prepare.py first')
        cmd = [binary, '-c', str(self.cfg), *self.extra_args]
        if self.gui:
            cmd += ['--start', '--delay', '40']
            deco = ROOT / 'decoration.add.xml'
            if deco.is_file():
                cmd += ['--additional-files', str(deco)]
        traci.start(cmd)
        self.conn = traci.getConnection('default')
        try:
            self.dt = self.conn.simulation.getDeltaT()
            if self.adaptive:
                self.controller = SignalController(self.conn, self.dt)
        except Exception:
            self.conn.close()
            self.conn = None
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    @property
    def done(self):
        return self.conn.simulation.getTime() >= self.end - 1e-7

    def observe(self, include_vehicles=True):
        data = snapshot(self.conn, include_vehicles)
        if self.controller is not None:
            data['control'] = self.controller.status()
        return data

    def step(self, action=None, seconds=5.0, include_vehicles=False):
        """Advance a fixed interval, counting events at every 0.2 s tick.

        Terminal interval is clipped to the configured horizon. No reward
        computed: callers can design their own. Do not step conn directly
        when using this controller, as it owns the phase timing.
        """
        if self.done:
            raise RuntimeError('Episode has ended')
        ticks = SignalController.to_ticks(seconds, self.dt)
        if self.controller is not None:
            self.controller.request(action)
        elif action is not None:
            raise ValueError('Fixed-time mode does not accept actions')
        events = {key: [] for key in ('departed_ids', 'arrived_ids', 'colliding_ids', 'teleport_started_ids')}
        start = self.conn.simulation.getTime()
        for _ in range(ticks):
            if self.done:
                break
            self.conn.simulationStep()
            sim = self.conn.simulation
            for key, getter in [('departed_ids', sim.getDepartedIDList),
                                ('arrived_ids', sim.getArrivedIDList),
                                ('colliding_ids', sim.getCollidingVehiclesIDList),
                                ('teleport_started_ids', sim.getStartingTeleportIDList)]:
                events[key].extend(getter())
            if self.controller:
                self.controller.after_step()
        events['elapsed_s'] = self.conn.simulation.getTime() - start
        return self.observe(include_vehicles), events, self.done
