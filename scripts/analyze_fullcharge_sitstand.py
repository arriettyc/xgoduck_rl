"""Summarize a native powered SitStand capture and derive a measured replay profile."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

POLICY_INDEX = [0,1,2,3,4,10,11,12,13,5,6,7,8,9]


def read_capture(directory):
    path = directory/"native.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if rows[0]["kind"] != "metadata" or rows[-1]["kind"] != "footer" or rows[-1]["dropped_events"]:
        raise ValueError("Incomplete native capture")
    coverage = json.loads((directory/"coverage.json").read_text())
    parity = json.loads((directory/"parity.json").read_text())
    if not coverage["complete_native_coverage"] or parity["dropped_events"]:
        raise ValueError("Coverage/parity check failed")
    return rows, coverage, parity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture',type=Path,default=Path('logs/hardware/native_fullcharge_sitstand_1201'))
    p.add_argument('--report',type=Path,default=Path('reports/fullcharge_sitstand_1201.json'))
    p.add_argument('--profile',type=Path,default=Path('src/mjlab_microduck/robot/xgoduck/sitstand_hardware_fullcharge_1201.json'))
    args=p.parse_args()
    rows,coverage,parity=read_capture(args.capture)
    inf=[r for r in rows if r['kind']=='inference']
    stand=[r for r in inf if r['sitstand_phase']=='stand']
    sit=[r for r in inf if r['sitstand_phase']=='sit']
    t0=stand[0]['host_monotonic_ns']
    off=next(r for r in rows if r['kind']=='command' and r['command_mode']==0 and r['host_monotonic_ns']>t0)
    walk=next(r for r in inf if r['policy']=='xgoduck_walk.onnx' and r['host_monotonic_ns']>t0)
    powered=[r for r in rows if r['kind']=='feedback' and r['host_monotonic_ns']<off['host_monotonic_ns']]
    initial=next(r for r in powered if r['feedback']['seq']==stand[0]['input_mcu_seq'])
    bounds={'baseline':(-np.inf,sit[0]['host_monotonic_ns']),
            'sit':(sit[0]['host_monotonic_ns'],t0),
            'stand':(t0,walk['host_monotonic_ns']),
            'walking_handoff':(walk['host_monotonic_ns'],off['host_monotonic_ns'])}
    phases={}
    for name,(lo,hi) in bounds.items():
        f=[r for r in powered if lo<=r['host_monotonic_ns']<hi]
        angles=np.array([r['feedback']['angles'] for r in f])
        targets=np.array([r['feedback']['targets'] for r in f])
        gravity=np.array([r['filtered']['grav'] for r in f])
        packets={r['voltage_packet']['seq']:r['voltage_packet'] for r in f}
        voltage=np.array([r['volts'] for r in packets.values()])
        phases[name]={'feedback_samples':len(f),'unique_voltage_packets':len(packets),
            'voltage_min_median_max_v':[float(voltage.min()),float(np.median(voltage)),float(voltage.max())],
            'last_measured_knees_deg':angles[-1,[3,8]].tolist(),'last_target_knees_deg':targets[-1,[3,8]].tolist(),
            'filtered_pitch_first_last_deg':np.rad2deg(np.arctan2(gravity[[0,-1],0],-gravity[[0,-1],2])).tolist(),
            'tracking_rmse_deg_per_policy_joint':np.sqrt(np.mean((angles[:,POLICY_INDEX]-targets[:,POLICY_INDEX])**2,axis=0)).tolist()}
    final=json.loads((args.capture/'final-status.json').read_text())
    http=[json.loads(s) for s in (args.capture/'http/status.jsonl').read_text().splitlines()]
    intervals=np.diff([r['begin_monotonic_ns'] for r in inf])/1e6
    trace_hash=hashlib.sha256((args.capture/'native.jsonl').read_bytes()).hexdigest()
    limits=['Filtered gravity is not an independently measured torso attitude; IMU alignment/bias remains unresolved.',
            'Voltage packets are cached, quantized per-servo readings, not 100 Hz independent voltage measurements.',
            'No measured motor torque/current, contact forces, physical video or independent body position.',
            'One supported-by-operator-readiness but untouched-until-tipping/catch trial; no post-DISARM dynamics are fitted.',
            'No unique head/trunk CoM, inertia, friction or motor-strength estimate follows from this single trajectory.',
            'Native logger has zero drops, but control-loop timing still has misses; recording can affect timing.']
    report={'date':'2026-12-01','capture':str(args.capture),'trace_sha256':trace_hash,
        'operator_confirmation':'Untouched; sit completed, then stand failed',
        'counts':dict(Counter(r['kind'] for r in rows)),'stand_inferences':len(stand),
        'coverage':coverage,'parity':parity,'phases':phases,
        'native_timing_s_from_first_stand_inference':{'walk_handoff':(walk['host_monotonic_ns']-t0)/1e9,
            'first_disarm_submission':(off['host_monotonic_ns']-t0)/1e9},
        'inference_interval_ms':{'median':float(np.median(intervals)),'p99':float(np.quantile(intervals,.99)),'max':float(intervals.max())},
        'http_missed_control_loops_delta':http[-1]['status']['loop_missed']-http[0]['status']['loop_missed'],
        'final_state':{k:final[k] for k in ('mode','enabled','voltage_v')},
        'conclusion':'Stand failed while charged, with folded knee targets during Stand. Low battery is not a sufficient explanation; this does not identify a unique mechanical cause.',
        'limitations':limits}
    profile={'schema':1,'kind':'measured_native_mechanical_replay_profile','date':'2026-12-01',
        'capture':str(args.capture),'native_trace_sha256':trace_hash,'policy_sha256':parity['policy_sha256'],
        'total_mass_kg':.870,'head_neck_mass_kg':.275,
        'measured_stand_voltage_min_median_max_v':phases['stand']['voltage_min_median_max_v'],
        'measured_seated_motor_angles_deg':initial['feedback']['angles'],
        'measured_seated_motor_velocities_deg_s':initial['feedback']['velocities'],
        'measured_filtered_gravity_at_stand':initial['filtered']['grav'],
        'recorded_previous_raw_action_at_stand':stand[0]['observation'][34:48],
        'applied_data':['Recorded initial joint angles','Board-reported targets versus MCU sample time','Measured cached servo supply readings versus MCU sample time'],
        'unchanged_not_identified':['Mass/CoM/inertia','BAM motor parameters and firmware KD mapping','Friction/backlash/contact geometry','IMU-to-torso calibration'],
        'nominal_command_delay_ms_assumption':15,'foot_friction_assumption':.5,
        'training_dynamics_fit_validated':False,'closed_loop_failure_reproduced':False,
        'limitations':limits}
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    args.profile.write_text(json.dumps(profile,indent=2)+'\n')
    print(json.dumps({'report':str(args.report),'profile':str(args.profile),'phases':phases,'final_state':report['final_state']},indent=2))


if __name__=='__main__':main()
