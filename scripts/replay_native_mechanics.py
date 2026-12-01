"""Drive BAM/MuJoCo with measured board targets and supply; no policy or fitting.

Compare two explicitly unmeasured initial-attitude hypotheses at measured
charged supply and a 6.6 V reference. This is a mechanical diagnostic, not a
closed-loop trained policy or proof that a hardware-failure model is calibrated.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.tasks import mdp
from mjlab_microduck.robot.xgoduck_com import load_runtime_profile
from mjlab_microduck.robot.hardware_replay import load_profile,apply_measured_supply,set_measured_joint_start
from check_sitstand_hardware_candidate import comparison_config
from analyze_fullcharge_sitstand import read_capture,POLICY_INDEX


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',type=Path,default=Path('src/mjlab_microduck/robot/xgoduck/sitstand_hardware_fullcharge_1201.json'))
    p.add_argument('--segment',choices=['full','stand'],default='full')
    p.add_argument('--out',type=Path,default=Path('logs/evaluation/mechanical_replay_1201'))
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    profile=load_profile(args.profile)
    rows,_,_=read_capture(Path(profile['capture']))
    inf=[r for r in rows if r['kind']=='inference']
    first_stand=next(r for r in inf if r['sitstand_phase']=='stand')
    first_walk=next(r for r in inf if r['policy']=='xgoduck_walk.onnx' and r['host_monotonic_ns']>first_stand['host_monotonic_ns'])
    off=next(r for r in rows if r['kind']=='command' and r['command_mode']==0 and r['host_monotonic_ns']>first_stand['host_monotonic_ns'])
    feedback=[r for r in rows if r['kind']=='feedback' and r['host_monotonic_ns']<off['host_monotonic_ns']]
    if args.segment=='stand':feedback=[r for r in feedback if r['feedback']['seq']>=first_stand['input_mcu_seq']]
    start=feedback[0];start_us=start['feedback']['sample_us']
    t=np.array([(r['feedback']['sample_us']-start_us)/1e6 for r in feedback])
    if len(t)<2 or np.any(np.diff(t)<=0):raise ValueError('MCU replay timestamps must increase strictly')
    targets=np.array([r['feedback']['targets'] for r in feedback])[:,POLICY_INDEX]
    measured=np.array([r['feedback']['angles'] for r in feedback])[:,POLICY_INDEX]
    volts=np.array([np.median(r['voltage_packet']['volts']) for r in feedback])
    g=np.array(start['filtered']['grav']);gravities=np.array([[0,0,-1],g,[0,0,-1],g])
    cfg=apply_measured_supply(comparison_config(),profile)
    cfg.scene.num_envs=4
    # Reference worlds need their true 6.6 V, not a hidden 7.7 V clamp.
    robot_cfg=cfg.scene.entities['robot']
    robot_cfg.articulation.actuators=tuple(replace(a,vin_min=6.6) for a in robot_cfg.articulation.actuators)
    env=ManagerBasedRlEnv(cfg,device='cuda:0')
    names=['measured_supply_level_body','measured_supply_gravity_as_body','6p6V_reference_level_body','6p6V_reference_gravity_as_body']
    try:
        env.reset(seed=42)
        runtime=load_runtime_profile()
        set_measured_joint_start(env,profile,runtime['joint_order'],start['feedback']['angles'],gravities)
        robot=env.scene['robot'];ids=mdp._servo_joint_ids(env,robot)
        sim_home=robot.data.default_joint_pos[:,ids].cpu().numpy()
        simulated=[];sim_t=[];sim_g=[];desired_targets=[];applied_volts=[]
        for step in range(int(np.floor(t[-1]/env.step_dt))):
            now=step*env.step_dt
            idx=max(0,np.searchsorted(t,now,side='right')-1)
            supply=torch.tensor([[volts[idx]],[volts[idx]],[6.6],[6.6]],dtype=torch.float32,device=env.device)
            for act in robot.actuators:act.vin_tensor.copy_(supply)
            desired=np.deg2rad(targets[idx]).astype(np.float32)
            with torch.no_grad():env.step(torch.tensor(desired[None]-sim_home,device=env.device))
            for act in robot.actuators:torch.testing.assert_close(torch.as_tensor(act._bam_model.actuator.vin),supply,rtol=0,atol=1e-6)
            np.testing.assert_allclose(robot.data.joint_pos_target[:,ids].cpu().numpy(),np.repeat(desired[None],4,axis=0),atol=1e-5,rtol=1e-5)
            # Compare output-side encoder angles consistently with backlash feedback.
            q=robot.data.joint_pos[:,ids].clone()
            bl=[robot.joint_names.index('passive_'+name+'_backlash') for name in runtime['joint_order']]
            q+=robot.data.joint_pos[:,bl]
            q=np.rad2deg(q.cpu().numpy())
            if not np.isfinite(q).all():raise RuntimeError('Nonfinite mechanical replay')
            simulated.append(q);sim_t.append((step+1)*env.step_dt)
            sim_g.append(robot.data.projected_gravity_b.cpu().numpy());desired_targets.append(targets[idx]);applied_volts.append(supply.cpu().numpy()[:,0])
        sim=np.array(simulated);sim_t=np.array(sim_t);sim_g=np.array(sim_g)
        observed=np.stack([np.interp(sim_t,t,measured[:,j]) for j in range(14)],axis=1)
        lookup={r['feedback']['seq']:r for r in feedback}
        def event_t(event):
            fb=lookup.get(event['input_mcu_seq'])
            return None if fb is None else (fb['feedback']['sample_us']-start_us)/1e6
        stand_t=event_t(first_stand);handoff_t=event_t(first_walk)
        stable=(sim_t<=handoff_t) if handoff_t is not None else np.ones(len(sim_t),dtype=bool)
        report={'date':'2026-12-01','profile':str(args.profile),'segment':args.segment,
            'kind':'open_loop_board_target_mechanical_replay','event_time_reference':'Replay event markers use MCU input-sample timestamps; native host inference/disarm intervals are in the capture report.','cases':names,'steps':len(sim_t),'dt_s':env.step_dt,
            'duration_s':float(sim_t[-1]),'stand_start_s':stand_t,'walk_handoff_s':handoff_t,
            'per_case_pre_handoff_joint_rmse_deg':np.sqrt(np.mean((sim[stable]-observed[stable,None,:])**2,axis=0)).tolist(),
            'per_case_pre_handoff_mean_joint_rmse_deg':np.sqrt(np.mean((sim[stable]-observed[stable,None,:])**2,axis=(0,2))).tolist(),
            'mass_kg':float(env.sim.mj_model.body_mass.sum()),
            'effective_supply_asserted':True,'board_targets_asserted':True,
            'fit_performed':False,'closed_loop_failure_model_validated':False,
            'assumptions':['Fixed 15 ms model command lag, friction 0.5 and unchanged BAM/backlash/contact/inertia parameters.',
                'Two initial body attitudes: level, or measured filtered gravity treated as true gravity. Neither is an independently measured torso reference.',
                'Initial latent backlash and root/joint velocities zero; initial height computed for 1 mm collision-mesh floor clearance.',
                'Recorded board targets are already policy/EMA outputs; no second actor inference or action EMA.',
                'Supply is the median cached servo voltage per feedback sample, resampled at 50 Hz; sag disabled to avoid counting measured sag twice.',
                'Applied-target timeline sampled at 50 Hz; 15 ms lag is an uncertainty assumption, not a newly identified motor delay.',
                'All samples after first DISARM excluded. Pre-handoff RMSE avoids uninstrumented tipping/catch contacts.'],
            'conclusion':'Measured input/state data applied to existing physics only. Command-stream replay is not a closed-loop failure reproduction or an identified mechanical fit.'}
        tilt=np.rad2deg(np.arccos(np.clip(-sim_g[:,:,2],-1,1)))
        report['per_case_peak_simulated_tilt_deg']=tilt.max(axis=0).tolist()
        if stand_t is not None and np.any(sim_t<stand_t):
            report['per_case_peak_simulated_tilt_before_stand_deg']=tilt[sim_t<stand_t].max(axis=0).tolist()
            report['simulated_tip_before_stand']=(tilt[sim_t<stand_t].max(axis=0)>45).tolist()
        report['failure_mode_match_validated']=False
        report['body_motion_note']='The full command replay tips during descent although the operator confirmed a normal physical sit. Joint tracking agreement alone does not establish a body-dynamics match.'
        (args.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        np.savez_compressed(args.out/'replay.npz',time_s=sim_t,joint_deg=sim,hardware_joint_deg=observed,
            applied_targets_deg=desired_targets,gravity=sim_g,voltage_v=applied_volts,case_names=names)
        fig,axes=plt.subplots(4,1,figsize=(12,11),sharex=True)
        for ax,j in zip(axes[:2],[3,12]):
            ax.plot(t,measured[:,j],color='black',lw=2,label='Hardware encoder')
            ax.plot(t,targets[:,j],color='gray',ls=':',label='Recorded board target')
            for k,name in enumerate(names):ax.plot(sim_t,sim[:,k,j],label=name,lw=1)
            ax.set_ylabel(('Left' if j==3 else 'Right')+' knee (deg)')
        hardware_g=np.array([r['filtered']['grav'] for r in feedback])
        axes[2].plot(t,np.rad2deg(np.arctan2(hardware_g[:,0],-hardware_g[:,2])),color='black',label='Hardware FILTERED pitch (frame uncertain)')
        for k,name in enumerate(names):axes[2].plot(sim_t,np.rad2deg(np.arctan2(sim_g[:,k,0],-sim_g[:,k,2])),label='Sim true pitch: '+name)
        axes[2].set_ylabel('Pitch (deg)')
        axes[3].plot(t,volts,color='black',label='Cached measured median supply');axes[3].axhline(6.6,ls='--',label='6.6 V reference')
        axes[3].set_ylabel('Supply (V)');axes[3].set_xlabel('Seconds from replay start')
        for ax in axes:
            if stand_t is not None:ax.axvline(stand_t,color='green',ls='--',alpha=.6)
            if handoff_t is not None:ax.axvline(handoff_t,color='red',ls='--',alpha=.6)
            ax.grid(alpha=.2);ax.legend(fontsize=7,loc='best')
        fig.suptitle('Charged SitStand: recorded targets drive unchanged MuJoCo/BAM physics\nInitial attitude hypotheses; no actor inference or mechanical parameter fitting')
        fig.tight_layout();fig.savefig(args.out/'comparison.png',dpi=150);plt.close(fig)
        print('MECHANICAL_REPLAY '+json.dumps(report),flush=True)
    finally:env.close()


if __name__=='__main__':main()
