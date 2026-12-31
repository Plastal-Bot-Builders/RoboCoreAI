# What drives the AI's shake while driving? The same trained AI with less delay / less command smoothing. No training.
import sys, os, multiprocessing as mp
RL=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,RL); os.chdir(RL)
import numpy as np, pass_test as P
base_rv, base_tc = P.robot_values, P.test_config
P.TESTS=[t for t in P.TESTS if t[0] in ('stand','drive 0.20','turn 1.0')]
POL='runs/ppo_real2_e/best_policy.npz'
def job(a):
    label,play,rv,tc,robot,start=a
    P.robot_values=lambda *x:{**base_rv(*x),**rv}
    P.test_config=lambda meta:(lambda c:(setattr(c,'duty_filter',tc['duty_filter']) if 'duty_filter' in tc else None,c)[1])(base_tc(meta))
    o=dict(mass=.595,kt=None,armature='scene',docs_setup=False,play=play,model='v4')
    r=P.run_policy((POL,robot,start,o,P.fitted_robots()[0],.595))[2]
    return label,play,[r['stand']['shake'],r['drive 0.20']['move_shake'],r['turn 1.0']['move_shake'],float(not all(x['up'] for x in r.values()))]
CASES=[('as tested',{},{}),('sensor delay 0',dict(imu_ms=0),{}),('motor delay 1 ms, lag 1 ms',dict(delay_wheel_ms=1.0,lag_ms=1.0),{}),
       ('all delays small',dict(imu_ms=0,delay_wheel_ms=1.0,lag_ms=1.0),{}),('command smoothing off',{},dict(duty_filter=0.0)),
       ('smoothing halved',{},dict(duty_filter=0.25)),('all small + smoothing off',dict(imu_ms=0,delay_wheel_ms=1.0,lag_ms=1.0),dict(duty_filter=0.0))]
if __name__=='__main__':
    J=[(l,p,rv,tc,r,s) for p in (3.0,4.5) for l,rv,tc in CASES for r in range(7) for s in range(200,206)]
    with mp.get_context('spawn').Pool(6) as pool: R=pool.map(job,J,chunksize=4)
    for p in (3.0,4.5):
        for l,_,_ in CASES:
            x=np.array([v for a,b,v in R if a==l and b==p]); print('play %.1f  %-28s stand %5.1f  drive %5.1f  turn %5.1f  falls %d'%(p,l,np.median(x[:,0]),*np.sqrt(np.mean(x[:,1:3]**2,0)),x[:,3].sum()))
