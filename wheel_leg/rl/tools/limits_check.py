"""How far a policy can be pushed on the seven fitted robots: harder pushes, more play in the wheels and more sensor delay than it
trained on, a 60 s stand, and (with the board's program, which is not in this repository) how busy it keeps the motors next to
the robot's own program. About 30 s. LIMITS_PLAY=3 sets the play at each wheel in degrees and LIMITS_MODEL=v4 the robot model.
    LIMITS_PLAY=3 LIMITS_MODEL=v4 uv run --no-project --python 3.12 --with-requirements requirements.txt python tools/limits_check.py [policy.npz]
"""
import sys, os, math, time
RL=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if __name__=='__main__' and len(sys.argv)>1: os.environ['LIMITS_POLICY']=os.path.abspath(sys.argv[1])
sys.path.insert(0, RL); os.chdir(RL)
import numpy as np, mujoco
from concurrent.futures import ProcessPoolExecutor
import pass_test as P
from policy_np import NumpyPolicy
POL=os.environ.get('LIMITS_POLICY', RL+'/runs/ppo_real1_d/best_policy.npz')
META=NumpyPolicy(POL).meta; META={**META,'model':os.environ.get('LIMITS_MODEL',META['model'])}
OPT=dict(mass=P.WEIGHT.get(META['model']),kt=None,armature='scene',docs_setup=False,model=META['model'])
if 'LIMITS_PLAY' in os.environ: OPT['play']=float(os.environ['LIMITS_PLAY'])
MM=float(mujoco.MjModel.from_xml_path(P.E.scene_path(META['model'])).body_mass.sum())
OPT['mass']=OPT['mass'] or MM
PL,_=P.fitted_robots()
def chatter(u):                       # u sampled every 10 ms
    u=np.asarray(u)[100:600]; return float(np.mean(np.abs(np.diff(u)))), float(np.sum(np.diff(np.sign(u))!=0)/(len(u)*0.01)), float(np.sqrt(np.mean(u**2)))
def ai(job):
    kind,val,r,s=job; pol=NumpyPolicy(POL); env=P.make_env(pol.meta,r,s,OPT,PL,MM)
    if kind=='play': env.fixed['play_deg']=[val,val]
    if kind=='late': env.fixed['imu_ms']=env.fixed['imu_ms']+val
    env.external_force=np.zeros(3); obs,_=env.reset(seed=s); T=60. if kind=='long' else 6.
    sg=1 if s%2==0 else -1; u=[]; v=0.
    env.set_commands(0.2 if kind in('play','late') else 0.,0,0)
    for k in range(int(round(T/env.dt))):
        t=k*env.dt
        env.external_force = sg*val*env.truth()['heading'] if kind=='push' and 1<=t<1.1 else np.zeros(3)
        obs,_,_,_,_=env.step(pol(obs)); st=env.truth(); u.append(float(env.data.ctrl[2]))
        if st['tilt']>P.TILT_LIMIT or st['bad']: return kind,val,r,False,None
    return kind,val,r,True,(chatter(u) if kind=='chat' else None)
def fwj(job):
    lib,meta,r,s=job; rec=[]; orig=mujoco.mj_step
    def st(m,d,*a,**k):
        orig(m,d,*a,**k); rec.append((float(d.ctrl[2]), float(d.ctrl[0])))
    mujoco.mj_step=st
    try: o=P.run_firmware((lib,meta,r,s,OPT,PL,MM))
    finally: mujoco.mj_step=orig
    x=[a for a,_ in rec][-6001:][::10]
    return 'chat','firmware',r,o[2]['up'],chatter(x)
if __name__=='__main__':
    t0=time.time(); meta=META; N=8; R=range(7); st=range(200,200+N)
    J=[('push',v,r,s) for v in(1.5,2.,2.5,3.,4.) for r in R for s in st]
    J+=[('play',v,r,s) for v in(12.,15.) for r in R for s in st]+[('late',v,r,s) for v in(5,10) for r in R for s in st]
    J+=[('long',60,r,s) for r in R for s in range(200,203)]+[('chat','AI',r,s) for r in R for s in st]
    lib=P.compile_firmware() if os.path.isdir(P.FW_TEST) else None
    with ProcessPoolExecutor(6) as ex:
        f=[ex.submit(fwj,(lib,meta,r,s)) for r in R for s in range(200,204)] if lib else []
        A=list(ex.map(ai,J,chunksize=4))+[x.result() for x in f]
    for key in dict.fromkeys((a[0],a[1]) for a in A):
        X=[a for a in A if (a[0],a[1])==key]; fl=[sum(not a[3] for a in X if a[2]==r) for r in R]
        c=[a[4] for a in X if a[4]]
        print('%-6s %-9s falls %3d/%-3d per robot %s %s'%(key[0],key[1],sum(fl),len(X),fl,'mean duty change/10ms %.3f, sign flips/s %.1f, rms duty %.3f'%tuple(np.median(c,0)) if c else ''))
    print('%.0f s'%(time.time()-t0))
