"""Run against cargo build --release -p leto-ops --example rigid_reference."""
import sys, subprocess
import numpy as np
import scipy
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

print('NumPy',np.__version__,'SciPy',scipy.__version__)
for bits,dtype in [(64,np.float64),(32,np.float32)]:
    rng=np.random.default_rng(6361875)
    cases=[]
    def submit(mode,*args):
        data=np.concatenate([v.ravel() for v in args])
        cases.append(f"{mode} {bits} "+" ".join(format(float(v),'.17g') for v in data))
    def mat(w):
        x,y,z=w[:3]
        m=np.zeros((4,4))
        m[:3,:3]=[[0,-z,y],[z,0,-x],[-y,x,0]]
        m[:3,3]=w[3:]
        return expm(m)
    def rounded(x):
        return np.asarray(x,dtype=dtype).astype(float)
    twists=[]
    for theta in [0,1e-13,1e-9,1e-5,1e-4,0.02,0.3,np.pi-1e-5,np.pi-1e-10,np.pi,np.pi+1e-6,5.1]:
        for _ in range(24):
            axis=rng.standard_normal(3)
            w=rounded(np.r_[axis*theta/np.linalg.norm(axis),rng.normal(size=3)])
            g=mat(w)
            submit("lie",w,g[:3,:3],g[:3,3])
            twists.append((w,g))
    clouds=[]
    for i in range(480):
        n=[3,4,8,31,64,128][i%6]
        x=rng.normal(size=(n,3))
        if i%5==1:x[:,2]=0
        r=Rotation.random(random_state=rng).as_matrix()
        if i%7==0:r[:,0]*=-1
        y=(x@r.T)*rng.uniform(.3,3)+rng.normal(size=3)
        if i%4==0:y+=rng.normal(size=y.shape)*.02
        scale=10.**([-170,-10,0,10,170] if bits==64 else [-20,-5,0,5,20])[i%5]
        x,y=rounded(x*scale),rounded(y*scale)
        submit("fit",x,y)
        clouds.append((x/scale,y/scale,scale))
    exe=sys.argv[1] if len(sys.argv)>1 else 'target/release/examples/rigid_reference'
    result=subprocess.run([exe],input='\n'.join(cases)+'\n',text=True,stdout=subprocess.PIPE,check=True)
    rows=result.stdout.splitlines()
    assert len(rows)==len(cases)
    errors={}
    def record(name,err):
        err=np.max(np.abs(err))
        assert np.isfinite(err)
        errors[name]=max(errors.get(name,0.),float(err))
    for line,(w,g) in zip(rows,twists):
        v=np.fromstring(line,sep=' ')
        assert v.shape==(36,)
        record('SO3_exp',v[:9].reshape(3,3)-g[:3,:3])
        record('SO3_log_rebuilt',Rotation.from_rotvec(v[9:12]).as_matrix()-g[:3,:3])
        record('SE3_exp_R',v[12:21].reshape(3,3)-g[:3,:3])
        record('SE3_exp_t',v[21:24]-g[:3,3])
        record('SE3_log_rebuilt',mat(v[24:30])-g)
        if np.linalg.norm(w[:3])<np.pi-1e-4:record('twist',v[24:30]-w)
        record('SE3_columns_rebuilt',mat(v[30:])-g)
    for line,(x,y,scale) in zip(rows[len(twists):],clouds):
        xc=x-x.mean(0)
        yc=y-y.mean(0)
        u,s,vt=np.linalg.svd(xc.T@yc)
        sign=np.sign(np.linalg.det(vt.T@u.T))
        ref=vt.T@np.diag([1,1,sign])@u.T
        for idx,v in enumerate(np.fromstring(line,sep=' ').reshape(2,13)):
            name=['Kabsch','Umeyama'][idx]
            gain=1 if not idx else (s[0]+s[1]+s[2]*sign)/(xc**2).sum()
            t=y.mean(0)-gain*ref@x.mean(0)
            r=v[:9].reshape(3,3)
            record(name+'_det',np.linalg.det(r)-1)
            record(name+'_orthogonal',r.T@r-np.eye(3))
            record(name+'_scale',v[12]-gain)
            record(name+'_R',r-ref)
            record(name+'_t_normalized',v[9:12]/scale-t)
            opt=np.linalg.norm(gain*x@ref.T+t-y)
            actual=np.linalg.norm(v[12]*x@r.T+v[9:12]/scale-y)
            record(name+'_RMS_gap',(actual-opt)/np.sqrt(len(x)))
    print(bits,len(twists),'twists',len(clouds),'clouds per fit',errors,flush=True)
    for key,value in errors.items():
        bound=(1e-12 if bits==64 else 1e-4) if key.endswith(('_R','_normalized')) else (2e-12 if bits==64 else 3e-5)
        assert value<bound,(bits,key,value,bound)
