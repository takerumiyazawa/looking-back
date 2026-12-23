"""一粒から育ち、傷を治し、合図で姿を変える規則を学ぶ（Neural Cellular Automata; Mordvintsev et al. 2020 の手法）"""
import torch,torch.nn.functional as F,numpy as np,time,sys,os,json
from targets import *
torch.set_num_threads(2); torch.manual_seed(7); np.random.seed(7)
C,HID,NC=16,192,8
T=torch.tensor(np.stack([arr(f()) for f in FORMS]))
GZ=[(x/2,y/2) for y in range(-2,3) for x in range(-2,3)]; TE=torch.tensor(np.stack([arr(eye(*g)) for g in GZ]))
k=torch.tensor([[0,0,0],[0,1,0],[0,0,0.]]); sx=torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1.]])/8; lp=torch.tensor([[1,2,1],[2,-12,2],[1,2,1.]])/8
KER=torch.stack([k,sx,sx.T,lp]).repeat(C,1,1)[:,None]
OFF=torch.tensor([a*(G+2)+b for a in(-1,0,1) for b in(-1,0,1)]); K9=torch.stack([k,sx,sx.T,lp]).reshape(4,9)
class CA(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.a=torch.nn.Conv2d(C*4+NC,HID,1); s.b=torch.nn.Conv2d(HID,C,1); torch.nn.init.zeros_(s.b.weight); torch.nn.init.zeros_(s.b.bias)
    def forward(s,x,c):
        live=F.max_pool2d(x[:,3:4],3,1,1)>.1
        # 生きていて今回更新される細胞だけを、その周囲9マスから計算する（全体を計算して隠すのと同じ結果）
        n=x.shape[0]; m=(F.pad((live&(torch.rand(n,1,G,G)<.5))[:,0],(1,1,1,1))).reshape(-1).nonzero()[:,0]; W=G+2
        X=F.pad(x,(1,1,1,1)).permute(0,2,3,1).reshape(-1,C)
        nb=X.index_select(0,(m[:,None]+OFF).reshape(-1)).view(-1,9,C)
        y=torch.matmul(K9,nb).transpose(1,2).reshape(-1,C*4)
        y=torch.cat([y,c[m//(W*W),:,0,0]],1)
        h=F.linear(F.relu(F.linear(y,s.a.weight[:,:,0,0],s.a.bias)),s.b.weight[:,:,0,0],s.b.bias)
        x=X.index_add(0,m,h).view(n,W,W,C)[:,1:-1,1:-1].permute(0,3,1,2)
        return x*(live&(F.max_pool2d(x[:,3:4],3,1,1)>.1))
def seed(n): x=torch.zeros(n,C,G,G); x[:,3:,G//2,G//2]=1; return x
def cond(f,g):
    c=torch.zeros(len(f),NC); c[torch.arange(len(f)),f]=1
    e=f==4; gz=torch.tensor(GZ); c[e,6:]=gz[g[e]]; return c
def target(f,g): t=T[f].clone(); e=f==4; t[e]=TE[g[e]]; return t
if __name__=='__main__':
    N,B=int(sys.argv[1]),8; net=CA(); opt=torch.optim.Adam(net.parameters(),2e-3); P=256
    sch=torch.optim.lr_scheduler.MultiStepLR(opt,[int(N*.4),int(N*.7),int(N*.9)],.4)
    pool=seed(P); pf=torch.randint(0,6,(P,)); pg=torch.randint(0,25,(P,)); it0=0; log=[]
    if os.path.exists('ck.pt') and '--resume' in sys.argv:
        z=torch.load('ck.pt'); net.load_state_dict(z['n']);opt.load_state_dict(z['o']);sch.load_state_dict(z['s']);pool,pf,pg,it0,log=z['pool'],z['pf'],z['pg'],z['it'],z['log']
    EYE='--eye' in sys.argv # 仕上げ: 目の比重を上げる
    if EYE:
        for q in opt.param_groups: q['lr']=1e-3
        opt.param_groups[0]['initial_lr']=1e-3; M=N-it0; sch=torch.optim.lr_scheduler.MultiStepLR(opt,[int(M*.5),int(M*.75),int(M*.9)],.4)
    os.makedirs('snap',exist_ok=True); yy,xx=torch.meshgrid(torch.arange(G),torch.arange(G),indexing='ij'); t0=time.time()
    SN={8000,10000,0,10,20,40,70,100,150,200,300,400,600,800,1100,1500,2000,3000,4000,5000,6000,8000}
    for it in range(it0,N+1):
        if it in SN: torch.save(net.state_dict(),f'snap/{it}.pt')
        ix=torch.from_numpy(np.random.choice(P,B,False)); x=pool[ix].clone(); f,g=pf[ix].clone(),pg[ix].clone()
        with torch.no_grad():
            L=((x[:,:4]-target(f,g))**2).mean((1,2,3)); o=L.argsort(descending=True); x,f,g,ix=x[o],f[o],g[o],ix[o]
            x[0]=seed(1)[0]; f[0]=it%6
            if EYE and it%2: f[0]=4; g[0]=np.random.randint(25)
            if EYE: f[1]=4; g[1]=np.random.randint(25)
            if EYE and x[1,3].amax()<.1: x[1]=seed(1)[0]
            dead=x[:,3].amax((1,2))<.1; x[dead]=seed(1)
            if it>500:
                for j in(2,3,4):   # 姿を変える／視線を動かす
                    if f[j]==4 and np.random.rand()<.5: g[j]=np.random.randint(25)
                    else: f[j]=(f[j]+1)%6 if np.random.rand()<.6 else np.random.randint(6)
                for j in(6,7):     # 傷
                    cx,cy,r=np.random.uniform(10,38),np.random.uniform(10,38),np.random.uniform(4,11); x[j]*=((xx-cx)**2+(yy-cy)**2>r*r)
        c=cond(f,g)[:,:,None,None].expand(-1,-1,G,G); t=target(f,g)
        n=np.random.randint(48,73); loss=0
        for s in range(n):
            x=net(x,c)
            if s==n-1 or s==n-9: loss=loss+(((x[:,:4]-t)**2).mean((1,2,3))*(1+2.*EYE*(f==4))).mean()*.5
        reg=((x-x.clamp(-2,2))**2).mean(); (loss+reg*.1).backward()
        for q in net.parameters(): q.grad/=q.grad.norm()+1e-8
        opt.step(); opt.zero_grad(); sch.step()
        pool[ix]=x.detach(); pf[ix]=f; pg[ix]=g; log.append(round(loss.item(),6))
        if it%100==0:
            print(it,f'loss {np.mean(log[-100:]):.5f} {time.time()-t0:.0f}s',flush=True)
            torch.save(dict(n=net.state_dict(),o=opt.state_dict(),s=sch.state_dict(),pool=pool,pf=pf,pg=pg,it=it+1,log=log),'ck.tmp'); os.replace('ck.tmp','ck.pt')
