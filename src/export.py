"""学習結果を float16 にして一枚の HTML へ埋め込む"""
import torch,json,base64,sys,os,re,urllib.request,urllib.parse,numpy as np
here=os.path.dirname(os.path.abspath(__file__)); tr=here+'/train/'
want=[0,20,70,150,300,600,1100,2000,4000,8000]; nets=[]
def pack(sd): # 行列は [出力4つずつ][入力] のテクスチャ順
    a,b=sd['a.weight'][:,:,0,0].numpy(),sd['b.weight'][:,:,0,0].numpy(); H=a.shape[0]
    A=np.concatenate([a,sd['a.bias'].numpy()[:,None],np.zeros((H,3))],1).reshape(H//4,4,76).transpose(0,2,1)  # H/4 行 × 76 列 × 4
    B=b.T.reshape(H//4,4,4,4)                                              # H/4 行 × 4(隠れ) × 4(出力組) × 4
    bb=np.zeros((H//4,1,4)); bb[:4,0]=sd['b.bias'].numpy().reshape(4,4)
    return np.concatenate([A,B.reshape(H//4,16,4),bb],1).astype('<f2')      # 幅 93
for i in want:
    f=f'{tr}snap/{i}.pt'
    if os.path.exists(f): nets.append((i,pack(torch.load(f))))
z=torch.load((sys.argv[1] if len(sys.argv)>1 else tr+'ck.pt')); last=z['it']-1; nets=[n for n in nets if n[0]<last]+[(last,pack(z['n']))]
data=[dict(it=i,w=base64.b64encode(n.tobytes()).decode()) for i,n in nets]
src=open(here+'/src.html',encoding='utf8').read()
ch=''.join(sorted(c for c in set(src+'0123456789,') if c>' '))
req=urllib.request.Request('https://fonts.googleapis.com/css2?family=Zen+Maru+Gothic:wght@500&text='+urllib.parse.quote(ch,safe=''),headers={'User-Agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'})
u=re.findall(r'url\((.*?)\)',urllib.request.urlopen(req,timeout=20).read().decode()); assert len(u)==1,u
font=urllib.request.urlopen(u[0],timeout=20).read(); assert font[:4]==b'wOF2'
out=src.replace('/*FONT*/','/* Zen Maru Gothic, SIL Open Font License 1.1 */\n@font-face{font-family:Maru;font-weight:500;src:url(data:font/woff2;base64,'+base64.b64encode(font).decode()+') format("woff2")}').replace('/*NETS*/[]',json.dumps(data))
open(here+'/index.html','w',encoding='utf8').write(out); print('nets',[n[0] for n in nets],'H',nets[-1][1].shape,len(out)//1024,'KB')
