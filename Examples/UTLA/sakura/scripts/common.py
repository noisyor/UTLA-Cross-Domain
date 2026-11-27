import ast, hashlib, json, os, pathlib
import numpy as np
import torch
from torch import nn

ROOT=pathlib.Path(__file__).resolve().parents[1]
RUN_ROOT=pathlib.Path(os.environ.get('UTLA_RUN_ROOT', ROOT)).resolve()

def resolve_plan_path(value):
    path=pathlib.Path(value)
    if path.parts[0]=='Sakura-AES':
        return pathlib.Path(os.environ['UTLA_DATA_ROOT']).resolve()/path
    if path.parts[0]=='trace_only':
        return RUN_ROOT/path
    return ROOT/path
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save_json(p,value):
    p=pathlib.Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)
def normalize(x):
    x=np.asarray(x,dtype=np.float64);std=x.std(1,keepdims=True);assert (std>0).all()
    return ((x-x.mean(1,keepdims=True))/std).astype(np.float32)
notebook=json.loads((ROOT/'sources/SAKURA_CDPA_Demo.ipynb').read_text())
model_ast=ast.parse(''.join(notebook['cells'][8]['source']))
definition=next(n for n in model_ast.body if isinstance(n,ast.ClassDef) and n.name=='Net')
ns={'nn':nn,'class_num':256}
exec(compile(ast.Module(body=[definition],type_ignores=[]),'pinned_cdpa_model','exec'),ns)
BaseNet=ns['Net']
class MatchedNet(BaseNet):
    def forward(self,x):
        earlier=self.features[:8](x)
        f=self.features[8:](earlier).flatten(1)
        logits=self.final_classifier(self.classifier_1(f))
        return logits,f,earlier.flatten(1)
class Critic(nn.Module):
    def __init__(self):
        super().__init__();self.discriminator=nn.Sequential(nn.Linear(448,64),nn.SELU(),nn.Linear(64,2))
    def forward(self,x):return self.discriminator(x)
live=(ROOT/'sources/Sakura_UTLA.py').read_text();module=ast.parse(live)
nodes=[n for n in module.body if isinstance(n,ast.FunctionDef) and n.name in ['guassian_kernel','mmd_rbf']]
env={'torch':torch};exec(compile(ast.Module(body=nodes,type_ignores=[]),'live_sakura_mmd','exec'),env)
mmd=env['mmd_rbf']
class Stream:
    def __init__(self,count,seed):
        assert count%50==0;self.count=count;self.rng=torch.Generator().manual_seed(seed);self.offset=count
    def next(self):
        if self.offset==self.count:self.order=torch.randperm(self.count,generator=self.rng);self.offset=0
        value=self.order[self.offset:self.offset+50];self.offset+=50;return value.cuda()
