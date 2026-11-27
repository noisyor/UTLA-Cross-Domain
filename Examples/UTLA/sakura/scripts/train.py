"""UTLA target-encoder adaptation, physically staged trace-only target inputs."""
import argparse,datetime,json,pathlib,time,traceback
import numpy as np
import torch
from torch import nn
from common import ROOT,RUN_ROOT,MatchedNet,Critic,Stream,mmd,normalize,resolve_plan_path,sha,save_json
p=argparse.ArgumentParser();p.add_argument('--task',type=int,required=True);a=p.parse_args()
plan=json.loads((ROOT/'plan.json').read_text());task=plan['tasks'][a.task];s,t=task['source'],task['target']
out=RUN_ROOT/'runs'/f'{s}_to_{t}';out.mkdir(parents=True,exist_ok=True)
assert not (out/'training.json').exists(),'Refusing to overwrite a training run'
record={'task':task,'status':'running','completed':False,'start_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'driver_sha256':sha(__file__),'common_sha256':sha(ROOT/'scripts/common.py'),'plan_sha256':sha(ROOT/'plan.json'),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'target_labels_loaded':False,'attack_assessment_performed_during_training':False}
save_json(out/'training.json',record)
try:
    torch.set_num_threads(2);torch.manual_seed(42);torch.cuda.manual_seed(42)
    source_path=resolve_plan_path(plan['models'][str(s)]['path']);assert sha(source_path)==plan['models'][str(s)]['sha256']
    state=torch.load(str(source_path),map_location='cpu')['model_state_dict']
    target=MatchedNet().cuda();source=MatchedNet().cuda();critic=Critic().cuda()
    target.load_state_dict(state,strict=True);source.load_state_dict(state,strict=True);source.eval().requires_grad_(False)
    assert all(torch.equal(target.state_dict()[k],v) for k,v in source.state_dict().items())
    for part in [target.classifier_1,target.final_classifier]:part.requires_grad_(False)
    frozen_classifier={k:v.cpu().clone() for k,v in target.state_dict().items() if k.startswith(('classifier_1.','final_classifier.'))}
    source_initial={k:v.cpu().clone() for k,v in source.state_dict().items()}
    enc=list(target.features.parameters());criterion=nn.CrossEntropyLoss()
    psource=resolve_plan_path(plan['inputs'][f'{s}/X_train.npy']['path']);assert sha(psource)==plan['inputs'][f'{s}/X_train.npy']['sha256']
    xs=np.load(str(psource),mmap_mode='r');sf=torch.empty((85000,448),device='cuda');se=torch.empty((85000,704),device='cuda')
    start=time.time()
    with torch.no_grad():
        for left in range(0,85000,50):
            x=torch.from_numpy(normalize(xs[left:left+50])[:,None]).cuda();_,f,e=source(x);sf[left:left+50]=f;se[left:left+50]=e
        x=torch.from_numpy(normalize(xs[:50])[:,None]).cuda();_,f,e=source(x);assert torch.equal(f,sf[:50]) and torch.equal(e,se[:50])
    del xs,x
    ptarget=resolve_plan_path(plan['inputs'][f'target{t}_200']['path']);assert sha(ptarget)==plan['inputs'][f'target{t}_200']['sha256']
    xt=torch.from_numpy(np.load(str(ptarget))[:,None]).cuda();assert xt.shape==(200,1,1000)
    print('SOURCE_CACHE_READY',time.time()-start,flush=True)
    def optimizers(divisor=1):
        return torch.optim.SGD(critic.parameters(),lr=1e-5/divisor,weight_decay=0.0005,momentum=0.9),torch.optim.SGD(enc,lr=1e-3/divisor,weight_decay=0.0005,momentum=0.9)
    optd,opte=optimizers();ss=Stream(85000,42);ts=Stream(200,43);history=[];steps=0
    def grad_norm(loss):
        grads=torch.autograd.grad(loss,enc,retain_graph=True,allow_unused=True)
        return float(torch.sqrt(sum((g.detach()**2).sum() for g in grads if g is not None)).cpu()) if any(g is not None for g in grads) else 0.0
    for epoch in range(1,21):
        target.train();critic.train();source.eval()
        if epoch>15:optd,opte=optimizers(10)
        sums=np.zeros(4);start=time.time()
        for step in range(1700):
            si=ss.next();ti=ts.next();fs,es=sf[si],se[si];tx=xt[ti]
            optd.zero_grad()
            with torch.no_grad():_,ft,_=target(tx)
            domains=torch.cat((torch.ones(50,device='cuda',dtype=torch.long),torch.zeros(50,device='cuda',dtype=torch.long)))
            dloss=criterion(critic(torch.cat((fs,ft)).detach()),domains);assert torch.isfinite(dloss);dloss.backward();optd.step()
            opte.zero_grad();_,ft,et=target(tx)
            adv=criterion(critic(ft),torch.ones(50,device='cuda',dtype=torch.long))
            m1=mmd(fs,ft);m2=mmd(es,et);loss=adv+0.05*m1+2*m2
            assert torch.isfinite(loss)
            if steps==0:
                detached=criterion(critic(ft.detach()),torch.ones(50,device='cuda',dtype=torch.long))
                probe={'adversarial_encoder_grad_norm':grad_norm(adv),'encoder_mmd_grad_norm':grad_norm(m1),'earlier_mmd_grad_norm':grad_norm(m2),'detached_adversarial_encoder_grad_norm':grad_norm(detached)}
                assert all(np.isfinite(v) for v in probe.values());assert all(probe[k]>0 for k in ['adversarial_encoder_grad_norm','encoder_mmd_grad_norm','earlier_mmd_grad_norm']);assert probe['detached_adversarial_encoder_grad_norm']==0
                save_json(out/'gradient_check.json',probe);print('GRADIENT_CHECK',json.dumps(probe),flush=True)
            loss.backward();opte.step();steps+=1
            # The released function performs this third target forward for its
            # post-update discriminator diagnostic; retain its BN update.
            with torch.no_grad():target(tx)
            sums+=np.array([float(dloss.detach().cpu()),float(adv.detach().cpu()),float(m1.detach().cpu()),float(m2.detach().cpu())])
        assert all(torch.equal(target.state_dict()[k].cpu(),v) for k,v in frozen_classifier.items())
        assert all(torch.equal(source.state_dict()[k].cpu(),v) for k,v in source_initial.items())
        hist={'epoch':epoch,'updates':steps,'seconds':time.time()-start,'mean_critic_loss':sums[0]/1700,'mean_adversarial_loss':sums[1]/1700,'mean_encoder_mmd':sums[2]/1700,'mean_earlier_mmd':sums[3]/1700};history.append(hist)
        save_json(out/'progress.json',{'epoch':epoch,'total_epochs':20,'updates':steps,'history':history});print('UTLA_PROGRESS',json.dumps(hist),flush=True)
        if epoch in [5,10,15,20]:torch.save({'epoch':epoch,'updates':steps,'model_state_dict':target.state_dict()},str(out/f'target_epoch{epoch}.pth'))
    final=out/'target_epoch20.pth'
    record.update(completed=True,status='completed',end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),updates=steps,epochs=20,source_model_sha256=sha(source_path),final_model_sha256=sha(final),source_unchanged=True,classifier_unchanged=True,initial_target_equal_source=True,cached_source_features_match_fresh=True)
    save_json(out/'training.json',record);print('UTLA_TRAIN_COMPLETED',s,t,flush=True)
except Exception as error:
    record.update(status='failed',error=repr(error),traceback=traceback.format_exc());save_json(out/'training.json',record);raise
