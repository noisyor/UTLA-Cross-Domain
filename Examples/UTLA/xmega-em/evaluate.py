"""Assess fixed target states on a separate XMEGA device attack set."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr

from model import UTLA_Net


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):
            h.update(part)
    return h.hexdigest()


def nge_report(values, hypotheses, true_key):
    """Paper-style analytic GE from additive candidate log-likelihoods."""
    count=len(values)
    scores=values[np.arange(count)[:,None],hypotheses]
    delta=np.delete(scores-scores[:,true_key:true_key+1],true_key,axis=1)
    mean,variance=delta.mean(0),delta.var(0)
    ratio=np.divide(mean,np.sqrt(variance),out=np.zeros(255),where=variance>0)
    ratio[(variance==0)&(mean>0)]=np.inf
    ratio[(variance==0)&(mean<0)]=-np.inf
    curve=1+ndtr(np.sqrt(np.arange(1,count+1))[:,None]*ratio).sum(1)
    def first(threshold):
        matches=np.flatnonzero(curve<=threshold)
        return int(matches[0]+1) if len(matches) else None
    def rank(size):
        totals=scores[:size].sum(0)
        return 1+int((totals>totals[true_key]).sum())
    return {'nge_paper_integer_ge1':first(np.nextafter(2.0,0.0)),
            'nge_ge_at_most_1_01':first(1.01),
            'ge_49':float(curve[48]),'ge_50':float(curve[49]),
            'ge_full':float(curve[-1]),'rank_49':rank(49),
            'rank_50':rank(50),'rank_full':rank(count)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--attack',type=Path,required=True)
    parser.add_argument('--training',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--task',type=int,required=True)
    args=parser.parse_args()
    code=Path(__file__).resolve().parent
    plan=json.loads((code/'plan.json').read_text())
    task=plan['tasks'][args.task]
    training=json.loads((args.training/'training_review.json').read_text())
    assert training['task']==task and not training['target_labels_loaded']
    meta=plan['inputs'][task['target_modality']][str(task['target_device'])]
    for name in ('X_attack.npy','Y_ID_attack.npy','plaintexts_attack.npy'):
        path=args.attack/name
        assert path.stat().st_size==meta[name]['bytes'] and sha(path)==meta[name]['sha256']
    x=np.load(args.attack/'X_attack.npy',allow_pickle=False)
    y=np.load(args.attack/'Y_ID_attack.npy',allow_pickle=False).astype(np.int64)
    plain=np.load(args.attack/'plaintexts_attack.npy',allow_pickle=False)
    count_expected=10000 if task['target_modality']=='EM' else 5000
    width=1500 if task['target_modality']=='EM' else 500
    assert x.shape==(count_expected,width) and y.shape==plain.shape==(count_expected,)
    x=(x-x.mean(1,keepdims=True))/x.std(1,keepdims=True)
    if width==1500:
        start=task.get('target_window_start',450)
        assert isinstance(start,int) and 0<=start<=1000
        x=x[:,start:start+500].copy()
    else:
        assert task.get('target_window_start',0)==0
    sbox=np.asarray(json.loads((code/'sbox.json').read_text()))
    hypotheses=sbox[plain[:,None]^np.arange(256)[None,:]]
    true_key=task['target_device']
    assert np.array_equal(hypotheses[:,true_key],y)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    paths={'no_adapt':args.training/'no_adapt.pth'}
    for step in plan['training']['save_steps']:
        paths[f'adapt_{step}']=args.training/f'adapt_step_{step}.pth'
    reports=[];saved_logits={}
    for name,path in paths.items():
        model=UTLA_Net().cuda().eval().requires_grad_(False)
        state=torch.load(path,map_location='cpu')
        model.load_state_dict(state,strict=True)
        pieces=[]
        with torch.inference_mode():
            for left in range(0,count_expected,100):
                pieces.append(model(torch.from_numpy(x[left:left+100,None].copy()).cuda())[0].cpu().numpy())
        logits=np.concatenate(pieces)
        saved_logits[name]=logits
        z=logits.astype(np.float64)
        z-=z.max(1,keepdims=True)
        prob=np.exp(z);prob/=prob.sum(1,keepdims=True)
        scores=prob[np.arange(count_expected)[:,None],hypotheses]
        prefixes={}
        for count in (100,250,500,1000,2000,5000,10000):
            if count>count_expected:
                continue
            totals=scores[:count].sum(0)
            prefixes[str(count)]={'positive_top_key':int(totals.argmax()),
                                  'positive_true_key_rank':1+int((totals>totals[true_key]).sum()),
                                  'negative_top_key':int(totals.argmin()),
                                  'negative_true_key_rank':1+int((totals<totals[true_key]).sum())}
        delta=np.delete(scores-scores[:,true_key:true_key+1],true_key,axis=1)
        mean,variance=delta.mean(0),delta.var(0)
        ratio=np.divide(mean,np.sqrt(variance),out=np.zeros(255),where=variance>0)
        ratio[(variance==0)&(mean>0)]=np.inf
        ratio[(variance==0)&(mean<0)]=-np.inf
        positive_ge=float(1+ndtr(np.sqrt(count_expected)*ratio).sum())
        reports.append({'state':name,'state_sha256':sha(path),
                        'class_correct':int((prob.argmax(1)==y).sum()),
                        'positive_ge_full':positive_ge,
                        'negative_ge_full':257-positive_ge,
                        'log_likelihood_nge':nge_report(logits.astype(np.float64),hypotheses,true_key),
                        'summed_probability_nge':nge_report(prob,hypotheses,true_key),
                        'prefixes':prefixes})
    args.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.output/'logits.npz',**saved_logits)
    (args.output/'result.json').write_text(json.dumps({'task':task,'score_rule':plan['score_rule'],
        'attack_rows':count_expected,'training_review_sha256':sha(args.training/'training_review.json'),
        'logits_sha256':sha(args.output/'logits.npz'),'reports':reports},indent=2)+'\n')
    print('TRANSFER_EVAL_COMPLETE',args.task,flush=True)
    for report in reports:
        print(report['state'],report['prefixes'][str(count_expected)],report['positive_ge_full'],flush=True)


if __name__=='__main__':
    main()
