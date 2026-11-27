"""Full vector evidence for the declared first SGD update."""
import numpy as np
import torch


def loss_values(a,b,c):
    return dict(ADDA=float(a),MMD_encoder=float(b),MMD_penultimate=float(c),weighted_total=float(a+2*b+0.05*c))


def snapshot(named, opt, expected_lr=0.001, expected_momentum=0.9):
    assert len(opt.param_groups)==1
    group=opt.param_groups[0]
    assert group['lr']==expected_lr and group['momentum']==expected_momentum and group['weight_decay']==0.0005
    assert not group['nesterov'] and group['dampening']==0 and not group['maximize']
    prior=torch.cat([(opt.state[p]['momentum_buffer'].detach().flatten().cpu() if 'momentum_buffer' in opt.state[p] else torch.zeros(p.numel())) for _,p in named])
    return {'momentum':expected_momentum,'lr':expected_lr,'prior':prior,'before':torch.cat([p.detach().flatten().cpu() for _,p in named]),
            'names':[n for n,_ in named], 'shapes':[list(p.shape) for _,p in named],
            'sizes':[p.numel() for _,p in named]}


def finish_step(out,label,named,opt,record,components=None):
    before=record['before']; grad=record['gradient']; decay=0.0005*before
    after=torch.cat([p.detach().flatten().cpu() for _,p in named])
    has_buffer=record['momentum']>0
    if has_buffer:
        momentum=torch.cat([opt.state[p]['momentum_buffer'].detach().flatten().cpu() for _,p in named])
    else:
        assert all('momentum_buffer' not in opt.state[p] for _,p in named)
        momentum=torch.zeros_like(grad)
    prior_contribution=record['momentum']*record['prior']
    direction=grad+decay+prior_contribution; expected=-record['lr']*direction; actual=after-before
    if has_buffer:assert torch.allclose(momentum,direction,atol=2e-6,rtol=2e-5)
    assert torch.allclose(after,before+expected,atol=2e-7,rtol=2e-6)
    arrays={'before':before,'after':after,'combined_gradient':grad,'decay_contribution':decay,
            'prior_momentum_contribution':prior_contribution,'new_momentum_buffer':momentum,
            'effective_direction':direction,'expected_update':expected,'actual_update':actual}
    if components: arrays.update({'weighted_'+k:v for k,v in components.items()})
    assert all(torch.isfinite(v).all() for v in arrays.values())
    # Separate arrays bound each file size and make independent review straightforward.
    for key,value in arrays.items():
        assert value.numel()*value.element_size()<50_000_000
        np.save(out/f'{label}_{key}.npy',value.numpy())
    tensors=[]; offset=0
    for name,shape,size in zip(record['names'],record['shapes'],record['sizes']):
        sl=slice(offset,offset+size); w=float(before[sl].double().norm()); u=float(actual[sl].double().norm())
        tensors.append({'name':name,'shape':shape,'offset':offset,'size':size,'parameter_norm':w,
                        'actual_update_norm':u,'relative_update':u/w if w else None})
        offset+=size
    cos={}
    if components:
        for a,v in components.items():
            for b,w in components.items():
                cos[a+':'+b]=float(torch.dot(v.double(),w.double())/(v.double().norm()*w.double().norm()))
    return {'momentum':record['momentum'],'momentum_buffer_present':has_buffer,'learning_rate':record['lr'],'tensors':tensors,'norms':{k:float(v.double().norm()) for k,v in arrays.items()},
            'pairwise_weighted_cosines':cos,'momentum_semantics':'Effective direction is gradient+decay+momentum contribution. Zero-momentum encoder has no buffer; saved new_momentum_buffer is an explicit zero placeholder, not the effective direction.',
            'combined_sum_max_error':float((sum(components.values())-grad).abs().max()) if components else None,
            'update_reconstruction_max_error':float((after-(before+expected)).abs().max())}


def bandwidth(source,target):
    total=torch.cat([source,target]);distance=((total[:,None]-total[None,:])**2).sum(2)
    n=len(total)
    return (distance.detach().sum()/(n*n-n)).clamp_min(1e-12)/4


def fixed_mmd(source,target,bw):
    total=torch.cat([source,target]);distance=((total[:,None]-total[None,:])**2).sum(2)
    kernels=sum(torch.exp(-distance/(bw*(2**i))) for i in range(5));b=len(source)
    return (kernels[:b,:b]+kernels[b:,b:]-kernels[:b,b:]-kernels[b:,:b]).mean()
