"""Explicit frozen-classifier transfer operations for isolated validation."""
from contextlib import contextmanager
import torch
from torch import nn

def initialize_source_classifier(target, source):
    """Copy every non-encoder state entry;fail on architecture mismatch."""
    target_state,source_state=target.state_dict(),source.state_dict()
    names=[k for k in target_state if not k.startswith('features_')]
    assert names and any(k.startswith('final_classifier.') for k in names)
    assert set(names)=={k for k in source_state if not k.startswith('features_')}
    original_features={k:v.detach().clone() for k,v in target_state.items() if k.startswith('features_')}
    for k in names:
        assert target_state[k].shape==source_state[k].shape,(k,target_state[k].shape,source_state[k].shape)
        target_state[k]=source_state[k].detach().clone()
    target.load_state_dict(target_state,strict=True)
    for name,p in target.named_parameters():p.requires_grad_(name.startswith('features_'))
    assert all(torch.equal(target.state_dict()[k],source_state[k]) for k in names)
    assert all(torch.equal(target.state_dict()[k],v) for k,v in original_features.items())
    return names

def fixed_statistics_training(model):
    model.train()
    for layer in model.modules():
        if isinstance(layer,nn.modules.batchnorm._BatchNorm):layer.eval()

@contextmanager
def frozen_parameters(model):
    params=list(model.parameters());original=[p.requires_grad for p in params]
    try:
        for p in params:p.requires_grad_(False)
        yield
    finally:
        for p,value in zip(params,original):p.requires_grad_(value)

def feature_outputs(model,inputs):
    """Use the model's own forward/preprocessing;tap true classifier input."""
    stages=[(int(n.split('_')[1]),m) for n,m in model.named_children() if n.startswith('features_') and n.split('_')[1].isdigit()]
    assert stages and hasattr(model,'final_classifier')
    capture={}
    def encoder_hook(module,args,value):
        assert 'encoder' not in capture,'Encoder invoked more than once'
        capture['encoder']=value.flatten(1)
    def penultimate_hook(module,args):
        assert len(args)==1 and 'penultimate' not in capture
        capture['penultimate']=args[0]
    hooks=[max(stages,key=lambda x:x[0])[1].register_forward_hook(encoder_hook),model.final_classifier.register_forward_pre_hook(penultimate_hook)]
    try:
        result=model(inputs)
    finally:
        for hook in hooks:hook.remove()
    logits=result[0] if isinstance(result,(tuple,list)) else result
    assert set(capture)=={'encoder','penultimate'}
    assert logits.ndim==capture['encoder'].ndim==capture['penultimate'].ndim==2
    assert all(torch.isfinite(v).all() for v in [logits,*capture.values()])
    return logits,capture['encoder'],capture['penultimate']

def adversarial_encoder_loss(critic,target_features):
    """Freeze critic weights while retaining the input gradient graph."""
    assert target_features.requires_grad
    with frozen_parameters(critic):
        logits=critic(target_features)
        loss=nn.functional.cross_entropy(logits,torch.ones(len(logits),dtype=torch.long,device=logits.device))
    return loss
