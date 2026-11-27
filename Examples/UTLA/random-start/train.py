"""Train a freshly initialized encoder using traces and a fixed source model."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from common import features, manifest, mmd, save_json, sha, state
from core import initialize_source_classifier, adversarial_encoder_loss
from isolation import restrict
from model import UTLA_Net
from step_evidence import snapshot, finish_step


def random_encoder(module):
    if isinstance(module, nn.Conv1d):
        nn.init.kaiming_normal_(module.weight, nonlinearity='selu')
        nn.init.constant_(module.bias, 1)
    elif isinstance(module, nn.BatchNorm1d):
        module.reset_running_stats()
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 1)


def vector_grad(loss, named_parameters, earlier_layer=False):
    parameters = [p for _, p in named_parameters]
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=earlier_layer)
    for (name, _), gradient in zip(named_parameters, gradients):
        if gradient is None:
            assert earlier_layer and name.startswith('features_4.')
    vector = torch.cat([(g.detach() if g is not None else torch.zeros_like(p)).flatten().cpu()
                        for g, p in zip(gradients, parameters)])
    assert torch.isfinite(vector).all() and vector.norm() > 0
    return vector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--forbidden', nargs='+', required=True)
    opts = parser.parse_args()
    package, out = opts.package.resolve(), opts.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'runtime').mkdir()
    for name in ['TMPDIR', 'TEMP', 'TMP', 'CUDA_CACHE_PATH', 'XDG_CACHE_HOME']:
        os.environ[name] = str(out / 'runtime')
    import tempfile
    tempfile.tempdir = str(out / 'runtime')
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    warmup = nn.Conv1d(1, 8, 1).cuda()
    warmup(torch.zeros(2, 1, 500, device='cuda')).sum().backward()
    torch.cuda.synchronize()
    del warmup
    isolation = restrict(package, out, sys.prefix)
    denied = []
    for path in opts.forbidden:
        try:
            fd = os.open(path, os.O_RDONLY)
        except PermissionError:
            denied.append(path)
        else:
            os.close(fd)
            raise AssertionError('A forbidden file remained readable')
    assert len(denied) == len(opts.forbidden) and len(denied) >= 5
    isolation['denied_read_probes'] = denied
    save_json(out / 'isolation_review.json', isolation)
    cfg = json.loads((package / 'training_plan.json').read_text())['training']
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    source_x = torch.from_numpy(np.load(package / 'source_traces.npy', allow_pickle=False)).unsqueeze(1).cuda()
    target_x = torch.from_numpy(np.load(package / 'target_traces.npy', allow_pickle=False)).unsqueeze(1).cuda()
    assert source_x.shape == target_x.shape == (20000, 1, 500)
    source_state = torch.load(package / 'source_state.pth', map_location='cpu', weights_only=True)['model_state_dict']
    source = UTLA_Net().cuda()
    source.load_state_dict(source_state, strict=True)
    source.eval().requires_grad_(False)
    source_enc, source_pen = [], []
    with torch.no_grad():
        for start in range(0, len(source_x), 100):
            outputs = source(source_x[start:start+100])
            enc, pen = outputs[1], outputs[2]
            source_enc.append(enc)
            source_pen.append(pen)
    source_enc, source_pen = torch.cat(source_enc), torch.cat(source_pen)
    assert source_enc.shape == (20000, 192) and source_pen.shape == (20000, 256)
    torch.manual_seed(opts.seed)
    torch.cuda.manual_seed_all(opts.seed)
    template = UTLA_Net()
    for name, layer in template.named_children():
        if name.startswith('features_'):
            layer.apply(random_encoder)
    classifier_keys = initialize_source_classifier(template, source.cpu())
    template_state = template.state_dict()
    for name in dict(template.named_buffers()):
        template_state[name] = source_state[name].clone()
    template.load_state_dict(template_state, strict=True)
    base = state(template)
    buffers = {name: value.clone() for name, value in template.named_buffers()}
    for name, value in buffers.items():
        assert torch.equal(value, source_state[name])
    assert all(torch.equal(base[name], source_state[name]) for name in classifier_keys)
    torch.save(base, out / 'clean_no_adapt.pth')
    save_json(out / 'initialization_review.json', {
        'mode': 'random_encoder_parameters_source_buffers', 'seed': opts.seed,
        'target_supervision_in_initialization': False,
        'source_classifier_copied': True, 'source_encoder_copied': False,
        'fresh_normalization_buffers': False, 'source_normalization_buffers_retained': True, 'source_sha256': sha(package / 'source_state.pth'),
        'encoder_parameter_initialization': 'random', 'added_parameter_perturbation': False})
    assert opts.variant in ('clean_no_adapt', 'clean_adapt')
    initial = base
    history, proof = [], []
    steps = 0
    started = time.monotonic()
    if opts.variant.endswith('_adapt') and not opts.variant.endswith('_no_adapt'):
        torch.manual_seed(opts.seed)
        torch.cuda.manual_seed_all(opts.seed)
        model = UTLA_Net().cuda()
        model.load_state_dict(initial, strict=True)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith('features_'))
        critic = nn.Sequential(nn.Linear(192, cfg['critic_hidden']), nn.SELU(), nn.Linear(cfg['critic_hidden'], 2)).cuda()
        named_e = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        parameters = [p for _, p in named_e]
        opt_e = torch.optim.SGD(parameters, lr=cfg['encoder_lr'], momentum=cfg['encoder_momentum'], weight_decay=cfg['weight_decay'])
        opt_d = torch.optim.SGD(critic.parameters(), lr=cfg['discriminator_lr'], momentum=cfg['discriminator_momentum'], weight_decay=cfg['weight_decay'])
        order_rng = torch.Generator().manual_seed(opts.seed)
        domain_labels = torch.cat([torch.ones(50), torch.zeros(50)]).long().cuda()
        for epoch in range(1, cfg['epochs']+1):
            source_order = torch.randperm(len(source_x), generator=order_rng)
            target_order = torch.randperm(len(target_x), generator=order_rng)
            losses = []
            model.train()
            for start in range(0, len(target_x), 50):
                si, ti = source_order[start:start+50], target_order[start:start+50]
                se, sp, tx = source_enc[si], source_pen[si], target_x[ti]
                record = start in (0, len(target_x)-50)
                if record:
                    evidence_dir = out / 'steps' / f'{epoch:03d}_{start//50+1:03d}'
                    evidence_dir.mkdir(parents=True)
                critic.train().requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)
                with torch.no_grad():
                    _, te, _ = features(model, tx)
                d_loss = nn.functional.cross_entropy(critic(torch.cat([se, te])), domain_labels)
                assert torch.isfinite(d_loss)
                if record:
                    d_before = snapshot(list(critic.named_parameters()), opt_d, cfg['discriminator_lr'], cfg['discriminator_momentum'])
                d_loss.backward()
                if record:
                    d_before['gradient'] = torch.cat([p.grad.detach().flatten().cpu() for p in critic.parameters()])
                opt_d.step()
                if record:
                    d_report = finish_step(evidence_dir, 'critic', list(critic.named_parameters()), opt_d, d_before)
                critic.requires_grad_(False)
                opt_e.zero_grad(set_to_none=True)
                outputs = model(tx)
                te, tp = outputs[1], outputs[2]
                adversarial = adversarial_encoder_loss(critic, te)
                first, second = mmd(se, te), mmd(sp, tp)
                total = adversarial + 2*first + 0.05*second
                assert torch.isfinite(total)
                if record:
                    e_before = snapshot(named_e, opt_e, cfg['encoder_lr'], cfg['encoder_momentum'])
                    components = {name: vector_grad(loss, named_e, earlier_layer=(name == 'penultimate_mmd')) for name, loss in [
                        ('adversarial', adversarial), ('encoder_mmd', 2*first), ('penultimate_mmd', 0.05*second)]}
                total.backward()
                assert all(p.grad is None for name, p in model.named_parameters() if not name.startswith('features_'))
                assert all(torch.isfinite(p.grad).all() for p in parameters)
                if record:
                    e_before['gradient'] = torch.cat([p.grad.detach().flatten().cpu() for p in parameters])
                    assert torch.allclose(sum(components.values()), e_before['gradient'], atol=2e-5, rtol=2e-4)
                opt_e.step()
                with torch.no_grad():
                    post_outputs = model(tx)
                    assert all(torch.isfinite(value).all() for value in post_outputs)
                steps += 1
                if record:
                    e_report = finish_step(evidence_dir, 'encoder', named_e, opt_e, e_before, components)
                    proof.append({'epoch': epoch, 'step': steps, 'encoder': e_report, 'critic': d_report})
                    np.savez(evidence_dir / 'batch_rows.npz', source=si.numpy(), target=ti.numpy())
                losses.append([float(d_loss.detach()), float(adversarial.detach()), float(first.detach()), float(second.detach())])
            entry = {'epoch': epoch, 'steps': steps, 'mean_losses_D_ADDA_MMD_features_4_MMD_features_3': np.mean(losses, axis=0).tolist(), 'elapsed_seconds': time.monotonic()-started}
            history.append(entry)
            print('EPOCH', entry, flush=True)
            if epoch in cfg['save_epochs']:
                torch.save(state(model), out / f'{condition}_epoch_{epoch:03d}.pth')
        final = state(model)
        assert steps == cfg['epochs'] * cfg['steps_per_epoch']
        assert all(torch.equal(final[name], source_state[name]) for name in classifier_keys)
        assert any(not torch.equal(final[name], initial[name]) for name in encoder_param_names)
        assert all(int(final[name]) == int(initial[name]) + 3*steps for name in buffers if name.endswith('num_batches_tracked'))
        torch.save(final, out / (opts.variant + '.pth'))
    assert all(torch.equal(state(source)[name], value) for name, value in source_state.items())
    save_json(out / 'history.json', history)
    save_json(out / 'optimizer_proof.json', proof)
    save_json(out / 'training_review.json', {
        'variant': opts.variant, 'training_seed': opts.seed, 'initialization': 'random_encoder_parameters_source_buffers',
        'target_trained_state_loaded': False, 'classifier_unchanged': True, 'source_model_unchanged': True,
        'target_labels_loaded': False, 'target_plaintexts_loaded': False, 'target_key_used': False,
        'evaluation_performed': False, 'source_rows': [0, 20000], 'target_rows': [0, 20000],
        'optimizer_steps': steps, 'epochs': cfg['epochs'] if steps else 0,
        'recorded_update_count': len(proof), 'selection': 'fixed_final_epoch_25',
        'normalization_statistics_updated': bool(steps), 'elapsed_seconds': time.monotonic()-started,
        'reported_model': opts.variant + '.pth', 'functional_pass': True})
    manifest(out)


if __name__ == '__main__':
    main()
