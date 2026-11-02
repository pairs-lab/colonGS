#!/usr/bin/env python3
"""SC16 architecture, optimizer/EMA ordering, U8 and cold-reload preflight.

Synthetic checks run by default. --run-dir and --dataset additionally verify a
native fresh smoke output through the real checkpoint loader and renderer.
"""
import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from utils.exact_split_branchpoint import digest


def trihead_checks(device):
    from utils.trihead import SC16TriHead, micro_penalty
    rows = 96
    colors = torch.rand(rows, 3, device=device)
    embedding = torch.randn(rows, 16, device=device, requires_grad=True)
    indices = torch.randint(0, 2000, (rows, 4), device=device)
    weights = torch.softmax(torch.randn(rows, 4, device=device), 1)
    half_extent = torch.tensor([1., 2., 3.], device=device)
    summaries = {}
    for dataset, start, duration, cap in [('dynamic', 10000, 2000, .002), ('c3vd', 6000, 4000, .005)]:
        app = SC16TriHead(SimpleNamespace(sc16_dataset=dataset), 2000).to(device)
        assert sum(p.numel() for p in app.parameters()) == 23177
        (colored, gain), offset, raw = app.forward_micro(.4, colors, embedding, indices, weights, half_extent)
        assert torch.equal(colored, colors) and not gain.any() and not offset.any()
        # A nonzero raw head distinguishes amplitude gating from zero initialization.
        with torch.no_grad():
            app.micro_head.bias.fill_(.7)
        for step, expected_alpha in [(1, 0.), (start, 0.), (start + duration // 2, .5), (start + duration, 1.)]:
            app.micro_iteration.fill_(step)
            (colored, gain), offset, raw = app.forward_micro(.4, colors, embedding, indices, weights, half_extent)
            torch.testing.assert_close(offset, expected_alpha * cap * half_extent * raw)
            assert (offset.abs() <= cap * half_extent + 1e-8).all()
            assert (gain.abs() <= .5).all()
        loss = colored.square().mean() + offset.square().mean() + micro_penalty(raw)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in app.parameters())
        assert torch.isfinite(embedding.grad).all()
        summaries[dataset] = dict(parameters=23177, micro_schedule_pass=True, finite_gradients=True)
    return summaries


def training_step_checks(device):
    from utils.sc16 import build_pca48_sc16, compute_sc16_m2_loss
    from baseline.training import gradients_step
    xyz = torch.nn.Parameter(torch.randn(96, 3, device=device))
    indices = torch.arange(4, device=device).expand(96, -1)
    weights = torch.full((96, 4), .25, device=device)
    state = build_pca48_sc16(xyz, indices, weights, chunk_size=32)
    model = SimpleNamespace(_xyz=xyz, sc16_state=state, fine_optimizer_steps=0)
    model.optimizer = torch.optim.Adam([dict(params=[xyz], name='xyz')], lr=.01)
    graph_hash = digest({k: state[k] for k in ('sc16_idx', 'w_surf', 'sigma8_squared')})
    for step in range(1, 5):
        anchor = state['x_ema'].clone()
        prior_xyz = xyz.detach().clone()
        loss = compute_sc16_m2_loss(xyz, xyz * .2, xyz * .1, state)[0] + xyz.square().mean()
        def opacity_policy():
            assert torch.equal(state['x_ema'], anchor)
            assert torch.equal(xyz.detach(), prior_xyz)
            assert int(state['ema_updates']) == step - 1
        gradients_step(model, loss, fine_iteration=step, opacity_policy=opacity_policy)
        assert state['ema_updates'] == step == model.fine_optimizer_steps
        torch.testing.assert_close(state['x_ema'], torch.lerp(anchor, xyz.detach(), .005), rtol=0, atol=0)
        assert not state['x_ema'].requires_grad
    assert graph_hash == digest({k: state[k] for k in ('sc16_idx', 'w_surf', 'sigma8_squared')})
    assert not hasattr(model, 'closest_point_indices')
    # Serialize Adam and the EMA separately from the live tensors, then take the
    # same next update in both instances. This detects omitted optimizer moments.
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'state.pth'
        torch.save(dict(xyz=xyz.detach().cpu(), sc16=state, optimizer=model.optimizer.state_dict()), path)
        cold = torch.load(path, map_location=device, weights_only=False)
        reloaded = SimpleNamespace(_xyz=torch.nn.Parameter(cold['xyz'].clone()), sc16_state=cold['sc16'], fine_optimizer_steps=4)
        reloaded.optimizer = torch.optim.Adam([dict(params=[reloaded._xyz], name='xyz')], lr=.01)
        reloaded.optimizer.load_state_dict(cold['optimizer'])
        assert digest(model.optimizer.state_dict()) == digest(reloaded.optimizer.state_dict())
        assert torch.equal(state['x_ema'], reloaded.sc16_state['x_ema'])
        for candidate in (model, reloaded):
            x = candidate._xyz
            loss = compute_sc16_m2_loss(x, x * .2, x * .1, candidate.sc16_state)[0] + x.square().mean()
            gradients_step(candidate, loss, fine_iteration=5)
        assert torch.equal(model._xyz, reloaded._xyz)
        assert torch.equal(state['x_ema'], reloaded.sc16_state['x_ema'])
    before = digest((model._xyz, state, model.optimizer.state_dict()))
    try:
        gradients_step(model, model._xyz.square().mean(), fine_iteration=5)
    except RuntimeError:
        pass
    else:
        raise AssertionError('Duplicate production fine step was accepted')
    assert before == digest((model._xyz, state, model.optimizer.state_dict()))
    return dict(optimizer_steps=5, ema_updates=5, ema_after_step=True,
                serialized_next_step_exact=True, graph_immutable=True)


def harmonic_checks(device):
    from utils.stage12 import HarmonicNodes, register_optimizer
    rows = 96
    xyz = torch.nn.Parameter(torch.randn(rows, 3, device=device))
    model = SimpleNamespace(optimizer=torch.optim.Adam([dict(params=[xyz], name='xyz')], lr=.01))
    xyz.square().mean().backward(); model.optimizer.step(); model.optimizer.zero_grad(set_to_none=True)
    prior_state = digest(model.optimizer.state_dict())
    prior_params = [id(p) for group in model.optimizer.param_groups for p in group['params']]
    harmonic = HarmonicNodes(rows, device, True, count=2)
    harmonic.insert([dict(rows=torch.arange(a, a + 32, device=device),
                          weights=torch.full((32,), .8, device=device), parent=parent,
                          position=xyz[a].detach(), trust_radius=.1)
                     for parent, a in enumerate((0, 32))])
    model.harmonic_nodes = harmonic
    register_optimizer(model)
    assert prior_params == [id(p) for group in model.optimizer.param_groups[:-1] for p in group['params']]
    existing = copy.deepcopy(model.optimizer.state_dict())
    existing['param_groups'] = existing['param_groups'][:-1]
    assert digest(existing) == prior_state
    micro = torch.randn(rows, 3, device=device) * .001
    for time in (0., .25, .75, 1.):
        before = xyz + micro
        after = xyz + harmonic.correction(time) + harmonic.micro_factor() * micro
        assert torch.equal(before, after)
    harmonic.iteration.fill_(10500)
    torch.testing.assert_close(harmonic.micro_factor(), 1 - .5 * harmonic.influence[:, None])
    assert not harmonic.correction(.4).any()
    loss = (harmonic.correction(.4) - .01).square().mean() + harmonic.regularization()
    loss.backward()
    assert torch.isfinite(harmonic.coefficients.grad).all() and harmonic.coefficients.grad.abs().sum() > 0
    restored = HarmonicNodes.from_payload(harmonic.payload(), device)
    assert digest(restored.payload()) == digest(harmonic.payload())
    return dict(zero_shock_exact=True, existing_adam_preserved=True,
                handshake_formula=True, finite_nonzero_learning_gradient=True)


def legacy_guards():
    from scene.gaussian_model import GaussianModel
    # Calling the obsolete API must fail before it can allocate any KNN tensor.
    checked = []
    for name in ('rerun_knn', 'compute_point_cloud_normals'):
        if hasattr(GaussianModel, name):
            try:
                getattr(GaussianModel, name)(SimpleNamespace())
            except (RuntimeError, NotImplementedError):
                checked.append(name)
            else:
                raise AssertionError(f'{name} did not hard-fail')
    assert checked, 'No legacy KNN hard-fail guard was found'
    from utils.loss_utils import L_KNN99, canonical_xyz_laplacian
    for fn in (L_KNN99, canonical_xyz_laplacian):
        try:
            fn(None, None)
        except RuntimeError:
            checked.append(fn.__name__)
        else:
            raise AssertionError('Legacy KNN99 loss was accepted')
    return dict(hard_fail_guards=checked)


def cold_run_checks(run_dir, dataset, iteration):
    from baseline.checkpoint import load
    from gaussian_renderer import render
    run_dir, dataset = Path(run_dir).resolve(), Path(dataset).resolve()
    runtime = json.loads((run_dir / 'runtime.json').read_text())
    coarse = json.loads((run_dir / 'setup/coarse_audit.json').read_text())
    setup = json.loads((run_dir / 'setup/sc16.json').read_text())
    assert coarse['forward_backward'] == 100 and coarse['adam_steps'] == 99
    assert coarse['gradient_handoff_preserved']
    assert setup['build_count'] == 1 and setup['euc16_released']
    assert setup['appearance_parameters'] == 23177
    assert runtime['ema_updates'] == runtime['fine_updates'] == iteration
    assert runtime['sc16_graph_unchanged']
    assert not list(run_dir.rglob('*knn99*'))
    zero_shock = json.loads((run_dir / 'setup/harmonic_zero_shock.json').read_text())
    assert zero_shock['pass_'] and max(zero_shock['errors'].values()) < 2e-6
    rows = [json.loads(line) for line in (run_dir / 'training_metrics.jsonl').read_text().splitlines()]
    assert all(row['ema_updates'] == row['iteration'] for row in rows)
    raw = torch.load(run_dir / f'fine_state_{iteration}.pth', map_location='cpu', weights_only=False)
    model, scene, pipeline, background, config, state = load(run_dir, dataset, iteration)
    assert sum(p.numel() for p in model.appearance_model.parameters()) == 23177
    assert model.sc16_state['ema_updates'] == iteration
    assert not hasattr(model, 'euc16_idx') and 'closest_point_indices' not in vars(model)
    anchor_before = model.sc16_state['x_ema'].clone()
    graph_before = digest({key: model.sc16_state[key] for key in ('sc16_idx', 'w_surf', 'sigma8_squared')})
    optimizer_before = digest(model.optimizer.state_dict())
    with torch.no_grad():
        rendered = render(scene.getTrainCameras()[0], model, pipeline, background)
    assert all(torch.isfinite(rendered[key]).all() for key in ('render', 'depth', 'alpha', 'transformed_points'))
    assert torch.equal(anchor_before, model.sc16_state['x_ema'])
    assert model.sc16_state['ema_updates'] == iteration
    assert digest(model.optimizer.state_dict()) == optimizer_before
    assert graph_before == digest({key: model.sc16_state[key] for key in ('sc16_idx', 'w_surf', 'sigma8_squared')})
    # The production loader itself asserts saved model, optimizer, SC16 and U8
    # digests. Also verify the anchor directly, independent of those assertions.
    saved_sc16 = raw['sc16']
    assert torch.equal(saved_sc16['x_ema'], model.sc16_state['x_ema'].cpu())
    assert int(saved_sc16['ema_updates']) == iteration
    return dict(run_dir=str(run_dir), dataset=str(dataset), iteration=iteration,
                gaussians=len(model._xyz), coarse_forward_backward=100,
                coarse_adam_steps=99, ema_updates=iteration,
                cold_anchor_exact=True, native_adam_exact=True,
                render_finite=True, render_does_not_update_ema=True,
                graph_immutable=True, zero_shock=zero_shock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--iteration', type=int, default=12)
    parser.add_argument('--cold-only', action='store_true')
    args = parser.parse_args()
    if bool(args.run_dir) != bool(args.dataset):
        parser.error('--run-dir and --dataset are required together')
    torch.manual_seed(0)
    report = dict(pass_=False, torch=torch.__version__, device=args.device, checks={})
    try:
        if not args.cold_only:
            report['checks']['trihead'] = trihead_checks(args.device)
            report['checks']['training_step'] = training_step_checks(args.device)
            report['checks']['harmonic'] = harmonic_checks(args.device)
            report['checks']['legacy'] = legacy_guards()
        if args.run_dir:
            report['checks']['native_cold_reload'] = cold_run_checks(args.run_dir, args.dataset, args.iteration)
        report['pass_'] = True
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
