"""SC16_v6_clean_plus: Coarse100, fixed PCA48 SC16, Fine1 Tri-Head and EMA M2."""
import copy,json,random,time
import numpy as np
import torch
from tqdm import tqdm
from gaussian_renderer import render
from scene import Scene
from scene.gaussian_model import GaussianModel
from scene.deformation_graph import SparseDeformationGraph
from baseline.common import configuration,optimizer,preserve_rng,schedule,seed,write,protect_inputs
from baseline.data import configure as configure_data
from baseline.graphs import build_g3,build_j8
from baseline.checkpoint import save
from utils.loss_utils import TV_loss,ssim
from utils.stage10 import depth_loss
from utils.trihead import micro_penalty
from baseline.unified import (rgb_weights,depth_terms,disk_flatness,valid_depth,
    observation_gate,continuous_depth_gate,FrameLossSampler,depth_weights,flatness_weight,ema_rate,fold_rgb_weight,fold_rgb_l1)
from utils.sc16 import build_pca48_sc16,compute_coarse_euc16_loss,compute_sc16_m2_loss,update_sc16_ema
from utils.exact_split_branchpoint import model_digest,digest

def objective(m,q,cam,c,k,coarse=False):
    rgb=q['render'][None];gt=cam.original_image[:3].cuda().float()[None]
    pred=q['depth'].reshape(1,1,*q['depth'].shape[-2:]);dep=cam.original_depth.cuda().float().reshape_as(pred)
    l1=(rgb-gt).abs().mean();mse=(rgb-gt).square().mean()
    gamma=0. if coarse else m.gamma_auto
    if coarse:photo=l1
    else:
        lw,cw,sw,mw=rgb_weights(k,gamma)
        photo=lw*l1+cw*((rgb-gt).square()+1e-6).sqrt().mean()+sw*(1-ssim(rgb,gt))/2+mw*mse
    fold_loss=rgb.sum()*0
    if not coarse and fold_rgb_weight(k,gamma)>0:
        from utils.fold_diagnostics import fold_mask
        # Only the selected TRAIN camera is passed to this objective.
        if not hasattr(cam,'_clean_plus_fold_mask'):
            with torch.no_grad():cam._clean_plus_fold_mask=fold_mask(dep,valid_depth(dep))
        fold_loss=fold_rgb_weight(k,gamma)*fold_rgb_l1(rgb,gt,cam._clean_plus_fold_mask)
        photo=photo+fold_loss
    depth,depth_parts=depth_terms(pred,dep,k,gamma,coarse)
    if coarse:
        knn=compute_coarse_euc16_loss(m._xyz,m.euc16_idx);geometry_parts={}
    else:
        if q['g2g_node'] is None or q['micro_offset'] is None:
            raise RuntimeError('SC16 M2 requires actual node and effective Micro fields')
        knn,geometry_parts=compute_sc16_m2_loss(m._xyz,q['g2g_node'],q['micro_offset'],m.sc16_state,coherence=1.+.6*gamma)
    color_weight=.0001 if coarse else c.col_smooth_weight
    tv_weight=.001 if coarse else c.tv_weight
    if not coarse:
        tv_weight=(1-gamma)*tv_weight+gamma*(.001 if k<=10000 else .0005)
        if k>10000:color_weight=(1-gamma)*color_weight+gamma*.0001
    color=color_weight*(q['transformed_color']-q['transformed_color'].mean(0)).square().mean()
    flat=disk_flatness(q['log_scale_dynamic'],k,gamma,coarse)
    total=photo+depth+knn+flat+color+tv_weight*TV_loss(rgb)
    if not coarse and m.skinning is not None:total=total+.01*m.skinning.kl()
    if not coarse:total=total+micro_penalty(q['micro_raw'])
    if not coarse and hasattr(m,'harmonic_nodes'):total=total+m.harmonic_nodes.regularization()
    return total,dict(photo=photo,fold_rgb=fold_loss,L1=l1,RGB_MSE=mse,depth=depth,flat=flat,geometry=knn,**depth_parts,**geometry_parts)

def gradients_step(m,loss,perform_step=True,opacity_policy=None,fine_iteration=None):
    if hasattr(m,'sc16_state'):
        prior=getattr(m,'fine_optimizer_steps',0)
        if fine_iteration != prior+1 or m.sc16_state['ema_updates'] != prior:
            raise RuntimeError('Fine optimizer/EMA counter mismatch or duplicate step')
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite loss')
    loss.backward()
    for group in m.optimizer.param_groups:
        for param in group['params']:
            if param.grad is not None:
                if not torch.isfinite(param.grad).all():
                    raise FloatingPointError('Non-finite gradient: '+group['name'])
                torch.nn.utils.clip_grad_value_(param,.5)
    if perform_step:
        m.optimizer.step()
        if opacity_policy is not None:opacity_policy()
        if hasattr(m,'sc16_state'):
            update_sc16_ema(m._xyz,m.sc16_state,eta=ema_rate(m.gamma_auto),fine_iteration=fine_iteration)
            m.fine_optimizer_steps=fine_iteration
        m.optimizer.zero_grad(set_to_none=True)


@torch.no_grad()
def opacity_policy(m,k,initial_opacity,out):
    g=m.gamma_auto;event=None
    if k in (3000,6000,9000):
        target=m.get_opacity.clamp_max(.01)
        m._opacity.lerp_(torch.log(target/(1-target)),g)
        for key in ('exp_avg','exp_avg_sq'):m.optimizer.state[m._opacity][key].mul_(1-g)
        event='gamma_reset'
    elif k==10000:
        m._opacity.lerp_(torch.maximum(m._opacity,initial_opacity),g);event='gamma_restore'
    if hasattr(m,'stage11_boundary'):
        mask=m.stage11_boundary
        m._opacity[mask]=torch.lerp(m._opacity[mask],torch.maximum(m._opacity[mask],m.stage11_floor[mask]),g)
    if event:
        with (out/'opacity_events.jsonl').open('a') as f:f.write(json.dumps(dict(iteration=k,event=event,after_optimizer_step=True,gamma_auto=g))+'\n')


@torch.no_grad()
def metric_gate(m,s,p,b,out):
    medians=[];names=[]
    for cam in s.getTrainCameras():
        q=render(cam,m,p,b,stage='coarse');d=cam.original_depth.cuda().float().squeeze();pred=q['depth'].squeeze()
        valid=valid_depth(d,pred)&(d>1e-3)
        if valid.any():
            medians.append(((pred[valid]-d[valid]).abs()/(d[valid]+1e-4)).median());names.append(cam.image_name)
    result=continuous_depth_gate(medians);m.gamma_auto=result['gamma_auto'];m.appearance_model.set_gamma(m.gamma_auto)
    write(out/'setup/depth_calibration.json',dict(result,TRAIN_only=True,frame_names=names,gate_build_count=1,
        source='post100 completed coarse Adam updates; all TRAIN cameras; no TEST'))


def collect_selector(m,s,p,b,out):
    """A weight-frozen, arithmetic-mean pass over all TRAIN observations."""
    from baseline.selector import select
    from utils.u8_support import SelectionStatistics
    before=model_digest(m);adam=digest(m.optimizer.state_dict());statistics=SelectionStatistics(len(m._xyz),'cuda')
    cams=sorted(s.getTrainCameras(),key=lambda x:(float(x.time),x.image_name));previous=m.graph_motion_residual.deterministic_aggregation
    m.graph_motion_residual.deterministic_aggregation=True
    with preserve_rng():
        for cam in tqdm(cams,desc='10k frozen TRAIN selector'):
            q=render(cam,m,p,b);rgb=(q['render']-cam.original_image[:3].cuda().float()).abs().mean()
            d=cam.original_depth.cuda().float().squeeze();pred=q['depth'].squeeze();valid=valid_depth(d,pred)
            dl=depth_loss(pred[None,None],d[None,None],valid[None,None],.25,0.)[0]
            g=torch.autograd.grad(rgb,q['transformed_points'],retain_graph=True)[0].detach()
            v=torch.autograd.grad(dl,q['transformed_points'])[0].detach() if dl.requires_grad else torch.zeros_like(g)
            visible=q['visibility_filter']&torch.isfinite(g).all(1)&torch.isfinite(v).all(1)
            statistics.rgb[visible]+=g[visible].norm(dim=1);statistics.depth[visible]+=v[visible].norm(dim=1)
            statistics.vector[visible]+=g[visible]+v[visible];statistics.count[visible]+=1;statistics.steps+=1
            m.optimizer.zero_grad(set_to_none=True)
            del q,g,v,rgb,dl
        counts=statistics.count.clamp_min(1);statistics.rgb/=counts;statistics.depth/=counts;statistics.vector/=counts[:,None]
        times=np.unique([float(cam.time) for cam in cams]);times=times[np.rint(np.linspace(0,len(times)-1,16)).astype(int)]
        proposals,audit=select(m,statistics,times)
    m.graph_motion_residual.deterministic_aggregation=previous
    assert model_digest(m)==before and digest(m.optimizer.state_dict())==adam
    assert len(proposals)==150,'Expected150 native U8 proposals; do not relax selector thresholds'
    torch.save(dict(proposals=proposals),out/'setup/harmonic_proposals.pth')
    write(out/'setup/harmonic_selector.json',dict(audit,model_Adam_unchanged=True,source='fresh current10k model',TRAIN_views=len(cams)))
    return proposals

def insert_adaptive(m,s,p,b,c,out,initial_opacity):
    from utils.stage12 import HarmonicNodes,register_optimizer
    # The selector only reads TRAIN; no optimizer/head replacement at 10k.
    appearance_id=id(m.appearance_model);optimizer_id=id(m.optimizer)
    before_adam=digest(m.optimizer.state_dict());before_sc16=digest(m.sc16_state)
    proposals=collect_selector(m,s,p,b,out)
    from baseline.boundary import boundary_mask,boundary_gate
    m.stage11_boundary,m.boundary_vis_count=boundary_mask(m,s,p,b)
    gate=boundary_gate(m.stage11_boundary,m.boundary_vis_count,m.gamma_auto)
    m.appearance_model.micro_gate.copy_(gate)
    m.skinning.residual_scale.copy_(gate[:,None])
    m.stage11_floor=torch.minimum(initial_opacity,torch.zeros_like(initial_opacity))
    write(out/'setup/boundary_gate.json',dict(TRAIN_only=True,iteration=10000,gamma_auto=m.gamma_auto,
        definition='native low-count15% union radial-outer15%; stable particle-ID ties',
        boundary_count=int(m.stage11_boundary.sum()),admitted_count=int((m.stage11_boundary&(m.boundary_vis_count>=3)).sum()),
        blind_count=int((m.stage11_boundary&(m.boundary_vis_count<3)).sum()),
        applies_to=['Micro','U8 displacement','J8 residual logits'],native_observed=.15,native_blind=0.,outside=1.,factor_min=float(gate.min()),factor_max=float(gate.max())))
    c.position_lr_final=(1-m.gamma_auto)*4e-6+m.gamma_auto*1.6e-6
    m.configure_schedulers(c)

    assert id(m.appearance_model)==appearance_id and id(m.optimizer)==optimizer_id
    assert digest(m.optimizer.state_dict())==before_adam and digest(m.sc16_state)==before_sc16
    previous=m.graph_motion_residual.deterministic_aggregation
    m.graph_motion_residual.deterministic_aggregation=True
    with torch.no_grad():before=render(s.getTrainCameras()[0],m,p,b)
    backbone_adam=copy.deepcopy(m.optimizer.state_dict())
    m.harmonic_nodes=HarmonicNodes(len(m._xyz),'cuda',True,len(proposals));m.harmonic_nodes.insert(proposals);register_optimizer(m)
    after_adam=m.optimizer.state_dict()
    assert digest(after_adam['state'])==digest(backbone_adam['state'])
    assert digest(after_adam['param_groups'][:-1])==digest(backbone_adam['param_groups'])
    with torch.no_grad():after=render(s.getTrainCameras()[0],m,p,b)
    m.graph_motion_residual.deterministic_aggregation=previous
    errors={k:float((before[k]-after[k]).abs().max()) for k in ['render','depth','alpha','transformed_points']}
    assert max(errors.values())<2e-6,errors
    write(out/'setup/harmonic_zero_shock.json',dict(pass_=True,errors=errors,admitted=len(proposals),handshake_steps=500,appearance_unchanged=True,Adam_backbone_unchanged=True,sc16_unchanged=digest(m.sc16_state)==before_sc16))

def train(args):
    out=args.model_path.resolve();data=args.source_path.resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'setup').mkdir();protect_inputs(data,out);seed(args.seed);is_c3vd=configure_data(data)
    c,groups=configuration(data,out);c.experiment_seed=args.seed;c.appearance_seed=args.seed;
    write(out/'protocol.json',dict(baseline='SC16_v6_clean_plus',fresh=True,external_checkpoints=False,GT_PLY_training=False,
        scene=data.name,seed=args.seed,smoke=args.smoke,unified=True,gate='postcoarse rational1/(1+r100^4), once, TRAIN-only',
        coarse_forward_backward=100,coarse_Adam_updates=100,gradient_handoff=False,canonical_Adam_moments_preserved=True,
        fine_steps=12 if args.smoke else args.iterations,global_final_step=112 if args.smoke else 30100,
        stages=dict(G3=2000,J8=5000,harmonic=10000,SC16_M2=1),
        geometry_nodes=2000,appearance_nodes=2000,geometry_initialization='2000 deterministic FPS; zero importance nodes',
        appearance_width=96,top32_channel_gate='1-gamma after each hidden activation; identity below1e-6',EMA_rate='.002*(1-gamma)+.004*gamma',
        normalized_depth='.25-.245*(1-gamma)*ramp8k..22k',
        metric_geometry='raw gamma*(.15+.20*ramp6k..10k) with400-step post-reset recovery; tail .06*gamma*ramp6k..10k; flat (1-gamma)*.001+gamma*(.0005+.0003*ramp6k..10k)',
        M2='.01*((1+.6*gamma)*(E_node+E_canon)+E_micro)',
        fold_rgb='.03*gamma*ramp10k..11k; top10pct valid TRAIN input-depth gradient',
        post10k_boundary='same native factor for Micro/U8/J8 residual logits',
        frame_sampler='linear native-v5 mixture/native-uniform probability blend; with replacement; no queue',
        opacity_policy='continuous gamma reset3k6k9k restore10k; after Adam',
        forbidden_modules_present=False))
    lp,hp,op,pp=groups;m=GaussianModel(c.sh_degree,hp.extract(c));s=Scene(lp.extract(c),m,shuffle=False)
    p=pp.extract(c);b=torch.tensor([0.,0.,0.],device='cuda');cams=s.getTrainCameras()
    assert not s.gt_plys
    write(out/'split.json',dict(TRAIN=len(cams),TEST=len(s.getTestCameras()),TEST_rendered_for_training=False))
    assert m.euc16_idx.shape==(len(m._xyz),16)
    m.fine_optimizer_steps=0;m.training_setup(c)
    visibility_count=torch.zeros(len(m._xyz),device=m._xyz.device,dtype=torch.int64)
    started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    for i in tqdm(range(1,101),desc='Coarse RGB/depth'):
        m.update_learning_rate(i,stage='coarse');cam=random.choice(cams);q=render(cam,m,p,b,stage='coarse')
        loss,_=objective(m,q,cam,c,i,coarse=True)
        if not torch.isfinite(loss):raise FloatingPointError('Non-finite coarse loss')
        loss.backward();visibility_count+=q['visibility_filter'].long()
        for group in m.optimizer.param_groups:
            for param in group['params']:
                if param.grad is not None:
                    if not torch.isfinite(param.grad).all():raise FloatingPointError('Non-finite coarse gradient')
                    torch.nn.utils.clip_grad_value_(param,.5)
        m.optimizer.step();m.optimizer.zero_grad(set_to_none=True)
        del q,loss
    # Independent deterministic FPS bases; appearance is immutable through G3 repair.
    m.initialize_deformation_nodes(num_nodes=2000)
    m.appearance_graph=SparseDeformationGraph.from_gaussians(m._xyz,num_nodes=2000,k=4)
    assert torch.equal(m.deformation_graph.node_xyz[:2000],m.appearance_graph.node_xyz)
    m.initialize_appearance_model()
    vnorm,q90=observation_gate(visibility_count);m.appearance_model.v_norm.copy_(vnorm)
    m.xyz_100=m._xyz.detach().clone()
    torch.save(dict(xyz_100=m.xyz_100.cpu(),geometry_nodes=m.deformation_graph.node_xyz.cpu(),
        appearance_nodes=m.appearance_graph.node_xyz.cpu(),visibility_count=visibility_count.cpu(),v_norm=vnorm.cpu()),out/'setup/coarse_statistics.pth')
    write(out/'setup/observation_gate.json',dict(q90=q90,min=float(vnorm.min()),max=float(vnorm.max()),unseen=int((visibility_count==0).sum()),TRAIN_only=True))
    del visibility_count,vnorm
    m.sc16_state=build_pca48_sc16(m._xyz,m.deformation_graph.gaussian_node_indices,m.deformation_graph.gaussian_node_weights)
    del m.euc16_idx
    graph_keys=('sc16_idx','w_surf','sigma8_squared');graph_hash=digest({key:m.sc16_state[key] for key in graph_keys})
    write(out/'setup/sc16.json',dict(graph_sha256=graph_hash,build_count=1,euc16_released=True,
        geometry_nodes=len(m.deformation_graph.node_xyz),appearance_nodes=len(m.appearance_graph.node_xyz),
        appearance_parameters=sum(p.numel() for p in m.appearance_model.parameters()),
        candidate_count=48,PCA_neighbors=16,neighbors=16,sigma_order=8,EMA_rate_formula=".002*(1-gamma)+.004*gamma",ema_updates=0))
    moment_audit=optimizer(m,c,preserve_canonical=True)
    assert set(moment_audit['preserved']) >= {'_xyz','features','_scaling','_rotation','_opacity'}
    assert all(step==100 for step in moment_audit['steps'].values())
    write(out/'setup/coarse_audit.json',dict(forward_backward=100,adam_steps=100,
        coarse_regularizer='Euclidean16',importance_statistics=False,importance_nodes_added=0,geometry='2000 FPS',canonical_Adam=moment_audit,
        gradient_handoff_preserved=False,reason='100 completed Adam updates; Fine starts with cleared gradients'))
    with preserve_rng():metric_gate(m,s,p,b,out)
    sc16_audit=json.loads((out/'setup/sc16.json').read_text());sc16_audit['EMA_rate']=ema_rate(m.gamma_auto)
    write(out/'setup/sc16.json',sc16_audit)
    initial_opacity=m._opacity.detach().clone()
    m.frame_sampler=FrameLossSampler([cam.image_name for cam in cams],gamma_auto=m.gamma_auto)
    app_hash=digest(m.appearance_graph.state_dict());total=12 if args.smoke else args.iterations
    marks={1:1,2:2000,3:3000,4:5000,5:6000,6:8000,7:9000,8:9999,9:10000,10:12000,11:22000,12:30000}
    coarse_seconds=time.monotonic()-started
    for i in tqdm(range(1,total+1),desc='Fine SC16_v6_clean_plus'):
        k=marks[i] if args.smoke else i
        schedule(m,c,k)
        if k%500==0:m.oneupSHdegree()
        cam_idx=m.frame_sampler.choose(k);cam=cams[cam_idx];q=render(cam,m,p,b)
        loss,parts=objective(m,q,cam,c,k)
        m.frame_sampler.update(cam_idx,float(parts['RGB_MSE'].detach()))
        gradients_step(m,loss,fine_iteration=i,
            opacity_policy=lambda:opacity_policy(m,k,initial_opacity,out))
        with (out/'camera_sequence.jsonl').open('a') as f:f.write(json.dumps(dict(iteration=i,schedule_iteration=k,camera=cam.image_name))+'\n')
        if i%100==0 or args.smoke:
            row=dict(iteration=i,global_iteration=100+i,schedule_iteration=k,depth_weights=depth_weights(k,m.gamma_auto),flatness_weight=flatness_weight(k,m.gamma_auto),ema_updates=m.sc16_state['ema_updates'],gamma_auto=m.gamma_auto,
                loss=float(loss.detach()),**{a:float(v.detach()) for a,v in parts.items()})
            with (out/'training_metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            write(out/'status.json',dict(state='TRAINING',**row))
        del q,loss,parts
        m._sc16_node=None;m._micro_offset=None;m._micro_raw=None
        if k in (2000,5000,10000):
            with preserve_rng():
                if k==2000:build_g3(m,cams,out)
                elif k==5000:build_j8(m,out,args.seed)
                else:insert_adaptive(m,s,p,b,c,out,initial_opacity)
            assert digest({key:m.sc16_state[key] for key in graph_keys})==graph_hash
            assert m.sc16_state['ema_updates']==i
        if i==total or (not args.smoke and i in args.save_iterations):save(out,m,s,c,i,is_c3vd)
    assert digest(m.appearance_graph.state_dict())==app_hash
    assert digest({key:m.sc16_state[key] for key in graph_keys})==graph_hash
    assert m.sc16_state['ema_updates']==m.fine_optimizer_steps==total
    write(out/'runtime.json',dict(training_wall_seconds=time.monotonic()-started,coarse_seconds=coarse_seconds,
        peak_VRAM_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
        VRAM_definition='PyTorch peak allocated since start of coarse',gamma_auto=m.gamma_auto,
        fine_updates=total,ema_updates=total,sc16_graph_unchanged=True,Gaussians=len(m._xyz),
        geometry_nodes=len(m.deformation_graph.node_xyz)+len(m.harmonic_nodes.parents),geometry_backbone=2000,appearance_nodes=2000,from_scratch=True,
        coarse_optimizer_steps=100,total_updates=100+total,global_final_step=100+total,EMA_rate=ema_rate(m.gamma_auto),anchor_overwrite=False,
        canonical_moments_preserved=True,importance_nodes_added=0,geometry_initialization='FPS',harmonic_controllers=len(m.harmonic_nodes.parents)))
    write(out/'status.json',dict(state='SMOKE_COMPLETE' if args.smoke else 'COMPLETE',iteration=total,all_stages_executed=True,external_checkpoints=False))
