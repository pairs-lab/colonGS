"""SC16_v4_clean: Coarse100, fixed PCA48 SC16, Fine1 Tri-Head and EMA M2."""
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
from utils.sc16 import build_pca48_sc16,compute_coarse_euc16_loss,compute_sc16_m2_loss,update_sc16_ema
from utils.exact_split_branchpoint import model_digest,digest

def objective(m,q,cam,c,k,coarse=False,is_c3vd=False,late=False):
    rgb=q['render'][None];gt=cam.original_image[:3].cuda().float()[None]
    pred=q['depth'].reshape(1,1,*q['depth'].shape[-2:]);dep=cam.original_depth.cuda().float().reshape_as(pred)
    valid=torch.isfinite(dep)&(dep>0)&torch.isfinite(pred)
    l1=(rgb-gt).abs().mean()
    if not coarse and is_c3vd:
        from utils.photometric_unlock import rgb_loss
        photo,_=rgb_loss(rgb,gt,l1,'charbonnier_psnr_ssim_handoff',iteration=k,profile='P')
    elif not coarse and late:photo=.8*((rgb-gt).square()+1e-6).sqrt().mean()+.15*(1-ssim(rgb,gt))/2+3*(rgb-gt).square().mean()
    else:photo=l1
    depth=depth_loss(pred,dep,valid,c.depth_weight,.30 if late and not is_c3vd and m.metric_depth_enabled else 0.)[0]
    if coarse:
        knn=compute_coarse_euc16_loss(m._xyz,m.euc16_idx)
        geometry_parts={}
    else:
        if q['g2g_node'] is None or q['micro_offset'] is None:
            raise RuntimeError('SC16 M2 requires the actual node and effective Micro fields from Fine 1')
        knn,geometry_parts=compute_sc16_m2_loss(m._xyz,q['g2g_node'],q['micro_offset'],m.sc16_state)
    color=c.col_smooth_weight*(q['transformed_color']-q['transformed_color'].mean(0)).square().mean()
    total=photo+depth+knn+color+c.tv_weight*TV_loss(rgb)+c.lambda_res*q['dcol'].square().mean()
    if not coarse and m.skinning is not None:total=total+.01*m.skinning.kl()
    if not coarse and c.appearance_mode=='sc16_trihead':total=total+micro_penalty(q['micro_raw'])
    if not coarse and hasattr(m,'harmonic_nodes'):total=total+m.harmonic_nodes.regularization()
    return total,dict(photo=photo,L1=l1,depth=depth,geometry=knn,**geometry_parts)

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
    if opacity_policy is not None:opacity_policy()
    if perform_step:
        m.optimizer.step()
        if hasattr(m,'sc16_state'):
            update_sc16_ema(m._xyz,m.sc16_state,fine_iteration=fine_iteration)
            m.fine_optimizer_steps=fine_iteration
        m.optimizer.zero_grad(set_to_none=True)


@torch.no_grad()
def opacity_policy(m,k,is_c3vd,initial_opacity,scene_name):
    if is_c3vd:return
    if k in (3000,6000,9000):m.reset_opacity()
    if k==10000:m._opacity.copy_(torch.maximum(m._opacity,initial_opacity))
    if scene_name=='transverse' and hasattr(m,'stage11_boundary'):
        mask=m.stage11_boundary
        m._opacity[mask]=torch.maximum(m._opacity[mask],m.stage11_floor[mask])

@torch.no_grad()
def metric_gate(m,s,p,b,out,is_c3vd):
    if is_c3vd:
        m.metric_depth_enabled=False;write(out/'setup/scale_gate.json',dict(enabled=False,reason='estimated C3VD depth modality',TEST_used=False));return
    predictions=[];targets=[]
    for cam in s.getTrainCameras():
        q=render(cam,m,p,b);d=cam.original_depth.cuda().float().squeeze();pred=q['depth'].squeeze();valid=torch.isfinite(d)&(d>0)&torch.isfinite(pred)
        predictions.append(pred[valid].cpu().numpy());targets.append(d[valid].cpu().numpy())
    ratio=float(np.median(np.concatenate(predictions))/np.median(np.concatenate(targets)))
    m.metric_depth_enabled=.5<=ratio<=2.
    write(out/'setup/scale_gate.json',dict(enabled=m.metric_depth_enabled,ratio=ratio,range=[.5,2.],source='fresh post-coarse model; all TRAIN views',TEST_used=False))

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
            d=cam.original_depth.cuda().float().squeeze();pred=q['depth'].squeeze();valid=torch.isfinite(d)&(d>0)&torch.isfinite(pred)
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
    assert 16<=len(proposals)<=150,'Insufficient feasible harmonic support; do not relax selector thresholds'
    torch.save(dict(proposals=proposals),out/'setup/harmonic_proposals.pth')
    write(out/'setup/harmonic_selector.json',dict(audit,model_Adam_unchanged=True,source='fresh current10k model',TRAIN_views=len(cams)))
    return proposals

@torch.no_grad()
def boundary_mask(m,s,p,b):
    count=torch.zeros(len(m._xyz),device='cuda',dtype=torch.int32)
    for cam in s.getTrainCameras():count+=(render(cam,m,p,b)['radii']>0).int()
    n=len(count);quota=int(np.ceil(.15*n));ids=np.arange(n);low=np.lexsort((ids,count.cpu().numpy()))[:quota]
    radius=(m._xyz-m._xyz.mean(0)).norm(dim=1).cpu().numpy();outer=np.lexsort((ids,-radius))[:quota]
    mask=torch.zeros(n,device='cuda',dtype=torch.bool);mask[low]=True;mask[outer]=True
    return mask

def insert_adaptive(m,s,p,b,c,out,initial_opacity,is_c3vd):
    from utils.stage12 import HarmonicNodes,register_optimizer
    # The selector only reads TRAIN; no optimizer/head replacement at 10k.
    appearance_id=id(m.appearance_model);optimizer_id=id(m.optimizer)
    before_adam=digest(m.optimizer.state_dict());before_sc16=digest(m.sc16_state)
    proposals=collect_selector(m,s,p,b,out)
    if not is_c3vd:
        m.stage11_boundary=boundary_mask(m,s,p,b)
        m.stage11_floor=torch.minimum(initial_opacity,torch.zeros_like(initial_opacity))
        c.position_lr_max_steps=30000;c.position_lr_final=1.6e-6;c.tv_weight=.0005;c.col_smooth_weight=.0001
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
    c,groups=configuration(data,out);c.experiment_seed=args.seed;c.appearance_seed=args.seed
    sname={'c1_sigmoid2_t4_v4':'sigmoid2','data_transverse':'transverse','data_rectum':'rectum'}.get(data.name,data.name)
    write(out/'protocol.json',dict(baseline='SC16_v4_clean',fresh=True,external_checkpoints=False,GT_PLY_training=False,scene=sname,smoke=args.smoke,
        coarse_steps=100,fine_steps=12 if args.smoke else args.iterations,stages=dict(G3=2000,J8=5000,harmonic=10000,SC16_M2=1)))
    lp,hp,op,pp=groups;m=GaussianModel(c.sh_degree,hp.extract(c));s=Scene(lp.extract(c),m,shuffle=False);p=pp.extract(c);b=torch.tensor([0.,0.,0.],device='cuda')
    assert not s.gt_plys
    write(out/'split.json',dict(TRAIN=len(s.getTrainCameras()),TEST=len(s.getTestCameras()),TEST_rendered_for_training=False))
    assert m.euc16_idx.shape==(len(m._xyz),16)
    m.fine_optimizer_steps=0
    m.training_setup(c)
    from utils.node_sampling import CoarseGradientImportance,fps_plus_importance_sampling,build_gaussian_node_knn
    importance=CoarseGradientImportance(m._xyz) if is_c3vd else None
    started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    for i in tqdm(range(1,101),desc='Coarse RGB/depth'):
        m.update_learning_rate(i,stage='coarse');cam=random.choice(s.getTrainCameras());q=render(cam,m,p,b,stage='coarse')
        loss,_=objective(m,q,cam,c,i,coarse=True)
        if not torch.isfinite(loss):raise FloatingPointError('Non-finite coarse loss')
        loss.backward()
        if importance is not None:importance.update(m._xyz.grad,q['visibility_filter'])
        for group in m.optimizer.param_groups:
            for param in group['params']:
                if param.grad is not None:
                    if not torch.isfinite(param.grad).all():raise FloatingPointError('Non-finite coarse gradient: '+group['name'])
                    torch.nn.utils.clip_grad_value_(param,.5)
        # Preserve native ColonSplat's last-coarse gradient handoff.
        if i<100:m.optimizer.step();m.optimizer.zero_grad(set_to_none=True)
    handoff=digest({name:getattr(m,name).grad for name in ('_xyz','features','_scaling','_rotation','_opacity','_deformation_table')})
    m.initialize_deformation_nodes();m.initialize_appearance_model()
    if is_c3vd:
        stats=importance.finalize();selected=fps_plus_importance_sampling(m._xyz.detach(),2000,400,stats['importance'],stats['raw_score'])
        nodes=m._xyz.detach()[selected];ids,w=build_gaussian_node_knn(m._xyz.detach(),nodes,4);m.deformation_graph=SparseDeformationGraph(nodes,ids,w)
        c.stage3_dynamics=True;c.stage5_profile='P';c.loss_rgb_mode='charbonnier_psnr_ssim_handoff'
        c.tv_weight=0.;c.col_smooth_weight=1e-5;c.position_lr_max_steps=30000;c.position_lr_final=4e-6
    m.sc16_state=build_pca48_sc16(m._xyz,m.deformation_graph.gaussian_node_indices,m.deformation_graph.gaussian_node_weights)
    del m.euc16_idx
    graph_keys=('sc16_idx','w_surf','sigma8_squared')
    graph_hash=digest({key:m.sc16_state[key] for key in graph_keys})
    write(out/'setup/sc16.json',dict(graph_sha256=graph_hash,build_count=1,euc16_released=True,
        geometry_nodes=len(m.deformation_graph.node_xyz),appearance_nodes=len(m.appearance_graph.node_xyz),
        appearance_parameters=sum(p.numel() for p in m.appearance_model.parameters()),
        candidate_count=48,PCA_neighbors=16,neighbors=16,sigma_order=8,EMA_rate=.005,ema_updates=0))
    initial_opacity=m._opacity.detach().clone();optimizer(m,c)
    assert handoff==digest({name:getattr(m,name).grad for name in ('_xyz','features','_scaling','_rotation','_opacity','_deformation_table')})
    write(out/'setup/coarse_audit.json',dict(forward_backward=100,adam_steps=99,gradient_handoff_preserved=True,
        coarse_regularizer='Euclidean16',importance_statistics=is_c3vd))
    with preserve_rng():metric_gate(m,s,p,b,out,is_c3vd)
    app_hash=digest(m.appearance_graph.state_dict());late=False
    total=12 if args.smoke else args.iterations
    marks={2:2000,4:5000,8:10000,12:30000} if args.smoke else {}
    coarse_seconds=time.monotonic()-started
    for i in tqdm(range(1,total+1),desc='Fine joint SC16 EMA'):
        k=marks.get(i,{3:3000,5:5001,6:6000,7:9000,9:10001,10:10500,11:12000}.get(i,i)) if args.smoke else i
        schedule(m,c,k,is_c3vd,late)
        if k%500==0:m.oneupSHdegree()
        cam=random.choice(s.getTrainCameras());q=render(cam,m,p,b)
        loss,parts=objective(m,q,cam,c,k,is_c3vd=is_c3vd,late=late)
        gradients_step(m,loss,fine_iteration=i,opacity_policy=lambda:opacity_policy(m,k,is_c3vd,initial_opacity,sname))
        with (out/'camera_sequence.jsonl').open('a') as f:f.write(json.dumps(dict(iteration=i,schedule_iteration=k,camera=cam.image_name))+'\n')
        if i%100==0 or args.smoke:
            row=dict(iteration=i,schedule_iteration=k,ema_updates=m.sc16_state['ema_updates'],loss=float(loss.detach()),**{a:float(v.detach()) for a,v in parts.items()})
            with (out/'training_metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            write(out/'status.json',dict(state='TRAINING',**row))
        del q,loss,parts
        m._sc16_node=None;m._micro_offset=None;m._micro_raw=None
        if k in (2000,5000,10000):
            with preserve_rng():
                if k==2000:build_g3(m,s.getTrainCameras(),out)
                elif k==5000:build_j8(m,out,args.seed)
                else:insert_adaptive(m,s,p,b,c,out,initial_opacity,is_c3vd);late=True
            assert digest({key:m.sc16_state[key] for key in graph_keys})==graph_hash
            assert m.sc16_state['ema_updates']==i
            if k==5000:random.seed(args.seed)
        if i==total or (not args.smoke and i in args.save_iterations):save(out,m,s,c,i,is_c3vd)
    assert digest(m.appearance_graph.state_dict())==app_hash
    assert digest({key:m.sc16_state[key] for key in graph_keys})==graph_hash
    assert m.sc16_state['ema_updates']==m.fine_optimizer_steps==total
    write(out/'runtime.json',dict(training_wall_seconds=time.monotonic()-started,coarse_seconds=coarse_seconds,peak_VRAM_MiB=torch.cuda.max_memory_allocated()/2**20,
        fine_updates=total,ema_updates=m.sc16_state['ema_updates'],sc16_graph_unchanged=True,Gaussians=len(m._xyz),geometry_nodes=len(m.deformation_graph.node_xyz)+len(m.harmonic_nodes.parents),appearance_nodes=2000,from_scratch=True))
    write(out/'status.json',dict(state='SMOKE_COMPLETE' if args.smoke else 'COMPLETE',iteration=total,all_stages_executed=True,external_checkpoints=False))
