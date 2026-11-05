#!/usr/bin/env python3
"""Cold reload, topology and protocol verification for clean_plus."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from baseline.checkpoint import load
from baseline.common import write
from baseline.boundary import boundary_gate
from baseline.unified import ema_rate
from utils.exact_split_branchpoint import model_digest,digest
from gaussian_renderer import render

p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--iteration',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cold-only',action='store_true');a=p.parse_args()
report=dict(pass_=False,run=str(a.run_dir),iteration=a.iteration)
try:
 m,s,pipe,b,c,state=load(a.run_dir,a.dataset,a.iteration)
 assert len(m.deformation_graph.node_xyz)==2000 and len(m.appearance_graph.node_xyz)==2000
 assert m.deformation_graph.gaussian_node_indices.shape[1]==m.appearance_graph.gaussian_node_indices.shape[1]==4
 assert m.skinning.indices.shape==(len(m._xyz),8) and m.skinning.delta is not None and float(m.skinning.phase)==1.
 assert torch.equal(m.skinning.indices[:,:4],m.deformation_graph.gaussian_node_indices)
 assert len(m.harmonic_nodes.parents)==150
 assert m.sc16_state['ema_updates']==m.fine_optimizer_steps==a.iteration
 assert m.appearance_model.gamma_auto==m.gamma_auto==state['gamma_auto']
 assert sum(p.numel() for p in m.appearance_model.parameters())==29833
 for name in ('front_comotion','comotion','g3_node_propagation'):assert getattr(m,name,None) is None
 assert torch.equal(state['xyz_100'],m.xyz_100.cpu())
 torch.testing.assert_close(m.appearance_model.micro_gate,boundary_gate(m.stage11_boundary,m.boundary_vis_count,m.gamma_auto),rtol=0,atol=0)
 torch.testing.assert_close(m.skinning.residual_scale,m.appearance_model.micro_gate[:,None],rtol=0,atol=0)
 setup=a.run_dir/'setup';sc16=json.loads((setup/'sc16.json').read_text());coarse=json.loads((setup/'coarse_audit.json').read_text())
 assert sc16['EMA_rate']==ema_rate(m.gamma_auto) and sc16['build_count']==1 and coarse['adam_steps']==100
 assert not coarse['importance_statistics'] and coarse['importance_nodes_added']==0
 assert all(step==100 for step in coarse['canonical_Adam']['steps'].values())
 assert json.loads((setup/'harmonic_zero_shock.json').read_text())['pass_']
 assert json.loads((setup/'depth_calibration.json').read_text())['gate_build_count']==1
 assert json.loads((setup/'g3_audit.json').read_text())['SC16_unchanged']
 stats=torch.load(setup/'coarse_statistics.pth',map_location='cpu',weights_only=False)
 assert torch.equal(m.deformation_graph.node_xyz.cpu(),stats['geometry_nodes'])
 assert torch.equal(m.appearance_graph.node_xyz.cpu(),stats['appearance_nodes'])
 assert torch.equal(m.xyz_100.cpu(),stats['xyz_100'])
 assert digest({k:m.sc16_state[k] for k in ('sc16_idx','w_surf','sigma8_squared')})==sc16['graph_sha256']
 before=model_digest(m);adam=digest(m.optimizer.state_dict())
 with torch.no_grad():
  for cam in (s.getTrainCameras()[0],s.getTestCameras()[0]):
   q=render(cam,m,pipe,b)
   assert all(torch.isfinite(q[k]).all() for k in ('render','depth','alpha','transformed_points'))
   expected=q['g2g_node']+q['micro_offset']
   # Compare positions before subtraction: large native C3VD coordinates lose
   # low bits when reconstructing displacement from two float32 positions.
   tolerance=4*torch.finfo(m._xyz.dtype).eps*max(1.,float(m._xyz.abs().max()))
   torch.testing.assert_close(q['transformed_points'],m._xyz+expected,rtol=0,atol=tolerance)
 assert model_digest(m)==before and digest(m.optimizer.state_dict())==adam
 report.update(pass_=True,geometry_nodes=2000,appearance_nodes=2000,harmonic_controllers=150,
               exact_model_Adam_reload=True,EMA_rate=ema_rate(m.gamma_auto),coarse_steps=100,fine_steps=a.iteration,
               TRAIN_TEST_render_finite=True,SC16_frozen=True,no_comotion_filters=True,boundary_coupled_Micro_U8_J8=True,gamma_auto=m.gamma_auto)
finally:write(a.output,report)
print(json.dumps(report,indent=2))
