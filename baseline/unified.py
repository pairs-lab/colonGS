"""SC16_v6_clean_plus: four refinements of the clean unified protocol."""
import math,random
import numpy as np
import torch


def ramp(k,start,end):return min(1.,max(0.,(k-start)/(end-start)))


def rgb_weights(k,gamma_auto=0.):
    """Weights for L1, Charbonnier, D-SSIM, MSE; linear native endpoint blend."""
    t=ramp(k,10000,30000);g=float(gamma_auto)
    v5=(0.,.8-.55*t,.2,2.+8.*t)
    refine=(1.,0.,0.,0.) if k<=10000 else (0.,.8-.25*t,.18,3.+2.*t)
    return tuple((1-g)*a+g*b for a,b in zip(v5,refine))


def raw_recovery(k):
    # Reset happens AFTER Adam(k). The first loss on reset opacity is k+1.
    previous=[step for step in (3000,6000,9000) if step<k]
    return 1. if not previous else min(1.,(k-previous[-1])/400.)


def depth_weights(k,gamma_auto):
    g=float(gamma_auto);alpha=ramp(k,6000,10000)
    norm=.25-.245*(1-g)*ramp(k,8000,22000)
    return norm,g*(.15+.20*alpha)*raw_recovery(k),.06*g*alpha


def flatness_weight(k,gamma_auto):
    g=float(gamma_auto)
    return (1-g)*.001+g*(.0005+.0003*ramp(k,6000,10000))


def ema_rate(gamma_auto):return .002*(1-gamma_auto)+.004*gamma_auto


def fold_rgb_weight(k,gamma_auto):return .03*gamma_auto*ramp(k,10000,11000)


def fold_rgb_l1(rgb,gt,mask):
    if not mask.any():return rgb.sum()*0
    return (rgb-gt).abs().reshape(-1,*mask.shape)[:,mask].mean()


def valid_depth(gt,pred=None):
    valid=torch.isfinite(gt)&(gt>0)&(gt<1e9)
    return valid if pred is None else valid&torch.isfinite(pred)


def depth_terms(pred,gt,k,gamma_auto,coarse=False):
    valid=valid_depth(gt,pred);zero=pred[torch.isfinite(pred)].sum()*0
    if not valid.any():return zero,dict(depth_normalized=zero,depth_raw=zero,depth_tail90=zero)
    p,d=pred[valid],gt[valid];pmax,dmax=p.max().clamp_min(1e-6),d.max().clamp_min(1e-6)
    nw,rw,tw=(.25,0.,0.) if coarse else depth_weights(k,gamma_auto)
    norm=nw*((p/pmax).clamp(0,1)-(d/dmax).clamp(0,1)).abs().mean()
    error=(p-d).abs()/dmax
    raw=rw*torch.sqrt(error.square()+1e-8).mean() if rw else zero
    tail=zero
    if tw:
        lo,hi=torch.quantile(error.detach(),error.new_tensor([.90,.99]))
        selected=(error.detach()>=lo)&(error.detach()<=hi)
        if selected.any():tail=tw*error[selected].mean()
    return norm+raw+tail,dict(depth_normalized=norm,depth_raw=raw,depth_tail90=tail)


def disk_flatness(log_scale_dynamic,k,gamma_auto,coarse=False):
    weight=0. if coarse else flatness_weight(k,gamma_auto)
    return weight*torch.exp(2*log_scale_dynamic.min(dim=-1).values).mean()


@torch.no_grad()
def continuous_depth_gate(frame_medians):
    if not frame_medians:return dict(r_100=None,gamma_auto=0.,valid_frames=0,reason='no valid TRAIN depth')
    values=torch.stack(frame_medians);residual=float(values.median())
    return dict(r_100=residual,gamma_auto=1/(1+residual**4),valid_frames=len(values),
                per_frame_median=values.cpu().tolist(),formula='1/(1+(r_100/1.0)**4)')


@torch.no_grad()
def observation_gate(count):
    count=count.float();q90=torch.quantile(count,.90)
    return (count/q90.clamp_min(1e-8)).clamp(0,1),float(q90)


class FrameLossSampler:
    """Linear probability blend of native v5 mixture and native uniform refine.

    Draws use replacement; no shuffled queue or dataset-specific override.
    """
    def __init__(self,names,decay=.95,gamma_auto=0.):
        if not names or len(set(names))!=len(names):raise ValueError('Need unique TRAIN frames')
        if not 0<=gamma_auto<=1:raise ValueError('Invalid gamma_auto')
        self.names=list(names);self.decay=decay;self.gamma_auto=float(gamma_auto)
        self.ema=np.zeros(len(names),dtype=np.float64);self.count=np.zeros(len(names),dtype=np.int64)
    def probabilities(self,k):
        n=len(self.names)
        if k<=2000 or not self.count.any():return np.full(n,1/n)
        seen=self.count>0;values=np.where(seen,self.ema,self.ema[seen].mean()).clip(1e-12)
        weights=np.minimum(values,2.5*values.mean());native=.5/n+.5*weights/weights.sum()
        return (1-self.gamma_auto)*native+self.gamma_auto/n
    def choose(self,k,rng=random):return rng.choices(range(len(self.names)),weights=self.probabilities(k),k=1)[0]
    def update(self,index,value):
        if not math.isfinite(value) or value<0:raise ValueError('Invalid RGB MSE')
        self.ema[index]=value if not self.count[index] else self.decay*self.ema[index]+(1-self.decay)*value
        self.count[index]+=1
    def payload(self):return dict(names=self.names,decay=self.decay,gamma_auto=self.gamma_auto,ema=self.ema.copy(),count=self.count.copy())
    @classmethod
    def from_payload(cls,state):
        obj=cls(state['names'],state['decay'],state['gamma_auto']);obj.ema=np.asarray(state['ema']).copy();obj.count=np.asarray(state['count']).copy();return obj
