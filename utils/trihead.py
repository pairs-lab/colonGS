"""Camera-independent SC16 appearance and bounded Micro, present from Fine 1."""
import math
import torch
from torch import nn


def micro_penalty(raw):
    return 0.001 * raw.square().sum(-1).mean()


class SC16TriHead(nn.Module):
    def __init__(self, cfg, num_nodes=2000, num_gaussians=0):
        super().__init__()
        if num_nodes != 2000 or getattr(cfg, 'color_emb_dim', 16) != 16 or getattr(cfg, 'node_appearance_dim', 8) != 8:
            raise ValueError('SC16 Tri-Head requires 2000 appearance nodes, 16D embedding and 8D node features')
        self.gamma_auto = 0.
        self.node_appearance_dim = 8
        self.eta, self.additive_cap = 0.5, 0.25
        self.register_buffer('time_frequencies', 2.0 ** torch.arange(6))
        self.register_buffer('micro_iteration', torch.zeros((), dtype=torch.long))
        self.register_buffer('micro_start', torch.tensor(6000))
        self.register_buffer('micro_duration', torch.tensor(4000))
        self.register_buffer('micro_cap', torch.tensor(.004))
        self.register_buffer('v_norm', torch.ones(num_gaussians))
        self.register_buffer('micro_gate', torch.ones(num_gaussians))
        with torch.random.fork_rng(devices=[]):
            self.node_appearance = nn.Parameter(torch.empty(num_nodes, 8))
            self.trunk = nn.Sequential(nn.Linear(37, 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU())
            self.gain_head = nn.Linear(96, 3)
            self.additive_head = nn.Linear(96, 3)
            self.micro_head = nn.Linear(96, 3)
            generator = torch.Generator(device='cpu').manual_seed(int(getattr(cfg, 'appearance_seed', 0)))
            for layer in (self.trunk[0], self.trunk[2]):
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5), generator=generator)
                nn.init.uniform_(layer.bias, -1 / math.sqrt(layer.in_features), 1 / math.sqrt(layer.in_features), generator=generator)
            nn.init.normal_(self.node_appearance, std=.01, generator=generator)
            for head in (self.gain_head, self.additive_head, self.micro_head):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        assert sum(p.numel() for p in self.parameters()) == 29833

    def set_gamma(self,gamma_auto):
        if not 0<=gamma_auto<=1:raise ValueError('gamma_auto must be in [0,1]')
        self.gamma_auto=float(gamma_auto)

    def hidden_features(self,features):
        if self.gamma_auto<1e-6:return self.trunk(features)
        gate=features.new_ones((1,96));gate[:,64:]=1-self.gamma_auto
        first=self.trunk[1](self.trunk[0](features))*gate
        return self.trunk[3](self.trunk[2](first))*gate

    def node_context(self, indices, weights):
        if indices.shape != weights.shape or indices.ndim != 2 or indices.shape[1] != 4:
            raise ValueError('Tri-Head needs the fixed appearance K4')
        return (self.node_appearance[indices] * weights[..., None]).sum(1)

    def forward_micro(self, times, colors, embedding, indices, weights, half_extent):
        t = torch.as_tensor(times, device=embedding.device, dtype=embedding.dtype).reshape(-1, 1)
        if len(t) == 1:
            t = t.expand(len(embedding), 1)
        if len(t) != len(embedding):
            raise ValueError('Expected one timestamp or one timestamp per Gaussian')
        phase = t * self.time_frequencies
        encoded = torch.cat((t, phase.sin(), phase.cos()), -1)
        hidden = self.hidden_features(torch.cat((embedding, self.node_context(indices, weights), encoded), -1))
        gain = .5 * self.gain_head(hidden).tanh()
        beta = .25 * self.additive_head(hidden).tanh()
        raw = self.micro_head(hidden).tanh()
        if self.v_norm.shape != (len(embedding),) or self.micro_gate.shape != (len(embedding),):
            raise ValueError('Observation/boundary gate shape differs from Gaussian topology')
        # Interpolate the native Micro schedule and observation-gate parameters.
        g=0. if self.gamma_auto<1e-6 else self.gamma_auto
        start=6000.+4000.*g;duration=4000.-2000.*g;cap=.004-.0015*g
        alpha=((self.micro_iteration-start)/duration).clamp(0.,1.)
        v=self.v_norm[:,None]
        reliability=(1-g)*(.25+.75*v)+g*(.15+.85*v.square())
        bound=alpha*cap*half_extent.detach()*reliability
        offset=bound*raw*self.micro_gate[:,None]
        return (colors * (1 + gain) + beta, gain), offset, raw
