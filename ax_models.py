"""Controlled alternatives to the frozen two-resource forecasters."""
import torch
from torch import nn
from torch.nn import functional as F

from model_registry import build, instance_stats
from study_plan import NATIVE_ON, treatments


class ControlledForecast(nn.Module):
    def __init__(self, job, variant):
        super().__init__()
        self.name, self.variant = job["model"], variant
        if variant not in treatments(self.name) or job["inputs"] != job["targets"] or len(job["targets"]) != 2:
            raise ValueError("Unsupported ablation or resource axes")
        if variant.startswith("point_"):
            job = dict(job,params=dict(job["params"],patch=1,stride=1))
        self.net = net = build(job)
        self.normalize = (self.name in NATIVE_ON) != (variant=="norm_toggle")
        if variant in ("point_pool","patch_pool"):
            # Token counts change RNG consumption in the original flattened head.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(job["seed"])
                net.head = nn.Linear(net.embed.out_features,job["horizon"])
        if variant in ("channel_mix","channel_control"):
            # Two active coefficients and a bias per channel in both arms.
            self.weight = nn.Parameter(torch.zeros(2,2))
            self.bias = nn.Parameter(torch.zeros(2))
        if variant in ("time_only","independent"):
            for block in net.blocks:
                del block.feature, block.feature_norm
                if variant=="independent":
                    block.time_norm = nn.LayerNorm(job["history"])

    def forward(self,x):
        net, v = self.net, self.variant
        if self.normalize:
            x, mean, scale = instance_stats(x)
        if self.name=="patchtst":
            series = F.pad(x.transpose(1,2),(0,net.stride),mode="replicate")
            tokens = series.unfold(-1,net.patch,net.stride).flatten(0,1)
            encoded = net.encoder(net.embed(tokens)+net.pos)
            h = encoded.mean(1) if v in ("point_pool","patch_pool") else encoded.flatten(1)
            y = net.head(h).reshape(len(x),2,-1).transpose(1,2)
            if v in ("channel_mix","channel_control"):
                z = y.flip(-1) if v=="channel_mix" else y
                y = y + self.weight[:,0]*y + self.weight[:,1]*F.gelu(z) + self.bias
        elif self.name=="itransformer":
            tokens = net.embed(x.transpose(1,2))
            mask = ~torch.eye(tokens.shape[1],dtype=torch.bool,device=x.device) if v=="diagonal" else None
            y = net.head(net.encoder(tokens,mask=mask)).transpose(1,2)
        elif self.name=="tsmixer":
            z = x
            for block in net.blocks:
                if v=="independent":
                    h = block.time_norm(z.transpose(1,2))
                    z = z + block.time(h).transpose(1,2)
                elif v=="time_only":
                    z = z + block.time(block.time_norm(z).transpose(1,2)).transpose(1,2)
                else:
                    z = block(z)
            y = net.head(z.transpose(1,2)).transpose(1,2)
        elif v=="absolute":
            y = net.linear(x.transpose(1,2)).transpose(1,2)
        elif v=="mean_pool":
            h = net.encoder(net.embedding(x)+net.position[:,:x.shape[1]])
            y = net.head(h.mean(1)).reshape(len(x),-1,net.targets)
        else:
            y = net(x)
        return y*scale+mean if self.normalize else y


def build_variant(job):
    v = job["ax_variant"]
    return build(job) if v=="native" else ControlledForecast(job,v)
