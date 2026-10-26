"""NICE-style contrastive EEG encoder that outputs a 77x1024 sequence
(token0 = global retrieval token, tokens 1:76 = temporal detail), transfer-ready as a
drop-in cond_stage encoder for the SYNAPSE SD2.1 generation pipeline. Trained retrieval-only
(pure InfoNCE); see tools/train_nice_v2.py. The class definition here must stay architecturally
identical to the one used at training time so saved checkpoints load."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class NiceEncoderSeq(nn.Module):
    def __init__(self, C=63, out=1024, seq=77, nsub=10, drop=0.3, w=192):
        super().__init__()
        self.seq = seq
        self.spatial = nn.Conv1d(C, w, 1)
        def blk(ci, co, s):
            return nn.Sequential(nn.Conv1d(ci, co, 11, stride=s, padding=5),
                                 nn.BatchNorm1d(co), nn.GELU(), nn.Dropout(drop))
        self.net = nn.Sequential(blk(w, w, 1), blk(w, 2*w, 2), blk(2*w, 2*w, 2),
                                 blk(2*w, 4*w, 2), blk(4*w, 4*w, 1))          # -> [B,4w,L]
        self.proj_g = nn.Sequential(nn.Linear(4*w, out), nn.GELU(), nn.Dropout(drop), nn.Linear(out, out))
        self.tok = nn.Linear(4*w, out)
        self.sub = nn.Embedding(nsub, out) if nsub > 0 else None

    def forward(self, x, s=None):                                            # x [B,T,C]
        x = x.float()                                                        # fp16 .pth / ram -> float conv
        feat = self.net(self.spatial(x.transpose(1, 2)))                     # [B,4w,L]
        g = feat.mean(-1)                                                    # [B,4w]
        tok0 = self.proj_g(g)                                               # [B,out]
        text = self.tok(F.adaptive_avg_pool1d(feat.detach(), self.seq).transpose(1, 2))  # [B,77,out] FULL CLIP-text[0:77] (detached)
        z0 = tok0 + (self.sub(s) if (self.sub is not None and s is not None) else 0)
        # pos0 = image z0 (InfoNCE, -> IP-Adapter); pos1:78 = full CLIP-text KD (-> SD cross-attn)
        seq = torch.cat([z0[:, None, :], text], 1)                          # [B,78,out]
        return F.normalize(z0, dim=-1), seq
