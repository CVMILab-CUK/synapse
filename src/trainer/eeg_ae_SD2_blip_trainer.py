import gc, os
import numpy as np

import torch
from torch import nn

import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from models import eeg_AutoEncoder, Frozen_CLIPImage2TextEmbedder as ImageClip
from trainer.base_trainer import BaseTrainer
from trainer.utils import plot_recon_figures, save
from libs.losses import l1, l2, SignalDiceLoss, ContrastiveLoss, AutomaticWeightedLoss
from libs.metric import SignalDice

class EEGAETrainer(BaseTrainer):
    def __init__(self, json_file, sharedFilePath):
        self.json_dict = self.json_load(json_file)
        self.sharedFilePath = sharedFilePath
        self.startEpoch     = 0
        self.globalStep     = 0
        self.eps            = 1e-6
        super().__init__(self.json_dict["ckpt_dir"], self.json_dict["log_dir"], self.json_dict["batch_size"], 
                         sharedFilePath, self.json_dict["num_workers"])


        # Optional: use precomputed per-image CLIP/BLIP2 embeddings (huge speedup at scale;
        # avoids running BLIP2 every step and frees ~11GB VRAM for larger batches).
        self.embed_cache = None
        cache_path = self.json_dict.get("cached_embed_path", None)
        if cache_path:
            print(f"Loading cached CLIP/BLIP2 embeds: {cache_path}")
            self.embed_cache = torch.load(cache_path, map_location="cpu")
            self.clip = None
        else:
            self.clip = ImageClip()

        self.json_parser()
        self.__checkDirectory__()
        self.losses = {"sdsc":[], "rec":[], "sim":[],"loss":[],  "cos":[], "align":[]}
        self.accuracy = {"sdsc":[], "mse":[]}
        self.val_losses = {"sdsc":[], "rec":[], "sim":[], "loss":[],  "cos":[], "align":[]}
        self.val_accuracy = {"sdsc":[], "mse":[]}

        
    def json_parser(self):

        ########################################
        #            Train Setting
        ########################################
        self.name               = self.json_dict["name"]
        self.data_name          = self.json_dict["data_name"]
        self.log_dir            = self.json_dict["log_dir"]
        self.ckpt_dir           = self.json_dict["ckpt_dir"]
        self.eeg_train_path     = self.json_dict["eeg_train_path"]
        self.eeg_test_path      = self.json_dict["eeg_test_path"]
        self.eeg_val_path       = self.json_dict["eeg_val_path"]
        self.img_path           = self.json_dict["img_path"]
        self.split_path         = self.json_dict["split_path"]

        ########################################
        #            Model Setting
        ########################################
        self.in_seq         = self.json_dict["in_seq"]
        self.in_channels    = self.json_dict["in_channels"]
        self.z_channels     = self.json_dict["z_channels"]
        self.out_seq        = self.json_dict["out_seq"]
        self.dims           = self.json_dict["dims"]
        self.shortcut       = bool(self.json_dict["shortcut"])
        self.dropout        = self.json_dict["dropout"]
        self.groups         = self.json_dict["groups"]
        self.layer_mode     = self.json_dict["layer_mode"]
        self.block_mode     = self.json_dict["block_mode"]
        self.down_mode      = self.json_dict["down_mode"]
        self.up_mode        = self.json_dict["up_mode"]
        self.pos_mode       = self.json_dict["pos_mode"]
        self.skip_mode      = self.json_dict["skip_mode"]
        self.sim_mode       = self.json_dict["sim_mode"]
        self.n_layer        = self.json_dict["n_layer"]
        self.n_head         = self.json_dict["n_head"]
        self.dff_factor     = self.json_dict["dff_factor"]
        self.stride         = self.json_dict["stride"]
        self.sdsc_lambda    = self.json_dict["sdsc_lambda"]
        self.sim_lambda     = self.json_dict["sim_lambda"]
        # How Stage-1 splits the latent across the two CLIP targets.
        #   "token_split" (default): token0 -> image contrastive, tokens 1:77 -> text.
        #   "mean" (the preprint, Eq. 4): mean-pooled latent -> image contrastive, all 77
        #     tokens -> text. Stage-2's ip_adapter_input MUST agree with this, or the
        #     IP-Adapter is fed a vector Stage-1 never aligned to CLIP image space.
        self.stage1_align_mode   = self.json_dict.get("stage1_align_mode", "token_split")
        assert self.stage1_align_mode in ("token_split", "mean")
        # "lambda" (default, explicit weights) or "awl" (the preprint's learned weighting).
        self.stage1_loss_combine = self.json_dict.get("stage1_loss_combine", "lambda")
        assert self.stage1_loss_combine in ("lambda", "awl")
        # In-batch false-negative masking for the contrastive term: "none" (default),
        # "image" (same stimulus) or "class" (same category). Needed on low-diversity
        # sets -- TVIZ has 534 stimuli over 10 classes, so unmasked the term is pinned at
        # chance and the conditioning vector never becomes discriminative.
        self.contrastive_mask = self.json_dict.get("contrastive_mask", "none")
        assert self.contrastive_mask in ("none", "image", "class")
        assert self.stage1_loss_combine in ("lambda", "awl")
        self.img_size       = self.json_dict["img_size"]
        self.global_attn    = bool(self.json_dict["global_attn"])
        # Contrastive-style augmentation (applied to encoder INPUT only; recon target stays the
        # clean signal -> denoising regularizer) + learnable InfoNCE temperature.
        self.augment        = bool(self.json_dict.get("augment", 0))
        self.aug_noise      = self.json_dict.get("aug_noise", 0.0)
        self.aug_scale      = self.json_dict.get("aug_scale", 0.0)
        self.aug_chan_drop  = self.json_dict.get("aug_chan_drop", 0.0)
        self.aug_time_mask  = self.json_dict.get("aug_time_mask", 0)
        self.learnable_temp = bool(self.json_dict.get("learnable_temp", 0))


        ########################################
        #         Training Parameters
        ########################################
        self.lr        = self.json_dict["learningRate"]
        self.epochs    = self.json_dict["trainEpochs"]
        self.saveIter  = self.json_dict["saveIter"]
        self.validIter = self.json_dict["validIter"]
        self.logIter   = self.json_dict["logIter"]
        self.restart   = self.json_dict["restart"]
        # Optional: feed `real_channels` physical electrodes, learned-expanded to `in_channels`
        # internally (avoids zero-pad attention sinks). None => classic (in_channels == physical).
        self.real_channels = self.json_dict.get("real_channels", None)

    def model_define(self, gpu):
        self.MODEL = eeg_AutoEncoder(self.in_seq,  self.in_channels, self.z_channels, self.out_seq,    
                                    self.dims, self.shortcut, self.dropout, self.groups, self.layer_mode, 
                                    self.block_mode, self.down_mode, self.up_mode, self.pos_mode, self.skip_mode, 
                                    self.n_layer, self.n_head, self.dff_factor, self.stride, global_attn= self.global_attn, real_channels=self.real_channels).to(gpu)
        
        self.optim = torch.optim.AdamW(filter(lambda x: x.requires_grad, self.MODEL.parameters()), lr= self.lr, betas=[0.9, 0.999])
        self.sdsc_loss = SignalDiceLoss(False).to(gpu)
        self.cos_loss  = nn.CosineSimilarity(dim=1)
        self.mse  = nn.MSELoss()
        self.awl  = AutomaticWeightedLoss(5)
        if self.sim_mode == "l2":
            self.sim  = nn.MSELoss()
        elif self.sim_mode == "cos":
            self.sim  = nn.CosineSimilarity()
        elif self.sim_mode == "con":
            # keep the exact known-good path (CPU sim) unless learnable temperature is requested
            self.sim  = ContrastiveLoss().to(gpu) if self.learnable_temp else ContrastiveLoss()
        else:
            raise AssertionError(f"sim_mode only l2, con or cos, now : {self.sim_mode}")
        # Learnable temperature: the InfoNCE logit_scale is a separate module, so it is NOT in
        # MODEL.parameters(); add it explicitly when enabled (else it stays fixed at exp(2.6592)).
        if self.learnable_temp and self.sim_mode == "con":
            self.optim.add_param_group({"params": self.sim.parameters(), "lr": self.lr})
        
        

        
    def _group_idx(self, names, gpu):
        """Row -> group id for contrastive false-negative masking (None disables it)."""
        if self.contrastive_mask == "none" or self.sim_mode != "con":
            return None
        keys = [n.split("_")[0] for n in names] if self.contrastive_mask == "class" else list(names)
        uniq = {k: i for i, k in enumerate(dict.fromkeys(keys))}
        return torch.tensor([uniq[k] for k in keys], device=gpu)

    def _get_embeds(self, names, image, ori_img, gpu):
        # Cached path: look up precomputed CLIP-text / CLIP-image embeds by image name.
        if self.embed_cache is not None:
            text_embed  = torch.stack([self.embed_cache[n]["text"]  for n in names]).to(gpu).float()
            image_embed = torch.stack([self.embed_cache[n]["image"] for n in names]).to(gpu).float()
            return text_embed, image_embed
        return self.clip(image, ori_img)

    def _augment(self, x):
        # x: [B, T=in_seq, C=channels]. Vectorized contrastive-style augmentation on the encoder
        # input only. Reconstruction is computed against the clean signal (denoising).
        B, T, C = x.shape
        if self.aug_noise > 0:
            x = x + torch.randn_like(x) * self.aug_noise
        if self.aug_scale > 0:
            x = x * (1.0 + torch.randn(B, 1, 1, device=x.device) * self.aug_scale)
        if self.aug_chan_drop > 0:                       # zero a random subset of electrodes
            x = x * (torch.rand(B, 1, C, device=x.device) > self.aug_chan_drop).float()
        if self.aug_time_mask > 0:                       # zero a random contiguous time window
            w = int(self.aug_time_mask)
            starts = torch.randint(0, max(1, T - w), (B,), device=x.device)
            idx = torch.arange(T, device=x.device)[None, :]
            keep = ~((idx >= starts[:, None]) & (idx < starts[:, None] + w))
            x = x * keep[:, :, None].float()
        return x

    def _train(self, gpu, size):
        print(f"Now Initialize Rank: {gpu} | Number Of GPU : {size}")
        self.model_define(gpu)        
        self.initialize(gpu, size)
        torch.cuda.set_device(gpu)

        self.MODEL = nn.SyncBatchNorm.convert_sync_batchnorm(DDP(self.MODEL, find_unused_parameters=False))
        # self.clip  = nn.SyncBatchNorm.convert_sync_batchnorm(DDP(ImageClip('ViT-L/14').to(gpu), find_unused_parameters=True))
        if self.clip is not None:
            self.clip.model.to(gpu)
            self.clip.blip_model.to(gpu)
        # When using cached embeds, prefer the in-RAM consolidated dataset (ram_<split>.pt
        # next to preprocessing_data) if present — removes per-sample torch.load at big batch.
        ram_root = None
        if self.embed_cache is not None:
            cand = os.path.dirname(os.path.dirname(self.eeg_train_path))
            if os.path.exists(os.path.join(cand, "ram_train.pt")):
                ram_root = cand
        self.makeDatasets(self.eeg_train_path, self.eeg_test_path, self.eeg_val_path, self.img_path, self.img_size, load_images=(self.embed_cache is None), ram_root=ram_root)

        if gpu == 0:
            self.makeTensorBoard()
            # with open("./log/my_model.log", "w") as f:
            #     result, _ = summary(self.auto_encoder, input_size=(self.heatmap_size, self.joints, self.imageSize, self.imageSize), batch_size=self.batchSize)
            #     f.write(result)

        print(f"DDP RANK {gpu} RUN...")

        if self.restart:
            dict_model = torch.load(os.path.join(self.ckpt_dir, self.name, f"{self.name}_{self.restart}.pth"))
            self.MODEL.module.load_state_dict(dict_model["net"])
            self.startEpoch = self.restart

        for epoch in range(self.startEpoch, self.epochs):
            self.train_dataset_sampler.set_epoch(epoch),
            self.valid_dataset_sampler.set_epoch(epoch)
            torch.cuda.empty_cache()
            gc.collect()

            for step, data in enumerate(self.loader_train):
                self.MODEL.train()
                self.optim.zero_grad()

                eeg, image, label,ori_img = data['eeg'], data['image'], data['label'], data["ori_img"]
                eeg = eeg.to(gpu)
                ori_img = ori_img.to(gpu)
                image = image.to(gpu)
                b, c, s = eeg.size()

                eeg_in = self._augment(eeg) if self.augment else eeg
                with torch.autocast(device_type="cuda"):
                    latent, rec = self.MODEL(eeg_in)
                    latent      = latent.permute(0, 2, 1)
                    text_embed, image_embed = self._get_embeds(data['name'], image, ori_img, gpu)
                    # Feature Alignment
                    # CLIP-style token split: token0 -> image contrastive (free, discriminative);
                    # tokens 1:77 (76) -> text MSE/cosine (SD cross-attn compatible). Decoupling
                    # stops text-MSE from collapsing the contrastive token.
                    if self.stage1_align_mode == "mean":
                        _gi = self._group_idx(data["name"], gpu)
                        sim_loss    = (self.sim(latent.mean(1), image_embed, group_idx=_gi)
                                       if _gi is not None else self.sim(latent.mean(1), image_embed)) + self.eps
                        cos_loss    = (1 - self.cos_loss(latent, text_embed)).mean()
                        align_loss  =  self.mse(latent, text_embed)
                    else:
                        _gi = self._group_idx(data["name"], gpu)
                        sim_loss    = (self.sim(latent[:, 0, :], image_embed, group_idx=_gi)
                                       if _gi is not None else self.sim(latent[:, 0, :], image_embed)) + self.eps
                        cos_loss    = (1 - self.cos_loss(latent[:, 1:, :], text_embed[:, 1:, :])).mean()
                        align_loss  =  self.mse(latent[:, 1:, :], text_embed[:, 1:, :])

                    # Reconstrution loss
                    rec_loss    = self.mse(rec, eeg)
                    sdsc_loss   = self.sdsc_loss(rec, eeg).mean()
                    # Explicit weights (NOT awl): awl down-weights the contrastive term as it
                    # plateaus, suppressing it. Diagnostic showed token0 InfoNCE learns strongly
                    # (top-1 ~0.18) when given real gradient -> make sim prominent via sim_lambda.
                    if self.stage1_loss_combine == "awl":
                        loss    = self.awl(sdsc_loss, sim_loss, cos_loss, rec_loss, align_loss)
                    else:
                        loss    = self.sdsc_lambda * sdsc_loss + self.sim_lambda * sim_loss + cos_loss + rec_loss + align_loss
                    # loss        =   self.sdsc_lambda * sdsc_loss + self.sim_lambda * sim_loss + cos_loss  + rec_loss + align_loss

                    mse         = self.mse(rec, eeg)
                    sdsc        = self.sdsc_loss.sdsc(rec, eeg)
                loss.backward()
                nn.utils.clip_grad_norm_(self.MODEL.parameters(), 1.0)
                self.optim.step()
                
                self.losses["sdsc"].append(sdsc_loss.item())
                self.losses["rec"].append(rec_loss.item())
                self.losses["sim"].append(sim_loss.item())
                self.losses["cos"].append(cos_loss.item())
                self.losses["align"].append(align_loss.item())
                self.losses["loss"].append(loss.item())

                self.accuracy["mse"].append(mse.item())
                self.accuracy['sdsc'].append(sdsc.item())
                    
                if self.globalStep % self.logIter == 0 and gpu ==0:
                    # LOG Print
                    strings = f"Train Step {self.globalStep} | LOSS {np.mean(self.losses['loss']):.4f} | SDSC LOSS {np.mean(self.losses['sdsc']):.4f} | RECON LOSS {np.mean(self.losses['rec']):.4f} | SIM LOSS {np.mean(self.losses['sim']):.4f} | COSINE LOSS {np.mean(self.losses['cos']):.4f} | ALIGN LOSS {np.mean(self.losses['align']):.4f}"
                    strings += f" Accuracy MSE {np.mean(self.accuracy['mse']):.4f} | SDSC {np.mean(self.accuracy['sdsc']):.4f}"
                    print(strings)
                    
                    # Tensorboard logged
                    self.summaryWriter.add_scalar("LOSS", np.mean(self.losses['loss']), self.globalStep)
                    self.summaryWriter.add_scalar("SDSC LOSS", np.mean(self.losses['sdsc']), self.globalStep)
                    self.summaryWriter.add_scalar("ALIGN LOSS", np.mean(self.losses['align']), self.globalStep)
                    self.summaryWriter.add_scalar("SIM LOSS", np.mean(self.losses['sim']), self.globalStep)
                    self.summaryWriter.add_scalar("COS LOSS", np.mean(self.losses["cos"]), self.globalStep)
                    self.summaryWriter.add_scalar("RECON LOSS", np.mean(self.losses['rec']), self.globalStep)

                    self.summaryWriter.add_scalar("MSE", np.mean(self.accuracy['mse']), self.globalStep)
                    self.summaryWriter.add_scalar("SDSC", np.mean(self.accuracy['sdsc']), self.globalStep)

                    # Draw Reconstruction
                    fig = plot_recon_figures(eeg.to('cpu').detach().numpy(), rec.detach().to('cpu').numpy(), self.log_dir, self.globalStep, num_figures=b)

                    self.summaryWriter.add_figure("EEG Recon", fig, self.globalStep)
                    self.losses = {"sdsc":[], "rec":[], "loss":[], "sim":[],  "cos":[], "align":[]}
                    self.accuracy = {"sdsc":[], "mse":[]}
                
                if self.globalStep % self.validIter == 0:
                    self._valid(gpu)
                    self.checkPoint(gpu)

                self.globalStep += 1

    @torch.no_grad()
    def _valid(self, gpu):
        self.MODEL.eval()
        for step, data in enumerate(self.loader_valid):
            eeg, image, label, ori_img = data['eeg'], data['image'], data['label'], data["ori_img"]
            eeg = eeg.to(gpu)
            ori_img = ori_img.to(gpu)
            image = image.to(gpu)
            b, _, _ = eeg.size()
                
            with torch.autocast(device_type="cuda"):
                latent, rec = self.MODEL(eeg)
                latent      = latent.permute(0, 2, 1)
                text_embed, image_embed = self._get_embeds(data['name'], image, ori_img, gpu)
                # Feature Alignment
                if self.stage1_align_mode == "mean":
                    _gi = self._group_idx(data["name"], gpu)
                    sim_loss    = (self.sim(latent.mean(1), image_embed, group_idx=_gi)
                                   if _gi is not None else self.sim(latent.mean(1), image_embed)) + self.eps
                    cos_loss    = (1 - self.cos_loss(latent, text_embed)).mean()
                else:
                    _gi = self._group_idx(data["name"], gpu)
                    sim_loss    = (self.sim(latent[:, 0, :], image_embed, group_idx=_gi)
                                   if _gi is not None else self.sim(latent[:, 0, :], image_embed)) + self.eps
                    cos_loss    = (1 - self.cos_loss(latent[:, 1:, :], text_embed[:, 1:, :])).mean()
                align_loss  =  self.mse(latent[:, 1:, :], text_embed[:, 1:, :])
                
                # Reconstrution loss
                rec_loss    = self.mse(rec, eeg)
                sdsc_loss   = self.sdsc_loss(rec, eeg).mean()
                loss        =   self.sdsc_lambda * sdsc_loss + self.sim_lambda * sim_loss + cos_loss  + rec_loss + align_loss


                mse         = self.mse(rec, eeg)
                sdsc        = self.sdsc_loss.sdsc(rec, eeg)

            self.val_losses["sdsc"].append(sdsc_loss.item())
            self.val_losses["align"].append(align_loss.item())
            self.val_losses["rec"].append(rec_loss.item())
            self.val_losses["sim"].append(sim_loss.item())
            self.val_losses["cos"].append(cos_loss.item())
            self.val_losses["loss"].append(loss.item())

            self.val_accuracy["mse"].append(mse.item())
            self.val_accuracy['sdsc'].append(sdsc.item())

        if gpu == 0:
            # LOG Print
            strings = f"Valid Step {self.globalStep} | LOSS {np.mean(self.val_losses['loss']):.4f} | SDSC LOSS {np.mean(self.val_losses['sdsc']):.4f} | RECON LOSS {np.mean(self.val_losses['rec']):.4f} | SIM LOSS {np.mean(self.val_losses['sim']):.4f} | COSINE LOSS {np.mean(self.val_losses['cos']):.4f} | ALIGN LOSS {np.mean(self.val_losses['align']):.4f}"
            strings += f" Accuracy MSE {np.mean(self.val_accuracy['mse']):.4f} | SDSC {np.mean(self.val_accuracy['sdsc']):.4f}"
            print(strings)
        
            # Tensorboard logged
            self.summaryWriter.add_scalar("VALID LOSS", np.mean(self.val_losses['loss']), self.globalStep)
            self.summaryWriter.add_scalar("VALID ALIGN LOSS", np.mean(self.val_losses['align']), self.globalStep)
            self.summaryWriter.add_scalar("VALID SDSC LOSS", np.mean(self.val_losses['sdsc']), self.globalStep)
            self.summaryWriter.add_scalar("VALID SIM LOSS", np.mean(self.val_losses['sim']), self.globalStep)
            self.summaryWriter.add_scalar("VALID COS LOSS", np.mean(self.val_losses["cos"]), self.globalStep)
            self.summaryWriter.add_scalar("VALID RECON LOSS", np.mean(self.val_losses['rec']), self.globalStep)

            self.summaryWriter.add_scalar("VALID MSE", np.mean(self.val_accuracy['mse']), self.globalStep)
            self.summaryWriter.add_scalar("VALID SDSC", np.mean(self.val_accuracy['sdsc']), self.globalStep)

            # Draw Reconstruction
            fig = plot_recon_figures(eeg.to('cpu').detach().numpy(), rec.to('cpu').detach().numpy(), self.log_dir, self.globalStep, num_figures=8)

            self.summaryWriter.add_figure("VALID EEG Recon", fig, self.globalStep)
            self.val_losses = {"sdsc":[], "rec":[], "loss":[], "sim":[], "cos":[], "align":[]}
            self.val_accuracy = {"sdsc":[], "mse":[]}


    @torch.no_grad()
    def test(self, folder_name):
        self.losses = {"sdsc":[], "rec":[], "loss":[], "sim":[], "cos":[]}
        self.accuracy = {"sdsc":[], "mse":[]}


        self.makeDatasets(self.eeg_train_path, self.eeg_test_path, self.eeg_val_path, self.img_path, self.img_size,  ddp=False)
    
        self.MODEL = eeg_AutoEncoder(self.in_seq,  self.in_channels, self.z_channels, self.out_seq,    
                                    self.dims, self.shortcut, self.dropout, self.groups, self.layer_mode, 
                                    self.block_mode, self.down_mode, self.up_mode, self.pos_mode, self.skip_mode, 
                                    self.n_layer, self.n_head, self.dff_factor, self.stride, global_attn= self.global_attn, real_channels=self.real_channels).cuda()
        self.sdsc_loss = SignalDiceLoss(False).cuda()

        dict_model = torch.load(os.path.join(self.ckpt_dir, folder_name, f"{self.name}_{self.restart}.pth"))
        self.MODEL.load_state_dict(dict_model["net"])
        self.mse  = nn.MSELoss()

        best_mse = 100
        mse_best_step = 0
        best_sdsc = 0
        sdsc_best_step = 0

        self.MODEL.eval()
        for step, data in enumerate(self.loader_test):
            

            eeg, image, label, ori_img = data['eeg'], data['image'], data['label'], data["ori_img"]
            eeg = eeg.cuda()
            ori_img = ori_img.cuda()
            image = image.cuda()
            b, _, _ = eeg.size()
                
            
            latent, rec = self.MODEL(eeg)

            rec_loss    = torch.mean(torch.sum(l2(rec, eeg), dim=1)).item()
            sdsc_loss   = self.sdsc_loss(rec, eeg).item()
            loss        =  (rec_loss + self.sdsc_lambda * sdsc_loss)

            mse         = self.mse(rec, eeg).item()
            sdsc        = self.sdsc_loss.sdsc(rec, eeg).item()
            print("step", step, " : ", mse, sdsc)
            

            if best_mse > mse:
                mse_best_step = step
                best_mse = mse
            
            if best_sdsc < sdsc:
                sdsc_best_step = step
                best_sdsc = sdsc

            self.losses["sdsc"].append(sdsc_loss)
            self.losses["rec"].append(rec_loss)
            self.losses["loss"].append(loss)

            self.accuracy["mse"].append(mse)
            self.accuracy['sdsc'].append(sdsc)

        
        # LOG Print
        strings = f"TEST Step {step} | LOSS {np.mean(self.losses['loss']):.4f} | SDSC LOSS {np.mean(self.losses['sdsc']):.4f} | RECON LOSS {np.mean(self.losses['rec']):.4f}"
        strings += f" Accuracy MSE {np.mean(self.accuracy['mse']):.4f} | SDSC {np.mean(self.accuracy['sdsc']):.4f}"
        print(strings)
        print("==================================================================================")
        print(f"BEST MSE : {mse_best_step} step {best_mse} MSE | BEST SDSC {sdsc_best_step} step {best_sdsc}")
        print("==================================================================================")
        with open("./log/result.txt", "w") as  f:
            f.write(strings)
            f.write("\n==================================================================================")
            f.write(f"\nBEST MSE : {mse_best_step} step {best_mse} MSE | BEST SDSC {sdsc_best_step} step {best_sdsc}")
            f.write("\n==================================================================================")

        # Draw Reconstruction
        # fig = plot_recon_figures(eeg.to('cpu').detach().numpy(), rec.to('cpu').detach().numpy(), self.log_dir, self.globalStep, num_figures=8)



    def checkPoint(self, gpu):
        if gpu == 0:
            save(self.ckpt_dir, self.MODEL, self.optim, self.globalStep, self.name)
        dist.barrier()
        mapLocation = {"cuda:0": f"cuda:{gpu}"}
        dict_model = torch.load(os.path.join(self.ckpt_dir, self.name, f"{self.name}_{self.globalStep}.pth"), map_location=mapLocation, weights_only=True)
        self.MODEL.module.load_state_dict(dict_model["net"])
    
    def runTrain(self):
        gpus = torch.cuda.device_count()
        mp.spawn(self._train, args=(gpus,), nprocs=gpus)