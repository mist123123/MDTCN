import torch
from torch import nn
from torch.nn import functional as F


class MultimodalLoss(nn.Module):
    def __init__(self, args):
        super().__init__()
        loss_cfg = args['model'].get('distill_loss', {})
        distill_cfg = args['model'].get('distill', {})

        self.dataset_name = args['dataset']['datasetName']
        self.num_classes = distill_cfg.get('num_classes', 5 if self.dataset_name == 'sims' else 7)
        self.lambda_task = loss_cfg.get('lambda_task', args['base'].get('sigma', 1.0))
        self.lambda_cls = loss_cfg.get('lambda_cls', 0.1)
        self.lambda_missing = loss_cfg.get('lambda_missing', args['base'].get('alpha', 0.9))
        self.lambda_proto = loss_cfg.get('lambda_proto', loss_cfg.get('lambda_sem', loss_cfg.get('lambda_pgd', 0.1)))
        self.lambda_rel = loss_cfg.get('lambda_rel', loss_cfg.get('lambda_struct', loss_cfg.get('lambda_hgd', 0.05)))
        self.lambda_dcd = loss_cfg.get('lambda_dcd', 1.0)
        self.lambda_comp = loss_cfg.get('lambda_comp', loss_cfg.get('lambda_trcd', 0.05))
        self.lambda_comp_feat = loss_cfg.get('lambda_comp_feat', 0.1)
        self.proto_label_tau = loss_cfg.get('proto_label_tau', loss_cfg.get('rcpd_label_tau', 0.5))
        self.proto_tau = loss_cfg.get('proto_tau', loss_cfg.get('rcpd_proto_tau', 0.2))
        self.proto_momentum = loss_cfg.get('proto_momentum', 0.9)
        self.rddd_tau = loss_cfg.get('rddd_tau', 2.0)
        self.lambda_dec_dist = loss_cfg.get('lambda_dec_dist', 0.5)
        self.acnd_tau_f = loss_cfg.get('acnd_tau_f', 0.5)
        self.acnd_tau_s = loss_cfg.get('acnd_tau_s', 0.5)
        self.acnd_tau_y = loss_cfg.get('acnd_tau_y', 1.0)
        self.acnd_beta = loss_cfg.get('acnd_beta', 0.3)

        self.MSE_Fn = nn.MSELoss()
        self.BCE_Fn = nn.BCELoss()
        self.CE_Fn = nn.CrossEntropyLoss()
        self.SmoothL1_Fn = nn.SmoothL1Loss()
        self.register_buffer('teacher_prototypes', torch.empty(0))

    def _label_to_bins(self, labels):
        y = labels.view(-1)
        if self.dataset_name == 'sims':
            min_v, max_v = -1.0, 1.0
        else:
            min_v, max_v = -3.0, 3.0
        bins = torch.linspace(min_v, max_v, self.num_classes + 1, device=y.device)
        y = y.clamp(min_v, max_v)
        return torch.bucketize(y, bins[1:-1])

    def _task_loss(self, out, label):
        target = label['sentiment_labels']
        reg_loss = self.MSE_Fn(out['sentiment_preds'], target)

        cls_target = self._label_to_bins(target)
        cls_loss = self.CE_Fn(out['dist_logits'], cls_target)
        for logit in out['modality_logits']:
            cls_loss = cls_loss + self.CE_Fn(logit, cls_target)
        cls_loss = cls_loss / (len(out['modality_logits']) + 1)

        return reg_loss + self.lambda_cls * cls_loss, reg_loss, cls_loss

    def _missing_loss(self, out, label):
        global_targets = [
            label.get('missing_global_l', None),
            label.get('missing_global_a', None),
            label.get('missing_global_v', None),
        ]
        token_targets = [
            label.get('missing_position_l', None),
            label.get('missing_position_a', None),
            label.get('missing_position_v', None),
        ]
        losses = []
        for pred, global_target, token_target in zip(out['missing_preds'], global_targets, token_targets):
            if global_target is not None:
                pred_global = pred.mean(dim=1)
                losses.append(self.BCE_Fn(pred_global, global_target))
            elif token_target is not None:
                losses.append(self.BCE_Fn(pred, token_target))
        if len(losses) == 0:
            return out['sentiment_preds'].new_tensor(0.0)
        return sum(losses) / len(losses)

    def _sentiment_anchors(self, labels):
        if self.dataset_name == 'sims':
            min_v, max_v = -1.0, 1.0
        else:
            min_v, max_v = -3.0, 3.0
        return torch.linspace(min_v, max_v, self.num_classes, device=labels.device, dtype=labels.dtype)

    def _continuous_proto_assignment(self, labels):
        y = labels.view(-1, 1)
        anchors = self._sentiment_anchors(labels).view(1, -1)
        weights = torch.softmax(-torch.abs(y - anchors) / self.proto_label_tau, dim=-1)
        return weights

    def _soft_prototypes(self, feats, weights):
        denom = weights.sum(dim=0).unsqueeze(-1).clamp_min(1e-6)
        return torch.matmul(weights.transpose(0, 1), feats) / denom

    def _prototype_distribution(self, feats, prototypes):
        feats = F.normalize(feats, dim=-1)
        prototypes = F.normalize(prototypes, dim=-1)
        logits = torch.matmul(feats, prototypes.transpose(0, 1)) / self.proto_tau
        return torch.softmax(logits, dim=-1)

    def _ema_proto_loss(self, student_out, teacher_out, label):
        weights = self._continuous_proto_assignment(label['sentiment_labels'])
        feat_s = student_out['fusion_feat']
        feat_t = teacher_out['fusion_feat'].detach()

        batch_proto_t = self._soft_prototypes(feat_t, weights).detach()
        present = weights.sum(dim=0) > 1e-6
        with torch.no_grad():
            if self.teacher_prototypes.numel() == 0:
                self.teacher_prototypes = batch_proto_t.clone()
            else:
                self.teacher_prototypes[present] = (
                    self.proto_momentum * self.teacher_prototypes[present]
                    + (1.0 - self.proto_momentum) * batch_proto_t[present]
                )

        proto_t = self.teacher_prototypes.detach()
        dist_s = self._prototype_distribution(feat_s, proto_t)
        dist_t = self._prototype_distribution(feat_t, proto_t).detach()
        return F.kl_div((dist_s + 1e-8).log(), dist_t, reduction='batchmean')

    def _relation_loss(self, student_out, teacher_out, label):
        feat_s = student_out['fusion_feat']
        feat_t = teacher_out['fusion_feat'].detach()
        if feat_s.size(0) <= 1:
            return feat_s.new_tensor(0.0), feat_s.new_tensor(0.0), feat_s.new_tensor(0.0)

        norm_s = F.normalize(feat_s, dim=-1)
        norm_t = F.normalize(feat_t, dim=-1)
        dist_s = torch.cdist(norm_s, norm_s, p=2).pow(2)
        dist_t = torch.cdist(norm_t, norm_t, p=2).pow(2).detach()

        y = label['sentiment_labels'].view(-1, 1)
        label_dist = torch.cdist(y, y, p=1).detach()

        tau_f = max(float(self.acnd_tau_f), 1e-6)
        tau_s = max(float(self.acnd_tau_s), 1e-6)
        tau_y = max(float(self.acnd_tau_y), 1e-6)
        beta = max(float(self.acnd_beta), 0.0)

        logits_t = -dist_t / tau_f - beta * label_dist / tau_y
        logits_s = -dist_s / tau_s
        eye = torch.eye(dist_s.size(0), device=dist_s.device, dtype=torch.bool)
        logits_t = logits_t.masked_fill(eye, -1e9)
        logits_s = logits_s.masked_fill(eye, -1e9)

        neigh_t = torch.softmax(logits_t, dim=-1).detach()
        neigh_s = torch.softmax(logits_s, dim=-1)
        acnd_loss = F.kl_div((neigh_s + 1e-8).log(), neigh_t, reduction='batchmean')

        zero = feat_s.new_tensor(0.0)
        return acnd_loss, acnd_loss, zero

    def _dcd_loss(self, student_out, teacher_out):
        pred_s = student_out['sentiment_preds']
        pred_t = teacher_out['sentiment_preds'].detach()
        reg_kd = self.SmoothL1_Fn(pred_s, pred_t)

        tau = self.rddd_tau
        log_prob_s = F.log_softmax(student_out['dist_logits'] / tau, dim=-1)
        prob_t = F.softmax(teacher_out['dist_logits'].detach() / tau, dim=-1)
        dist_kd = F.kl_div(log_prob_s, prob_t, reduction='batchmean') * (tau ** 2)

        return reg_kd + self.lambda_dec_dist * dist_kd, reg_kd, dist_kd

    def _completion_loss(self, student_out, teacher_out):
        upd_s = student_out['updated_modalities']
        raw_t = [x.detach() for x in teacher_out['raw_modalities']]

        dir_losses = []
        feat_losses = []
        for h_upd_s, h_raw_t in zip(upd_s, raw_t):
            pooled_s = h_upd_s.mean(dim=1)
            pooled_t = h_raw_t.mean(dim=1)
            dir_losses.append((1.0 - F.cosine_similarity(pooled_s, pooled_t, dim=-1)).mean())
            feat_losses.append(F.smooth_l1_loss(pooled_s, pooled_t.detach()))

        dir_loss = sum(dir_losses) / len(dir_losses)
        feat_loss = sum(feat_losses) / len(feat_losses)
        return dir_loss + self.lambda_comp_feat * feat_loss, dir_loss, feat_loss

    def forward(self, out, label, teacher_out=None, stage='student', epoch=None, total_epochs=None):
        l_task, l_sp, l_cls = self._task_loss(out, label)
        l_missing = self._missing_loss(out, label)

        zero = out['sentiment_preds'].new_tensor(0.0)
        l_hgd = l_rsgd = l_lang = l_cycle = l_topo = zero
        l_pgd = l_rcpd = l_proto = l_rank = zero
        l_dcd = l_sink = l_kl = l_regkd = l_distkd = zero
        l_trcd = l_trcd_dir = l_trcd_mag = zero
        l_rel = l_pair = l_tri = zero
        l_comp = l_comp_dir = l_comp_feat = zero

        if teacher_out is not None:
            l_proto = self._ema_proto_loss(out, teacher_out, label)
            l_pgd = l_rcpd = l_proto
            l_rel, l_pair, l_tri = self._relation_loss(out, teacher_out, label)
            l_hgd = l_rel
            l_rsgd = l_pair
            l_lang = l_pair
            l_cycle = l_tri
            l_topo = l_rel
            l_rank = zero
            l_dcd, l_sink, l_kl = self._dcd_loss(out, teacher_out)
            l_regkd, l_distkd = l_sink, l_kl
            l_comp, l_comp_dir, l_comp_feat = self._completion_loss(out, teacher_out)
            l_trcd = l_comp
            l_trcd_dir = l_comp_dir
            l_trcd_mag = l_comp_feat

        dist_scale = out['sentiment_preds'].new_tensor(1.0)
        proto_scale = out['sentiment_preds'].new_tensor(1.0)
        if epoch is not None and total_epochs is not None and total_epochs > 0:
            progress = float(epoch) / float(total_epochs)
            dist_scale = out['sentiment_preds'].new_tensor(max(0.1, 1.0 - progress))
            proto_scale = out['sentiment_preds'].new_tensor(min(0.9, progress))

        if stage == 'teacher':
            loss = self.lambda_task * l_task + self.lambda_missing * l_missing
        else:
            loss = (
                self.lambda_task * l_task
                + self.lambda_missing * l_missing
                + self.lambda_proto * l_proto
                + self.lambda_rel * l_rel
                + dist_scale * self.lambda_dcd * l_dcd
                + self.lambda_comp * l_comp
            )

        return {
            'loss': loss,
            'l_sp': l_sp,
            'l_cls': l_cls,
            'l_missing': l_missing,
            'l_hgd': l_hgd,
            'l_rsgd': l_rsgd,
            'l_lang': l_lang,
            'l_cycle': l_cycle,
            'l_topo': l_topo,
            'l_pgd': l_pgd,
            'l_rcpd': l_rcpd,
            'l_proto': l_proto,
            'l_rank': l_rank,
            'l_rel': l_rel,
            'l_pair': l_pair,
            'l_tri': l_tri,
            'l_dcd': l_dcd,
            'l_sink': l_sink,
            'l_kl': l_kl,
            'l_regkd': l_regkd,
            'l_distkd': l_distkd,
            'l_trcd': l_trcd,
            'l_trcd_dir': l_trcd_dir,
            'l_trcd_mag': l_trcd_mag,
            'l_comp': l_comp,
            'l_comp_dir': l_comp_dir,
            'l_comp_feat': l_comp_feat,
            'dist_scale': dist_scale,
            'proto_scale': proto_scale
        }
