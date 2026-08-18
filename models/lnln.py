import torch
from torch import nn
from torch.nn import functional as F

from .basic_layers import Transformer, CrossTransformer
from .bert import BertTextEncoder


class MissingPositionPredictor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


class ComplementAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.dim_head = max(1, dim // heads)
        inner_dim = self.dim_head * heads
        self.scale = self.dim_head ** -0.5
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, dim)

    def forward(self, q_input, k_input, v_input):
        q = self.to_q(q_input)
        k = self.to_k(k_input)
        v = self.to_v(v_input)

        q = q.view(q.size(0), q.size(1), self.heads, self.dim_head).transpose(1, 2)
        k = k.view(k.size(0), k.size(1), self.heads, self.dim_head).transpose(1, 2)
        v = v.view(v.size(0), v.size(1), self.heads, self.dim_head).transpose(1, 2)

        score = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = torch.softmax(score, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(q_input.size(0), q_input.size(1), -1)
        return self.to_out(out), attn.mean(dim=1)


class AuxiliaryComplement(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.cross_12 = ComplementAttention(dim, heads)
        self.cross_21 = ComplementAttention(dim, heads)
        self.aux_1_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        self.aux_2_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        self.interaction_proj = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Linear(dim, 3)
        )
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )

    def _align_tokens(self, x, target_len):
        if x.size(1) == target_len:
            return x
        x = x.transpose(1, 2)
        x = F.interpolate(x, size=target_len, mode='linear', align_corners=False)
        return x.transpose(1, 2)

    def forward(self, dominant, aux_1, aux_2):
        target_len = dominant.size(1)

        cand_1 = self.aux_1_proj(self._align_tokens(aux_1, target_len))
        cand_2 = self.aux_2_proj(self._align_tokens(aux_2, target_len))

        inter_12, attn_12 = self.cross_12(aux_1, aux_2, aux_2)
        inter_21, attn_21 = self.cross_21(aux_2, aux_1, aux_1)
        inter_12 = self._align_tokens(inter_12, target_len)
        inter_21 = self._align_tokens(inter_21, target_len)
        cand_12 = self.interaction_proj(torch.cat([inter_12, inter_21], dim=-1))

        gate = torch.softmax(self.gate(torch.cat([cand_1, cand_2, cand_12], dim=-1)), dim=-1)
        formula_comp = (
            gate[..., 0:1] * cand_1
            + gate[..., 1:2] * cand_2
            + gate[..., 2:3] * cand_12
        )
        comp = formula_comp + self.ffn(formula_comp)
        return comp, gate, [attn_12, attn_21], formula_comp


class HeterogeneousGraphBuilder(nn.Module):
    def __init__(self, dim, num_classes, graph_dim=None):
        super().__init__()

    def forward(self, modality_logits, modality_feats):
        norm_logits = [F.normalize(logit, dim=-1) for logit in modality_logits]
        norm_feats = [F.normalize(feat, dim=-1) for feat in modality_feats]
        edge_pairs = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
        edge_scores = []
        for src, tgt in edge_pairs:
            logit_sim = (norm_logits[src] * norm_logits[tgt]).sum(dim=-1, keepdim=True)
            feat_sim = (norm_feats[src] * norm_feats[tgt]).sum(dim=-1, keepdim=True)
            edge_scores.append(logit_sim + feat_sim)
        edge_scores = torch.cat(edge_scores, dim=-1)
        edge_weights = torch.softmax(edge_scores, dim=-1)
        return edge_weights, torch.stack(modality_feats, dim=1)


class LNLN(nn.Module):
    def __init__(self, args):
        super(LNLN, self).__init__()

        feature_cfg = args['model']['feature_extractor']
        dmml_cfg = args['model']['dmml']
        distill_cfg = args['model'].get('distill', {})

        self.dataset_name = args['dataset']['datasetName']
        self.token_len_l = feature_cfg['token_length'][0]
        self.token_len_v = feature_cfg['token_length'][1]
        self.token_len_a = feature_cfg['token_length'][2]
        self.dim = feature_cfg['hidden_dims'][0]
        self.num_classes = distill_cfg.get('num_classes', 5 if self.dataset_name == 'sims' else 7)

        self.bertmodel = BertTextEncoder(
            use_finetune=True,
            transformers='bert',
            pretrained=feature_cfg['bert_pretrained']
        )

        self.proj_l = nn.Sequential(
            nn.Linear(feature_cfg['input_dims'][0], feature_cfg['hidden_dims'][0]),
            Transformer(
                num_frames=feature_cfg['input_length'][0],
                save_hidden=False,
                token_len=feature_cfg['token_length'][0],
                dim=feature_cfg['hidden_dims'][0],
                depth=feature_cfg['depth'],
                heads=feature_cfg['heads'],
                mlp_dim=feature_cfg['hidden_dims'][0])
        )

        self.proj_v = nn.Sequential(
            nn.Linear(feature_cfg['input_dims'][1], feature_cfg['hidden_dims'][1]),
            Transformer(
                num_frames=feature_cfg['input_length'][1],
                save_hidden=False,
                token_len=feature_cfg['token_length'][1],
                dim=feature_cfg['hidden_dims'][1],
                depth=feature_cfg['depth'],
                heads=feature_cfg['heads'],
                mlp_dim=feature_cfg['hidden_dims'][1])
        )

        self.proj_a = nn.Sequential(
            nn.Linear(feature_cfg['input_dims'][2], feature_cfg['hidden_dims'][2]),
            Transformer(
                num_frames=feature_cfg['input_length'][2],
                save_hidden=False,
                token_len=feature_cfg['token_length'][2],
                dim=feature_cfg['hidden_dims'][2],
                depth=feature_cfg['depth'],
                heads=feature_cfg['heads'],
                mlp_dim=feature_cfg['hidden_dims'][2])
        )

        heads = feature_cfg['heads']
        self.missing_l = MissingPositionPredictor(self.dim)
        self.missing_a = MissingPositionPredictor(self.dim)
        self.missing_v = MissingPositionPredictor(self.dim)

        self.complement_l = AuxiliaryComplement(self.dim, heads)
        self.complement_a = AuxiliaryComplement(self.dim, heads)
        self.complement_v = AuxiliaryComplement(self.dim, heads)

        fusion_source_len = self.token_len_l + self.token_len_a + self.token_len_v
        self.language_fusion = CrossTransformer(
            source_num_frames=fusion_source_len,
            tgt_num_frames=self.token_len_l,
            dim=dmml_cfg['fuison_transformer']['input_dim'],
            depth=dmml_cfg['fuison_transformer']['depth'],
            heads=dmml_cfg['fuison_transformer']['heads'],
            mlp_dim=dmml_cfg['fuison_transformer']['hidden_dim'])

        self.regression_head = nn.Linear(dmml_cfg['regression']['input_dim'], dmml_cfg['regression']['out_dim'])
        self.distribution_head = nn.Linear(dmml_cfg['regression']['input_dim'], self.num_classes)
        self.modality_distribution_heads = nn.ModuleList([
            nn.Linear(self.dim, self.num_classes),
            nn.Linear(self.dim, self.num_classes),
            nn.Linear(self.dim, self.num_classes)
        ])
        self.graph_builder = HeterogeneousGraphBuilder(self.dim, self.num_classes)

    def _encode_modalities(self, inputs):
        vision, audio, language = inputs
        h_l = self.proj_l(self.bertmodel(language))[:, :self.token_len_l]
        h_a = self.proj_a(audio)[:, :self.token_len_a]
        h_v = self.proj_v(vision)[:, :self.token_len_v]
        return h_l, h_a, h_v

    def _complete_modalities(self, h_l, h_a, h_v, force_complete=False):
        miss_l = self.missing_l(h_l)
        miss_a = self.missing_a(h_a)
        miss_v = self.missing_v(h_v)

        comp_l, gate_l, attn_l, formula_comp_l = self.complement_l(h_l, h_a, h_v)
        comp_a, gate_a, attn_a, formula_comp_a = self.complement_a(h_a, h_l, h_v)
        comp_v, gate_v, attn_v, formula_comp_v = self.complement_v(h_v, h_l, h_a)

        if force_complete:
            replace_l = torch.zeros_like(miss_l)
            replace_a = torch.zeros_like(miss_a)
            replace_v = torch.zeros_like(miss_v)
        else:
            replace_l, replace_a, replace_v = miss_l, miss_a, miss_v

        upd_l = (1.0 - replace_l) * h_l + replace_l * comp_l
        upd_a = (1.0 - replace_a) * h_a + replace_a * comp_a
        upd_v = (1.0 - replace_v) * h_v + replace_v * comp_v

        graph_edges = torch.cat([
            gate_l.mean(dim=1),
            gate_a.mean(dim=1),
            gate_v.mean(dim=1)
        ], dim=-1)

        return {
            'raw_modalities': [h_l, h_a, h_v],
            'updated_modalities': [upd_l, upd_a, upd_v],
            'missing_preds': [miss_l, miss_a, miss_v],
            'complement_features': [comp_l, comp_a, comp_v],
            'formula_complement_features': [formula_comp_l, formula_comp_a, formula_comp_v],
            'complement_gates': [gate_l, gate_a, gate_v],
            'complement_attns': [attn_l, attn_a, attn_v],
            'graph_edges': graph_edges
        }

    def _teacher_modalities(self, h_l, h_a, h_v):
        zero_l = h_l.new_zeros(h_l.size(0), h_l.size(1), 1)
        zero_a = h_a.new_zeros(h_a.size(0), h_a.size(1), 1)
        zero_v = h_v.new_zeros(h_v.size(0), h_v.size(1), 1)
        return {
            'raw_modalities': [h_l, h_a, h_v],
            'updated_modalities': [h_l, h_a, h_v],
            'missing_preds': [zero_l, zero_a, zero_v],
            'complement_features': [h_l, h_a, h_v],
            'formula_complement_features': [h_l, h_a, h_v],
            'complement_gates': None,
            'complement_attns': None,
            'graph_edges': None
        }

    def _predict(self, updated_modalities):
        upd_l, upd_a, upd_v = updated_modalities
        source = torch.cat([upd_l, upd_a, upd_v], dim=1)
        fused_tokens = self.language_fusion(source, upd_l)
        fusion_feat = torch.mean(fused_tokens[:, 1:], dim=1)

        sentiment_pred = self.regression_head(fusion_feat)
        dist_logits = self.distribution_head(fusion_feat)
        dist_probs = torch.softmax(dist_logits, dim=-1)

        modality_feats = [torch.mean(x, dim=1) for x in updated_modalities]
        modality_logits = [head(feat) for head, feat in zip(self.modality_distribution_heads, modality_feats)]
        modality_probs = [torch.softmax(logit, dim=-1) for logit in modality_logits]

        return {
            'sentiment_preds': sentiment_pred,
            'fusion_feat': fusion_feat,
            'dist_logits': dist_logits,
            'dist_probs': dist_probs,
            'modality_logits': modality_logits,
            'modality_probs': modality_probs,
            'modality_feats': modality_feats
        }

    def _build_graph(self, out):
        graph_edges, graph_nodes = self.graph_builder(out['modality_logits'], out['modality_feats'])
        return {
            'graph_edges': graph_edges,
            'graph_nodes': graph_nodes
        }

    def forward(self, complete_input, incomplete_input, stage='student'):
        if stage == 'teacher':
            inputs = complete_input
            force_complete = False
        else:
            inputs = incomplete_input
            force_complete = False

        h_l, h_a, h_v = self._encode_modalities(inputs)
        if stage == 'teacher':
            completion_out = self._teacher_modalities(h_l, h_a, h_v)
        else:
            completion_out = self._complete_modalities(h_l, h_a, h_v, force_complete=force_complete)
        pred_out = self._predict(completion_out['updated_modalities'])
        graph_out = self._build_graph(pred_out)

        out = {}
        out.update(completion_out)
        out.update(pred_out)
        out.update(graph_out)

        # Backward-compatible placeholders for old logging code paths.
        out['w'] = None
        out['effectiveness_discriminator_out'] = None
        out['rec_feats'] = None
        out['complete_feats'] = None
        return out


def build_model(args):
    return LNLN(args)
