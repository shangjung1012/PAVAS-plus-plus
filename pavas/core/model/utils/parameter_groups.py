import logging

log = logging.getLogger()


import re

# Physics-conditioning modules added on top of MMAudio (PAVAS Phy-Adapter + PAVAS++ branches).
# They start from zero / small init, so at the fine-tuning LR (1e-5) they barely move in 10k steps:
# `phys_lr_mult` gives them their own, larger learning rate.
PHYS_PARAM_RE = re.compile(
    r'(adaLN_modulation_[mvj]\.|(^|\.)alpha_[mvj]$|^(mass_|vel_|velocity_embed|vel_dir_proj|impulse_embed|imp_|obj_|'
    r'patch_to_hidden|p_norm|p_gain|empty_obj_|oc_obj_pre_ln|level_proj|timbre_proj|event_enc\.))')
NO_DECAY_RE = re.compile(r'((^|\.)alpha_[mvj]$|^p_gain$|^empty_obj_|_token(_h)?$)')


def get_parameter_groups(model, cfg, print_log=False):
    """
    Assign different weight decays and learning rates to different parameters.
    Returns a parameter group which can be passed to the optimizer.
    """
    weight_decay = cfg.weight_decay
    # embed_weight_decay = cfg.embed_weight_decay
    # backbone_lr_ratio = cfg.backbone_lr_ratio
    base_lr = cfg.learning_rate

    backbone_params = []
    embed_params = []
    other_params = []
    phys_lr_mult = float(cfg.get('phys_lr_mult', 1.0)) if hasattr(cfg, 'get') else 1.0
    phys_params, phys_nodecay = [], []

    # embedding_names = ['summary_pos', 'query_init', 'query_emb', 'obj_pe']
    # embedding_names = [e + '.weight' for e in embedding_names]

    # inspired by detectron2
    memo = set()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Avoid duplicating parameters
        if param in memo:
            continue
        memo.add(param)

        if name.startswith('module'):
            name = name[7:]

        inserted = False
        # if name.startswith('pixel_encoder.'):
        #     backbone_params.append(param)
        #     inserted = True
        #     if print_log:
        #         log.info(f'{name} counted as a backbone parameter.')
        # else:
        #     for e in embedding_names:
        #         if name.endswith(e):
        #             embed_params.append(param)
        #             inserted = True
        #             if print_log:
        #                 log.info(f'{name} counted as an embedding parameter.')
        #             break

        # if not inserted:
        if phys_lr_mult != 1.0 and PHYS_PARAM_RE.search(name):
            (phys_nodecay if NO_DECAY_RE.search(name) else phys_params).append(param)
            continue
        other_params.append(param)

    parameter_groups = [
        # {
        #     'params': backbone_params,
        #     'lr': base_lr * backbone_lr_ratio,
        #     'weight_decay': weight_decay
        # },
        # {
        #     'params': embed_params,
        #     'lr': base_lr,
        #     'weight_decay': embed_weight_decay
        # },
        {
            'params': other_params,
            'lr': base_lr,
            'weight_decay': weight_decay
        },
    ]
    if phys_params or phys_nodecay:
        parameter_groups.append({'params': phys_params, 'lr': base_lr * phys_lr_mult, 'weight_decay': weight_decay})
        parameter_groups.append({'params': phys_nodecay, 'lr': base_lr * phys_lr_mult, 'weight_decay': 0.0})
        if print_log:
            n = sum(p.numel() for p in phys_params + phys_nodecay)
            log.info(f'phys_lr_mult={phys_lr_mult}: {len(phys_params) + len(phys_nodecay)} physics tensors '
                     f'({n / 1e6:.2f}M params) at lr {base_lr * phys_lr_mult:g}')

    return parameter_groups
