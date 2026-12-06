"""Ablation config generation.

Produces modified :class:`HelixConfig`s toggling one design choice at a time so a
script can train/evaluate each and tabulate the deltas. Five groups: tokenizer,
contrastive components, continual-learning regularisers, motif module, and backbone,
plus the novelty conditions (strand-symmetric router, database-primed PWM bank).
Running is left to the eval/train scripts; this module only defines the recipes.
"""

from __future__ import annotations

import copy

from helix.config.loader import _validate_config, deep_merge
from helix.config.schema import HelixConfig

# Database priming of the PWM bank: JASPAR 2024 CORE (non-redundant, all taxa) for DNA
# and the Ray et al. 2013 RNAcompete RBP motifs (all species) for RNA. Paths resolve
# against the working directory, then the helix_model root (helix.model.motif_init).
PWM_DATABASE_FILES: list[str] = [
    "dna:data/raw/motifs/jaspar/JASPAR2024_CORE_non-redundant_pfms_meme.txt",
    "rna:data/raw/motifs/rbp/motif_databases/RNA/Ray2013_rbp_All_Species.meme",
]

# name -> nested override dict applied on top of the base config.
ABLATIONS: dict[str, dict] = {
    "full": {},
    # (1) tokenizer
    "tok_single_base": {"model": {"tokenizer": {"mode": "single_base"}}},
    "tok_fixed_chunk": {"model": {"tokenizer": {"mode": "fixed_chunk"}}},
    "tok_no_rar": {"model": {"tokenizer": {"use_rar": False}}},
    # (2) contrastive components
    "no_nce": {"loss": {"lambda_nce": 0.0}},
    "no_supcon": {"loss": {"lambda_supcon": 0.0}},
    "no_dom": {"loss": {"lambda_dom": 0.0}},
    # Added after tier C: no_contrastive beat full while no_nce lost, which isolates VICReg.
    "no_vicreg": {"loss": {"lambda_vicreg": 0.0}},
    "no_contrastive": {
        "loss": {"lambda_nce": 0.0, "lambda_supcon": 0.0, "lambda_vicreg": 0.0}
    },
    "unconditional_align": {"loss": {"conditional_alignment": False}},
    # (3) continual-learning regularisers
    "no_ortho": {"peft": {"orthogonality_lambda": 0.0}},
    "no_ewc": {"peft": {"ewc_lambda": 0.0}},
    "no_replay": {"peft": {"replay_buffer_size": 0, "replay_batch": 0}},
    # (4) motif module and local recovery
    "no_motif_bank": {"model": {"heads": {"motif_presence": False}},
                      "loss": {"lambda_motif": 0.0}},
    "no_motif_cross_attn": {"model": {"motif_module": {"use_cross_attention": False}}},
    "no_motif_routing": {"model": {"motif_module": {"condition_routing": False}}},
    "no_motif_context": {"model": {"motif_module": {"segment_context": False}}},
    # PWM bank kept for the presence head and export; no path into the encoder.
    "no_motif_conditioning": {
        "model": {
            "motif_module": {
                "condition_routing": False,
                "segment_context": False,
                "use_cross_attention": False,
            }
        }
    },
    "no_local_skip": {"model": {"local_reconstruction_skip": False}},
    # (4b) novelty: strand-symmetric router and a knowledge-primed PWM bank. The
    # t4_ablation and g4_final profiles enable both in `full`, so their removal
    # conditions are no_rc_sym_router and pwm_random_init; the switch-on conditions
    # below serve profiles that leave them off.
    "no_rc_sym_router": {"model": {"tokenizer": {"rc_symmetric_router": False}}},
    "pwm_random_init": {
        "model": {"motif_module": {"init": "random", "init_motif_files": []}}
    },
    "rc_sym_router": {"model": {"tokenizer": {"rc_symmetric_router": True}}},
    "pwm_db_init": {
        "model": {
            "motif_module": {
                "init": "database",
                "init_motif_files": PWM_DATABASE_FILES,
                "init_trainable": True,
            }
        }
    },
    "pwm_db_frozen": {
        "model": {
            "motif_module": {
                "init": "database",
                "init_motif_files": PWM_DATABASE_FILES,
                "init_trainable": False,
            }
        }
    },
    "pwm_col_shuffled": {
        "model": {
            "motif_module": {
                "init": "database",
                "init_motif_files": PWM_DATABASE_FILES,
                "init_trainable": True,
                "init_shuffle_columns": True,
            }
        }
    },
    # (5) backbone
    "transformer_only": {"model": {"backbone": {"attn_every": 1}}},
    "bimamba_only": {"model": {"backbone": {"attn_every": 100000}}},
    # (6) modality / continual modes (configs only; train separately)
    "dna_only_pretrain": {
        "data": {"include_modalities": ["DNA"]},
        "loss": {"lambda_struct": 0.0},
    },
    "rna_only_pretrain": {"data": {"include_modalities": ["RNA"]}},
    "peft_isolated": {
        "peft": {
            "mode": "isolated",
            "router": "known",
            "ewc_lambda": 0.0,
            "replay_buffer_size": 0,
            "replay_batch": 0,
        }
    },
    "peft_shared": {
        "peft": {
            "mode": "shared",
            "router": "known",
            "orthogonality_lambda": 0.0,
            "ewc_lambda": 1.0,
            "replay_buffer_size": 1024,
            "replay_batch": 8,
        }
    },
    # H4 control: the same sequential shared adapter with consolidation and replay
    # switched off, so their effect on forgetting can be measured against peft_shared.
    "peft_shared_plain": {
        "peft": {
            "mode": "shared",
            "router": "known",
            "orthogonality_lambda": 0.0,
            "ewc_lambda": 0.0,
            "replay_buffer_size": 0,
            "replay_batch": 0,
        }
    },
    "peft_routed": {
        "peft": {
            "mode": "routed",
            "router": "learned",
            "ewc_lambda": 0.0,
            "replay_buffer_size": 0,
            "replay_batch": 0,
        }
    },
    # (7) HELIX-v2 Wave 1 screen: single-view SSL (SIGReg / JEPA), modality-conditional
    # strand equivariance, position-indexed bidirectional hourglass + gated U-Net refiner,
    # pruned max+mean PWM FiLM, and fp16-safe backbone norms.
    "v2_sigreg": {
        "loss": {
            "lambda_nce": 0.0,
            "lambda_supcon": 0.0,
            "lambda_vicreg": 0.0,
            "lambda_rc": 0.0,
            "lambda_sigreg": 0.05,
        }
    },
    "v2_sigreg_jepa": {
        "model": {"heads": {"latent_predictor": True}},
        "loss": {
            "lambda_nce": 0.0,
            "lambda_supcon": 0.0,
            "lambda_vicreg": 0.0,
            "lambda_rc": 0.0,
            "lambda_sigreg": 0.05,
            "lambda_jepa": 0.1,
        },
    },
    "v2_modality_rc": {
        "model": {
            "tokenizer": {"rc_symmetric_router": True, "rc_symmetric_dna_only": True},
            "motif_module": {"dual_strand_dna": True},
        },
        "data": {"augmentation": {"dna_only_reverse_complement": True}},
        "loss": {
            "lambda_nce": 0.0,
            "lambda_supcon": 0.0,
            "lambda_vicreg": 0.0,
            "lambda_rc": 0.0,
            "rc_dna_only": True,
            "lambda_sigreg": 0.05,
        },
    },
    "v2_hourglass": {
        "model": {
            "tokenizer": {
                "bidirectional_upsample": True,
                "intra_segment_pos": True,
            },
            "local_refiner_layers": 1,
        },
        "loss": {
            "lambda_nce": 0.0,
            "lambda_supcon": 0.0,
            "lambda_vicreg": 0.0,
            "lambda_rc": 0.0,
            "lambda_sigreg": 0.05,
        },
    },
    "v2_motif_film": {
        "model": {
            "motif_module": {
                "use_cross_attention": False,
                "condition_routing": False,
                "segment_context": True,
                "segment_context_mode": "max_mean_film",
                "dual_strand_dna": True,
            }
        },
        "loss": {
            "lambda_nce": 0.0,
            "lambda_supcon": 0.0,
            "lambda_vicreg": 0.0,
            "lambda_rc": 0.0,
            "lambda_sigreg": 0.05,
        },
    },
    "v2_full": {
        "model": {
            "tokenizer": {
                "rc_symmetric_router": True,
                "rc_symmetric_dna_only": True,
                "bidirectional_upsample": True,
                "intra_segment_pos": True,
            },
            "backbone": {
                "norm_type": "rmsnorm",
                "qk_norm": True,
                "layer_scale_init": 0.1,
            },
            "motif_module": {
                "use_cross_attention": False,
                "condition_routing": False,
                "segment_context": True,
                "segment_context_mode": "max_mean_film",
                "dual_strand_dna": True,
            },
            "local_refiner_layers": 1,
        },
        "data": {"augmentation": {"dna_only_reverse_complement": True}},
        "loss": {
            "lambda_nce": 0.0,
            "lambda_supcon": 0.0,
            "lambda_vicreg": 0.0,
            "lambda_rc": 0.0,
            "rc_dna_only": True,
            "lambda_sigreg": 0.05,
        },
    },
    "v2_full_jepa": {
        "model": {
            "tokenizer": {
                "rc_symmetric_router": True,
                "rc_symmetric_dna_only": True,
                "bidirectional_upsample": True,
                "intra_segment_pos": True,
            },
            "backbone": {
                "norm_type": "rmsnorm",
                "qk_norm": True,
                "layer_scale_init": 0.1,
            },
            "motif_module": {
                "use_cross_attention": False,
                "condition_routing": False,
                "segment_context": True,
                "segment_context_mode": "max_mean_film",
                "dual_strand_dna": True,
            },
            "heads": {"latent_predictor": True},
            "local_refiner_layers": 1,
        },
        "data": {"augmentation": {"dna_only_reverse_complement": True}},
        "loss": {
            "lambda_nce": 0.0,
            "lambda_supcon": 0.0,
            "lambda_vicreg": 0.0,
            "lambda_rc": 0.0,
            "rc_dna_only": True,
            "lambda_sigreg": 0.05,
            "lambda_jepa": 0.1,
        },
    },
    "v2_full_attn": {
        "model": {
            "tokenizer": {
                "rc_symmetric_router": True,
                "rc_symmetric_dna_only": True,
                "bidirectional_upsample": True,
                "intra_segment_pos": True,
            },
            "backbone": {
                "attn_every": 1,
                "norm_type": "rmsnorm",
                "qk_norm": True,
                "layer_scale_init": 0.1,
            },
            "motif_module": {
                "use_cross_attention": False,
                "condition_routing": False,
                "segment_context": True,
                "segment_context_mode": "max_mean_film",
                "dual_strand_dna": True,
            },
            "local_refiner_layers": 1,
        },
        "data": {"augmentation": {"dna_only_reverse_complement": True}},
        "loss": {
            "lambda_nce": 0.0,
            "lambda_supcon": 0.0,
            "lambda_vicreg": 0.0,
            "lambda_rc": 0.0,
            "rc_dna_only": True,
            "lambda_sigreg": 0.05,
        },
    },
}
# Gate 1 follow-up (2026-11-29): v2_full_attn without SIGReg (MLM + motif losses only). Every Wave 1
# v2 condition has lambda_rc 0 and SIGReg on, so this separates SIGReg's effect before the final run.
ABLATIONS["v2_full_attn_nosigreg"] = {
    **ABLATIONS["v2_full_attn"],
    "loss": {**ABLATIONS["v2_full_attn"]["loss"], "lambda_sigreg": 0.0},
}

# ---- Wave 2 (clean SIGReg-free v2 with per-modality ratio control) ----------------
def _v2c_base(*, attn_only: bool = False, target_cr: float = 4.0, jepa: bool = False) -> dict:
    backbone: dict = {
        "norm_type": "rmsnorm",
        "qk_norm": True,
        "layer_scale_init": 0.1,
    }
    if attn_only:
        backbone["attn_every"] = 1
    loss: dict = {
        "lambda_nce": 0.0,
        "lambda_supcon": 0.0,
        "lambda_vicreg": 0.0,
        "lambda_rc": 0.0,
        "rc_dna_only": True,
        "lambda_sigreg": 0.0,
        "per_modality_ratio_loss": True,
    }
    model: dict = {
        "tokenizer": {
            "target_compression": target_cr,
            "rc_symmetric_router": True,
            "rc_symmetric_dna_only": True,
            "bidirectional_upsample": True,
            "intra_segment_pos": True,
        },
        "backbone": backbone,
        "motif_module": {
            "use_cross_attention": False,
            "condition_routing": False,
            "segment_context": True,
            "segment_context_mode": "max_mean_film",
            "dual_strand_dna": True,
        },
        "local_refiner_layers": 1,
    }
    if jepa:
        model["heads"] = {"latent_predictor": True}
        loss["lambda_jepa"] = 0.1
    return {
        "model": model,
        "data": {"augmentation": {"dna_only_reverse_complement": True}},
        "loss": loss,
    }


def _v2c_loo_suite(prefix: str, base_spec: dict) -> dict[str, dict]:
    """Leave-one-out ablation suite removing one v2 methodological upgrade at a time."""
    return {
        f"{prefix}_no_modality_rc": deep_merge(
            base_spec,
            {
                "model": {
                    "tokenizer": {"rc_symmetric_dna_only": False},
                    "motif_module": {"dual_strand_dna": False},
                },
                "data": {"augmentation": {"dna_only_reverse_complement": False}},
            },
        ),
        f"{prefix}_no_hourglass": deep_merge(
            base_spec,
            {
                "model": {
                    "tokenizer": {"bidirectional_upsample": False, "intra_segment_pos": False},
                    "local_refiner_layers": 0,
                }
            },
        ),
        f"{prefix}_no_motif_film": deep_merge(
            base_spec,
            {
                "model": {
                    "motif_module": {
                        "segment_context": False,
                        "segment_context_mode": "mean",
                        "dual_strand_dna": False,
                    }
                }
            },
        ),
        f"{prefix}_no_v2_norms": deep_merge(
            base_spec,
            {
                "model": {
                    "backbone": {
                        "norm_type": "layernorm",
                        "qk_norm": False,
                        "layer_scale_init": 0.0,
                    }
                }
            },
        ),
        f"{prefix}_no_per_mod_ratio": deep_merge(
            base_spec,
            {"loss": {"per_modality_ratio_loss": False}},
        ),
    }


ABLATIONS.update(
    {
        "v2c_hybrid_cr6": _v2c_base(attn_only=False, target_cr=6.0, jepa=False),
        "v2c_attn_cr6": _v2c_base(attn_only=True, target_cr=6.0, jepa=False),
        "v2c_hybrid_cr4": _v2c_base(attn_only=False, target_cr=4.0, jepa=False),
        "v2c_attn_cr4": _v2c_base(attn_only=True, target_cr=4.0, jepa=False),
        "v2c_hybrid_cr3": _v2c_base(attn_only=False, target_cr=3.0, jepa=False),
        "v2c_hybrid_jepa_cr4": _v2c_base(attn_only=False, target_cr=4.0, jepa=True),
        "v2c_attn_jepa_cr4": _v2c_base(attn_only=True, target_cr=4.0, jepa=True),
        "v2c_fixed_chunk_cr4": deep_merge(
            _v2c_base(attn_only=False, target_cr=4.0, jepa=False),
            {"model": {"tokenizer": {"mode": "fixed_chunk"}}},
        ),
        "v2c_attn_fixed_chunk_cr4": deep_merge(
            _v2c_base(attn_only=True, target_cr=4.0, jepa=False),
            {"model": {"tokenizer": {"mode": "fixed_chunk"}}},
        ),
        "v2c_single_base": deep_merge(
            _v2c_base(attn_only=False, target_cr=1.0, jepa=False),
            {
                "model": {"tokenizer": {"mode": "single_base", "target_compression": 1.0}},
                "loss": {"lambda_ratio": 0.0, "per_modality_ratio_loss": False},
            },
        ),
    }
)
ABLATIONS.update(_v2c_loo_suite("v2c_hybrid_cr4", ABLATIONS["v2c_hybrid_cr4"]))
ABLATIONS.update(_v2c_loo_suite("v2c_attn_cr4", ABLATIONS["v2c_attn_cr4"]))
ABLATIONS.update(_v2c_loo_suite("v2c_hybrid_cr6", ABLATIONS["v2c_hybrid_cr6"]))
ABLATIONS.update(_v2c_loo_suite("v2c_attn_cr6", ABLATIONS["v2c_attn_cr6"]))
ABLATIONS["v2c_hybrid_jepa_cr4_pwm_shuffled"] = deep_merge(
    ABLATIONS["v2c_hybrid_jepa_cr4"],
    {
        "model": {
            "motif_module": {
                "init": "database",
                "init_motif_files": PWM_DATABASE_FILES,
                "init_trainable": True,
                "init_shuffle_columns": True,
            }
        }
    },
)

EXPERIMENT_MATRIX: dict[str, list[str]] = {
    "pretraining_modality": ["full", "dna_only_pretrain", "rna_only_pretrain"],
    "tokenization": ["full", "tok_single_base", "tok_fixed_chunk"],
    "backbone": ["full", "bimamba_only", "transformer_only"],
    "representation_objective": ["full", "no_nce", "no_dom", "no_vicreg", "no_contrastive"],
    "continual_mode": ["peft_isolated", "peft_shared", "peft_shared_plain", "peft_routed"],
    "motif_conditioning": [
        "full",
        "no_motif_conditioning",
        "no_motif_routing",
        "no_motif_context",
        "no_motif_cross_attn",
    ],
    "motif_controls": ["full", "no_motif_bank", "random_filter_control"],
    # Training conditions behind the novelty claims, with the router-without-PWM
    # control. The compression knob and boundary alignment are evaluation-only
    # workflows (compression-sweep, boundary-align) run on these checkpoints.
    "novelty": [
        "full",
        "no_rc_sym_router",
        "pwm_random_init",
        "pwm_db_frozen",
        "no_motif_routing",
    ],
    "v2_wave1": [
        "v2_sigreg",
        "v2_sigreg_jepa",
        "v2_modality_rc",
        "v2_hourglass",
        "v2_motif_film",
        "v2_full",
        "v2_full_jepa",
        "v2_full_attn",
    ],
    "v2_gate1": ["v2_full_attn", "v2_full_attn_nosigreg"],
    "v2_wave2a": [
        "v2c_hybrid_cr6",
        "v2c_attn_cr6",
        "v2c_hybrid_cr4",
        "v2c_attn_cr4",
        "v2c_hybrid_jepa_cr4",
        "v2c_attn_jepa_cr4",
        "v2c_fixed_chunk_cr4",
        "v2c_single_base",
    ],
    "v2_wave2b_hybrid_cr4": [
        "v2c_hybrid_cr4_no_modality_rc",
        "v2c_hybrid_cr4_no_hourglass",
        "v2c_hybrid_cr4_no_motif_film",
        "v2c_hybrid_cr4_no_v2_norms",
        "v2c_hybrid_cr4_no_per_mod_ratio",
    ],
    "v2_wave2b_attn_cr4": [
        "v2c_attn_cr4_no_modality_rc",
        "v2c_attn_cr4_no_hourglass",
        "v2c_attn_cr4_no_motif_film",
        "v2c_attn_cr4_no_v2_norms",
        "v2c_attn_cr4_no_per_mod_ratio",
        "v2c_attn_fixed_chunk_cr4",
    ],
}

# Evaluated by `helix motif-validate --condition random_filter_control`.
# It is not a training config: the PWM bank is reinitialized on a frozen checkpoint.
EVALUATION_ONLY_CONDITIONS = {"random_filter_control"}


def conditions_for_groups(groups: list[str]) -> list[str]:
    """Return the ordered condition names required by one or more matrix groups."""
    unknown = [group for group in groups if group not in EXPERIMENT_MATRIX]
    if unknown:
        raise KeyError(
            f"Unknown experiment-matrix groups: {unknown}. "
            f"Options: {list(EXPERIMENT_MATRIX)}"
        )
    names: list[str] = []
    for group in groups:
        for name in EXPERIMENT_MATRIX[group]:
            if name not in names:
                names.append(name)
    return names


def list_ablations() -> list[str]:
    return list(ABLATIONS)


def make_ablation_config(base: HelixConfig, name: str) -> HelixConfig:
    """Return a new config with the named ablation applied to a copy of ``base``."""
    if name not in ABLATIONS:
        raise KeyError(f"Unknown ablation '{name}'. Options: {list_ablations()}")
    merged = deep_merge(copy.deepcopy(base.to_dict()), ABLATIONS[name])
    cfg = HelixConfig.from_dict(merged)
    _validate_config(cfg)
    cfg.run.run_name = f"{base.profile}-ablation-{name}"
    return cfg
