"""MiniMPNN v0.2: Interface-First Core Specialist via Decoder-LoRA & Unbiased 20-AA Conditional DPO."""

__version__ = "0.2.0"

from .burial import (
    classify_binder_core_and_interface,
    classify_burial_layers,
    compute_cb_coordinates,
    compute_cb_neighbors,
    compute_monomer_rsasa_core,
    compute_outer_connected_rsasa,
    is_sequence_free_backbone,
)
from .design import (
    load_checkpoint_model,
    resolve_device,
    run_interface_first_pipeline,
)
from .dpo_loss import (
    build_interface_first_randn,
    decode_with_shared_encoder,
    exact_conditional_core_dpo_loss,
)
from .lora import (
    LoRALinear,
    count_trainable_parameters,
    export_merged_ligandmpnn_checkpoint,
    inject_decoder_lora,
    lora_l2_penalty,
    merge_lora_state_dict,
)

__all__ = [
    "__version__",
    "is_sequence_free_backbone",
    "compute_cb_coordinates",
    "compute_cb_neighbors",
    "classify_burial_layers",
    "compute_monomer_rsasa_core",
    "compute_outer_connected_rsasa",
    "classify_binder_core_and_interface",
    "load_checkpoint_model",
    "resolve_device",
    "run_interface_first_pipeline",
    "LoRALinear",
    "inject_decoder_lora",
    "count_trainable_parameters",
    "lora_l2_penalty",
    "merge_lora_state_dict",
    "export_merged_ligandmpnn_checkpoint",
    "build_interface_first_randn",
    "decode_with_shared_encoder",
    "exact_conditional_core_dpo_loss",
]
