"""
jepa_core: Modular Prototype JEPA-P + SADL + System-2 Latent Planning Core.

Modality-agnostic engine for grounded world modeling, anti-collapse representation
learning (SADL), zero-drift multi-step latent rollouts (PrototypeManifoldSnap),
and millisecond System-2 planning (LatentBeamPlanner & NeDOLatentOptimizer).
"""

from jepa_core.blocks import AsymAdaLNBlock, BiDirBlock, PrototypeManifoldSnap
from jepa_core.growing import GrowingCartridgeManager, MultiCartridgeLoRALinear, inject_cartridge_lora
from jepa_core.intact import IntentActionActor, SIGReg
from jepa_core.planners import DiscreteDiffusionPlanner, LatentBeamPlanner, NeDOLatentOptimizer
from jepa_core.sadl import logdet_excitation, logdet_transmission, sadl_loss
from jepa_core.world_model import PrototypeJEPAWorldModel

__all__ = [
    "AsymAdaLNBlock",
    "BiDirBlock",
    "PrototypeManifoldSnap",
    "PrototypeJEPAWorldModel",
    "IntentActionActor",
    "SIGReg",
    "GrowingCartridgeManager",
    "MultiCartridgeLoRALinear",
    "inject_cartridge_lora",
    "DiscreteDiffusionPlanner",
    "LatentBeamPlanner",
    "NeDOLatentOptimizer",
    "logdet_excitation",
    "logdet_transmission",
    "sadl_loss",
]
