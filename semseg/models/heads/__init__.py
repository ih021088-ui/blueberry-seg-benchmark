from .upernet import UPerHead
from .segformer import SegFormerHead
from .sfnet import SFHead
from .fpn import FPNHead
from .fapn import FaPNHead
from .fcn import FCNHead
from .condnet import CondHead
from .lawin import LawinHead
from .lightham import LightHamHead
from .topformer import TopFormerHead
from .ccaseg import CCASegHead
from .birefnet import BiRefHead

__all__ = [
    'UPerHead',
    'SegFormerHead',
    'SFHead',
    'FPNHead',
    'FaPNHead',
    'FCNHead',
    'CondHead',
    'LawinHead',
    'LightHamHead',
    'TopFormerHead',
    'CCASegHead',
    'BiRefHead',
]
