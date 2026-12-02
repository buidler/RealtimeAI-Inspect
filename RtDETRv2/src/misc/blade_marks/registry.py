from .v0_global_hough import build_blade_mark_mask as build_blade_mark_mask_v0
from .v0_global_hough import remove_blade_marks as remove_blade_marks_v0
from .v1_dominant_angle import build_blade_mark_mask as build_blade_mark_mask_v1
from .v1_dominant_angle import remove_blade_marks as remove_blade_marks_v1
from .v1_1_balanced_dominant import build_blade_mark_mask as build_blade_mark_mask_v1_1
from .v1_1_balanced_dominant import remove_blade_marks as remove_blade_marks_v1_1
from .v2_roi_evidence import build_blade_mark_mask as build_blade_mark_mask_v2
from .v2_roi_evidence import remove_blade_marks as remove_blade_marks_v2
from .v3_maskhead_fusion import build_blade_mark_mask as build_blade_mark_mask_v3
from .v3_maskhead_fusion import remove_blade_marks as remove_blade_marks_v3
from .v3_1_blade_head_gate import build_blade_mark_mask as build_blade_mark_mask_v3_1
from .v3_1_blade_head_gate import remove_blade_marks as remove_blade_marks_v3_1
from .v4_wider_roi_gate import build_blade_mark_mask as build_blade_mark_mask_v4
from .v4_wider_roi_gate import remove_blade_marks as remove_blade_marks_v4
from .v4_1_relaxed_joint_gate import build_blade_mark_mask as build_blade_mark_mask_v4_1
from .v4_1_relaxed_joint_gate import remove_blade_marks as remove_blade_marks_v4_1
from .v4_2_trad_target_switch import build_blade_mark_mask as build_blade_mark_mask_v4_2
from .v4_2_trad_target_switch import remove_blade_marks as remove_blade_marks_v4_2
from .v4_3_relaxed_head_gate import build_blade_mark_mask as build_blade_mark_mask_v4_3
from .v4_3_relaxed_head_gate import remove_blade_marks as remove_blade_marks_v4_3


DEFAULT_BLADE_MARK_VERSION = "v0_global_hough"
V1_BLADE_MARK_VERSION = "v1_dominant_angle"
V1_1_BLADE_MARK_VERSION = "v1_1_balanced_dominant"
V2_BLADE_MARK_VERSION = "v2_roi_evidence"
V3_BLADE_MARK_VERSION = "v3_maskhead_fusion"
V3_1_BLADE_MARK_VERSION = "v3_1_blade_head_gate"
V4_BLADE_MARK_VERSION = "v4_wider_roi_gate"
V4_1_BLADE_MARK_VERSION = "v4_1_relaxed_joint_gate"
V4_2_BLADE_MARK_VERSION = "v4_2_trad_target_switch"
V4_3_BLADE_MARK_VERSION = "v4_3_relaxed_head_gate"

_BUILD_MASK_FNS = {
    DEFAULT_BLADE_MARK_VERSION: build_blade_mark_mask_v0,
    V1_BLADE_MARK_VERSION: build_blade_mark_mask_v1,
    V1_1_BLADE_MARK_VERSION: build_blade_mark_mask_v1_1,
    V2_BLADE_MARK_VERSION: build_blade_mark_mask_v2,
    V3_BLADE_MARK_VERSION: build_blade_mark_mask_v3,
    V3_1_BLADE_MARK_VERSION: build_blade_mark_mask_v3_1,
    V4_BLADE_MARK_VERSION: build_blade_mark_mask_v4,
    V4_1_BLADE_MARK_VERSION: build_blade_mark_mask_v4_1,
    V4_2_BLADE_MARK_VERSION: build_blade_mark_mask_v4_2,
    V4_3_BLADE_MARK_VERSION: build_blade_mark_mask_v4_3,
}

_REMOVE_FNS = {
    DEFAULT_BLADE_MARK_VERSION: remove_blade_marks_v0,
    V1_BLADE_MARK_VERSION: remove_blade_marks_v1,
    V1_1_BLADE_MARK_VERSION: remove_blade_marks_v1_1,
    V2_BLADE_MARK_VERSION: remove_blade_marks_v2,
    V3_BLADE_MARK_VERSION: remove_blade_marks_v3,
    V3_1_BLADE_MARK_VERSION: remove_blade_marks_v3_1,
    V4_BLADE_MARK_VERSION: remove_blade_marks_v4,
    V4_1_BLADE_MARK_VERSION: remove_blade_marks_v4_1,
    V4_2_BLADE_MARK_VERSION: remove_blade_marks_v4_2,
    V4_3_BLADE_MARK_VERSION: remove_blade_marks_v4_3,
}


def list_blade_mark_versions():
    return tuple(_REMOVE_FNS.keys())


def get_build_blade_mark_mask(version=DEFAULT_BLADE_MARK_VERSION):
    if version not in _BUILD_MASK_FNS:
        raise KeyError(f"unknown blade mark version: {version}")
    return _BUILD_MASK_FNS[version]


def get_remove_blade_marks(version=DEFAULT_BLADE_MARK_VERSION):
    if version not in _REMOVE_FNS:
        raise KeyError(f"unknown blade mark version: {version}")
    return _REMOVE_FNS[version]
