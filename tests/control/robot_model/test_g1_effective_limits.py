from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from decoupled_wbc.control.robot_model.instantiation.g1 import (
    instantiate_g1_robot_model,
)


SHOULDER_ALLOWLIST = {
    "left_shoulder_roll_joint": (0.19, 2.2515),
    "right_shoulder_roll_joint": (-2.2515, -0.19),
}

RIGHT_HAND_EXPECTED = {
    "right_hand_thumb_0_joint": (-1.04719755, 1.04719755),
    "right_hand_thumb_1_joint": (-1.04719755, 0.72431163),
    "right_hand_thumb_2_joint": (-1.74532925, 0.0),
    "right_hand_index_0_joint": (0.0, 1.57079632),
    "right_hand_index_1_joint": (0.0, 1.74532925),
    "right_hand_middle_0_joint": (0.0, 1.57079632),
    "right_hand_middle_1_joint": (0.0, 1.74532925),
}


def urdf_limits():
    path = Path(__file__).resolve().parents[3] / (
        "control/robot_model/model_data/g1/g1_29dof_with_hand.urdf"
    )
    result = {}
    for joint in ET.parse(path).getroot().findall("joint"):
        limit = joint.find("limit")
        if limit is not None and "lower" in limit.attrib:
            result[joint.attrib["name"]] = (
                float(limit.attrib["lower"]),
                float(limit.attrib["upper"]),
            )
    return result


@pytest.fixture(scope="module")
def effective_limits():
    model = instantiate_g1_robot_model(waist_location="lower_and_upper_body")
    upper_names = tuple(
        model.joint_names[index]
        for index in model.get_joint_group_indices("upper_body")
    )
    assert len(upper_names) == 31
    return model, upper_names


def test_effective_limits_equal_urdf_except_reviewed_shoulders(effective_limits):
    model, upper_names = effective_limits
    urdf = urdf_limits()
    for name in upper_names:
        index = model.dof_index(name)
        expected = SHOULDER_ALLOWLIST.get(name, urdf[name])
        np.testing.assert_allclose(
            [model.lower_joint_limits[index], model.upper_joint_limits[index]],
            expected,
            rtol=0,
            atol=1e-7,
            err_msg=name,
        )


def test_right_hand_limits_match_approved_table(effective_limits):
    model, _ = effective_limits
    for name, expected in RIGHT_HAND_EXPECTED.items():
        index = model.dof_index(name)
        np.testing.assert_allclose(
            [model.lower_joint_limits[index], model.upper_joint_limits[index]],
            expected,
            rtol=0,
            atol=1e-7,
            err_msg=name,
        )


def test_every_effective_boundary_accepts_inside_and_rejects_outside(
    effective_limits,
):
    model, upper_names = effective_limits
    for name in upper_names:
        index = model.dof_index(name)
        lower = float(model.lower_joint_limits[index])
        upper = float(model.upper_joint_limits[index])
        for value in (lower, (lower + upper) / 2.0, upper):
            assert lower <= value <= upper, name
        assert not lower <= lower - 1e-4 <= upper, name
        assert not lower <= upper + 1e-4 <= upper, name
