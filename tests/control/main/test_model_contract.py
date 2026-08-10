import copy
from pathlib import Path
import re

import pytest

import decoupled_wbc
from decoupled_wbc.control.main.model_contract import (
    GitIdentity,
    build_model_contract,
    digest_model_contract,
    validate_expected_model_contract,
)
from decoupled_wbc.control.main.teleop.configs.configs import ControlLoopConfig
from decoupled_wbc.control.robot_model.instantiation.g1 import (
    instantiate_g1_robot_model,
)

MODEL_KEYS = {"schema", "git", "robot_model", "urdf", "onnx_models"}
GIT_KEYS = {"commit", "working_tree_clean"}
ROBOT_KEYS = {
    "name",
    "joint_names",
    "lower_position_limits",
    "upper_position_limits",
    "upper_body_joint_names",
}
FILE_KEYS = {"relative_path", "sha256"}
ONNX_KEYS = {"role", "relative_path", "sha256", "input", "output"}
TENSOR_KEYS = {"name", "shape", "feature_size"}


def fake_onnx_inspector(path):
    return {
        "input": {
            "name": "observations",
            "shape": ["dynamic", 516],
            "feature_size": 516,
        },
        "output": {
            "name": "actions",
            "shape": ["dynamic", 15],
            "feature_size": 15,
        },
    }


def assert_exact_model_contract_types(contract):
    assert set(contract) == MODEL_KEYS
    assert type(contract["schema"]) is str
    assert set(contract["git"]) == GIT_KEYS
    assert type(contract["git"]["commit"]) is str
    assert type(contract["git"]["working_tree_clean"]) is bool
    robot = contract["robot_model"]
    assert set(robot) == ROBOT_KEYS
    assert robot["name"] == "g1_29dof_with_hand"
    for key in (
        "joint_names",
        "lower_position_limits",
        "upper_position_limits",
        "upper_body_joint_names",
    ):
        assert type(robot[key]) is list
    assert all(type(name) is str for name in robot["joint_names"])
    assert all(type(value) is float for value in robot["lower_position_limits"])
    assert all(type(value) is float for value in robot["upper_position_limits"])
    assert all(type(name) is str for name in robot["upper_body_joint_names"])
    assert set(contract["urdf"]) == FILE_KEYS
    assert contract["urdf"]["relative_path"] == (
        "control/robot_model/model_data/g1/g1_29dof_with_hand.urdf"
    )
    assert re.fullmatch(r"[0-9a-f]{64}", contract["urdf"]["sha256"])
    assert type(contract["onnx_models"]) is list
    assert [entry["role"] for entry in contract["onnx_models"]] == [
        "balance",
        "walk",
    ]
    for entry in contract["onnx_models"]:
        assert set(entry) == ONNX_KEYS
        assert type(entry["relative_path"]) is str
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        for direction, feature_size in (("input", 516), ("output", 15)):
            signature = entry[direction]
            assert set(signature) == TENSOR_KEYS
            assert type(signature["name"]) is str
            assert type(signature["shape"]) is list
            assert all(type(dim) in (str, int) for dim in signature["shape"])
            assert type(signature["feature_size"]) is int
            assert signature["feature_size"] == feature_size


def test_model_contract_is_canonical_and_complete():
    model = instantiate_g1_robot_model(waist_location="lower_and_upper_body")
    contract = build_model_contract(
        robot_model=model,
        config=ControlLoopConfig(interface="sim", enable_waist=True, domain_id=42),
        repository_root=Path(decoupled_wbc.__file__).resolve().parent,
        git_identity=GitIdentity(commit="a" * 40, working_tree_clean=True),
        onnx_inspector=fake_onnx_inspector,
    )
    assert contract["schema"] == "decoupled_wbc.g1-model-contract.v1"
    assert_exact_model_contract_types(contract)
    assert contract["git"] == {
        "commit": "a" * 40,
        "working_tree_clean": True,
    }
    assert len(contract["robot_model"]["joint_names"]) == 43
    assert len(contract["robot_model"]["lower_position_limits"]) == 43
    assert len(contract["robot_model"]["upper_position_limits"]) == 43
    assert len(contract["robot_model"]["upper_body_joint_names"]) == 31
    assert digest_model_contract(contract) == digest_model_contract(dict(contract))


def test_model_contract_rejects_wrong_onnx_feature_signature():
    def wrong_inspector(path):
        del path
        return {
            "input": {
                "name": "observations",
                "shape": ["dynamic", 515],
                "feature_size": 515,
            },
            "output": {
                "name": "actions",
                "shape": ["dynamic", 15],
                "feature_size": 15,
            },
        }

    with pytest.raises(ValueError, match="516"):
        build_model_contract(
            robot_model=instantiate_g1_robot_model(
                waist_location="lower_and_upper_body"
            ),
            config=ControlLoopConfig(interface="sim", enable_waist=True, domain_id=42),
            repository_root=Path(decoupled_wbc.__file__).resolve().parent,
            git_identity=GitIdentity(commit="a" * 40, working_tree_clean=True),
            onnx_inspector=wrong_inspector,
        )


@pytest.fixture
def valid_contract():
    return build_model_contract(
        robot_model=instantiate_g1_robot_model(waist_location="lower_and_upper_body"),
        config=ControlLoopConfig(interface="sim", enable_waist=True, domain_id=42),
        repository_root=Path(decoupled_wbc.__file__).resolve().parent,
        git_identity=GitIdentity(commit="a" * 40, working_tree_clean=True),
        onnx_inspector=fake_onnx_inspector,
    )


@pytest.mark.parametrize(
    "path,value",
    [
        (("robot_model", "lower_position_limits", 35), -9.0),
        (("robot_model", "joint_names", 0), "reordered_joint"),
        (("urdf", "sha256"), "0" * 64),
        (("onnx_models", 0, "sha256"), "0" * 64),
        (("git", "commit"), "0" * 40),
        (("git", "working_tree_clean"), False),
        (("robot_model", "name"), "another_model"),
    ],
)
def test_each_identity_mutation_changes_digest_and_is_rejected(
    valid_contract, path, value
):
    actual = copy.deepcopy(valid_contract)
    target = actual
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert digest_model_contract(actual) != digest_model_contract(valid_contract)
    with pytest.raises(ValueError, match="connected WBC model contract mismatch"):
        validate_expected_model_contract(actual, valid_contract)
