from dataclasses import dataclass

import hashlib
import json
from pathlib import Path
import re
import subprocess

import onnxruntime as ort


MODEL_CONTRACT_SCHEMA = "decoupled_wbc.g1-model-contract.v1"
URDF_RELATIVE_PATH = "control/robot_model/model_data/g1/g1_29dof_with_hand.urdf"
ONNX_ROOT = Path("sim2mujoco/resources/robots/g1")


@dataclass(frozen=True)
class GitIdentity:
    commit: str
    working_tree_clean: bool


def canonical_json(value: dict[str, object]) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def digest_model_contract(contract: dict[str, object]) -> str:
    return hashlib.sha256(canonical_json(contract)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_git_identity(repository_root):
    root = Path(repository_root)
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise RuntimeError("WBC Git commit is not a full lowercase SHA")
    if status:
        raise RuntimeError("WBC working tree is not clean")
    return GitIdentity(commit=commit, working_tree_clean=True)


def _normalized_shape(shape):
    return [dimension if type(dimension) is int else "dynamic" for dimension in shape]


def inspect_onnx_signature(path):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("WBC ONNX must have exactly one input and one output")

    def tensor(node, expected_size):
        shape = _normalized_shape(node.shape)
        if not shape or shape[-1] != expected_size:
            raise ValueError(f"WBC ONNX feature size must be {expected_size}")
        return {
            "name": str(node.name),
            "shape": shape,
            "feature_size": expected_size,
        }

    return {
        "input": tensor(inputs[0], 516),
        "output": tensor(outputs[0], 15),
    }


def _validated_tensor_signature(value, expected_size):
    if type(value) is not dict or set(value) != {
        "name",
        "shape",
        "feature_size",
    }:
        raise ValueError("ONNX tensor signature key set")
    if type(value["name"]) is not str or not value["name"]:
        raise ValueError("ONNX tensor name")
    if (
        type(value["shape"]) is not list
        or not value["shape"]
        or any(type(dimension) not in (str, int) for dimension in value["shape"])
        or value["shape"][-1] != expected_size
        or type(value["feature_size"]) is not int
        or value["feature_size"] != expected_size
    ):
        raise ValueError(f"ONNX tensor feature size must be {expected_size}")
    return {
        "name": value["name"],
        "shape": list(value["shape"]),
        "feature_size": expected_size,
    }


def build_model_contract(
    robot_model,
    config,
    repository_root,
    *,
    git_identity=None,
    onnx_inspector=inspect_onnx_signature,
):
    root = Path(repository_root).resolve()
    identity = git_identity or inspect_git_identity(root)
    if (
        re.fullmatch(r"[0-9a-f]{40}", identity.commit) is None
        or identity.working_tree_clean is not True
    ):
        raise ValueError("invalid clean WBC Git identity")
    names = tuple(robot_model.joint_names)
    indices = tuple(robot_model.dof_index(name) for name in names)
    if len(names) != 43 or len(set(names)) != 43 or indices != tuple(range(43)):
        raise ValueError("G1 model must expose 43 unique ordered joints")
    lower = [float(robot_model.lower_joint_limits[index]) for index in indices]
    upper = [float(robot_model.upper_joint_limits[index]) for index in indices]
    if any(not low < high for low, high in zip(lower, upper, strict=True)):
        raise ValueError("G1 effective position limits are invalid")
    upper_indices = tuple(robot_model.get_joint_group_indices("upper_body"))
    upper_names = [names[index] for index in upper_indices]
    if len(upper_names) != 31 or len(set(upper_names)) != 31:
        raise ValueError("G1 upper body must expose 31 unique joints")

    urdf = root / URDF_RELATIVE_PATH
    model_paths = tuple(config.wbc_model_path.split(","))
    if model_paths != (
        "policy/GR00T-WholeBodyControl-Balance.onnx",
        "policy/GR00T-WholeBodyControl-Walk.onnx",
    ):
        raise ValueError("unexpected WBC ONNX model paths")
    onnx_models = []
    for role, relative in zip(("balance", "walk"), model_paths, strict=True):
        model_path = root / ONNX_ROOT / relative
        signature = onnx_inspector(model_path)
        if type(signature) is not dict or set(signature) != {"input", "output"}:
            raise ValueError("ONNX inspector key set")
        onnx_models.append(
            {
                "role": role,
                "relative_path": (ONNX_ROOT / relative).as_posix(),
                "sha256": sha256_file(model_path),
                "input": _validated_tensor_signature(signature["input"], 516),
                "output": _validated_tensor_signature(signature["output"], 15),
            }
        )
    return {
        "schema": MODEL_CONTRACT_SCHEMA,
        "git": {
            "commit": identity.commit,
            "working_tree_clean": identity.working_tree_clean,
        },
        "robot_model": {
            "name": "g1_29dof_with_hand",
            "joint_names": list(names),
            "lower_position_limits": lower,
            "upper_position_limits": upper,
            "upper_body_joint_names": upper_names,
        },
        "urdf": {
            "relative_path": URDF_RELATIVE_PATH,
            "sha256": sha256_file(urdf),
        },
        "onnx_models": onnx_models,
    }


def validate_expected_model_contract(actual, expected):
    if canonical_json(actual) != canonical_json(expected):
        raise ValueError("connected WBC model contract mismatch")


def build_model_contract_payload(config, robot_model):
    repository_root = Path(__file__).resolve().parents[2]
    contract = build_model_contract(robot_model, config, repository_root)
    payload = config.to_dict()
    payload["model_contract"] = contract
    payload["model_contract_sha256"] = digest_model_contract(contract)
    return payload
