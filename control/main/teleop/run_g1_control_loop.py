from copy import deepcopy
from dataclasses import dataclass
import time
import tyro

from decoupled_wbc.control.envs.g1.g1_env import G1Env
from decoupled_wbc.control.main.constants import (
    CONTROL_GOAL_TOPIC,
    DEFAULT_BASE_HEIGHT,
    DEFAULT_NAV_CMD,
    DEFAULT_WRIST_POSE,
    JOINT_SAFETY_STATUS_TOPIC,
    LOWER_BODY_POLICY_STATUS_TOPIC,
    ROBOT_CONFIG_TOPIC,
    STATE_TOPIC_NAME,
)
from decoupled_wbc.control.main.model_contract import build_model_contract_payload
from decoupled_wbc.control.main.teleop.configs.configs import ControlLoopConfig
from decoupled_wbc.control.policy.wbc_policy_factory import get_wbc_policy
from decoupled_wbc.control.robot_model.instantiation.g1 import (
    instantiate_g1_robot_model,
)
from decoupled_wbc.control.utils.keyboard_dispatcher import (
    KeyboardDispatcher,
    KeyboardEStop,
    KeyboardListenerPublisher,
    ROSKeyboardDispatcher,
)
from decoupled_wbc.control.utils.messaging import (
    create_loop_manager,
    create_publisher,
    create_service_server,
    create_subscriber,
)
from decoupled_wbc.control.utils.telemetry import Telemetry

CONTROL_NODE_NAME = "ControlPolicy"


@dataclass(frozen=True)
class AttestedComponents:
    environment: object
    robot_model: object
    wbc_policy: object
    service_payload: dict[str, object]
    robot_config_server: object


class ProductionFactories:
    def loop_manager(self, backend, **kwargs):
        return create_loop_manager(backend, **kwargs)

    def robot_model(self, **kwargs):
        return instantiate_g1_robot_model(**kwargs)

    def environment(self, **kwargs):
        return G1Env(**kwargs)

    def policy(self, *args, **kwargs):
        return get_wbc_policy(*args, **kwargs)

    def model_contract_payload(self, config, model):
        return build_model_contract_payload(config, model)

    def service_server(self, backend, topic, payload):
        return create_service_server(backend, topic, payload)

    def publisher(self, backend, topic):
        return create_publisher(backend, topic)

    def telemetry(self, **kwargs):
        return Telemetry(**kwargs)

    def keyboard_listener(self):
        return KeyboardListenerPublisher()

    def keyboard_estop(self):
        return KeyboardEStop()

    def dispatcher(self, kind):
        if kind == "raw":
            return KeyboardDispatcher()
        if kind == "ros":
            return ROSKeyboardDispatcher()
        raise ValueError(f"Invalid keyboard dispatcher: {kind}, use 'raw' or 'ros'")

    def subscriber(self, backend, topic, **kwargs):
        return create_subscriber(backend, topic, **kwargs)


def _build_attested_components(config, backend, factories=None):
    factories = factories or ProductionFactories()
    created = []
    try:
        wbc_config = config.load_wbc_yaml()
        waist_location = "lower_and_upper_body" if config.enable_waist else "lower_body"
        robot_model = factories.robot_model(
            waist_location=waist_location,
            high_elbow_pose=config.high_elbow_pose,
        )
        environment = factories.environment(
            env_name=config.env_name,
            robot_model=robot_model,
            config=wbc_config,
            wbc_version=config.wbc_version,
            messaging_backend=backend,
        )
        created.append(("environment", environment))
        if environment.sim and not config.sim_sync_mode:
            environment.start_simulator()
        wbc_policy = factories.policy(
            "g1", robot_model, wbc_config, config.upper_body_joint_speed
        )
        created.append(("policy", wbc_policy))
        service_payload = factories.model_contract_payload(config, robot_model)
        robot_config_server = factories.service_server(
            backend, ROBOT_CONFIG_TOPIC, service_payload
        )
        created.append(("service", robot_config_server))
        return AttestedComponents(
            environment=environment,
            robot_model=robot_model,
            wbc_policy=wbc_policy,
            service_payload=service_payload,
            robot_config_server=robot_config_server,
        )
    except Exception as error:
        rollback_errors = _rollback_attested_construction(created)
        if rollback_errors:
            raise RuntimeError(
                f"{error}; construction rollback: " + "; ".join(rollback_errors)
            ) from error
        raise


def _rollback_attested_construction(created):
    errors = []
    for name, resource in reversed(created):
        close = getattr(resource, "close", None)
        if not callable(close):
            continue
        try:
            close()
        except Exception as error:
            errors.append(f"{name}: {error}")
    return tuple(errors)


def _close_attested_components(components):
    errors = []
    for name, resource in (
        ("service", components.robot_config_server),
        ("policy", components.wbc_policy),
        ("environment", components.environment),
    ):
        operation = getattr(resource, "close", None)
        if not callable(operation):
            continue
        try:
            operation()
        except Exception as error:
            errors.append(f"{name}: {error}")
    if errors:
        raise RuntimeError("attested cleanup failed: " + "; ".join(errors))


class CleanupOwner:
    def __init__(self):
        self._operations = []
        self._closed = False

    def own(self, name, operation):
        if self._closed:
            raise RuntimeError("cannot add a resource to a closed owner")
        self._operations.append((name, operation))

    def close(self):
        if self._closed:
            return ()
        self._closed = True
        errors = []
        for name, operation in reversed(self._operations):
            try:
                operation()
            except Exception as error:
                errors.append(f"{name}: {error}")
        return tuple(errors)


def _own_close_if_supported(owner, name, resource):
    close = getattr(resource, "close", None)
    if callable(close):
        owner.own(name, close)
    return resource


@dataclass(frozen=True)
class WbcRuntime:
    manager: object
    components: AttestedComponents
    data_exp_pub: object
    lower_body_policy_status_pub: object
    joint_safety_status_pub: object
    telemetry: object
    keyboard_listener_pub: object
    keyboard_estop: object
    dispatcher: object
    rate: object
    upper_body_policy_subscriber: object
    owner: CleanupOwner

    def close(self):
        errors = self.owner.close()
        if errors:
            raise RuntimeError("WBC cleanup failed: " + "; ".join(errors))


def _build_owned_runtime(config, factories=None):
    factories = factories or ProductionFactories()
    backend = config.messaging_backend
    if backend == "zmq" and config.keyboard_dispatcher_type == "ros":
        print(
            "ZMQ backend: forcing keyboard_dispatcher_type='raw' "
            "(ROS dispatcher unavailable)"
        )
        config.keyboard_dispatcher_type = "raw"
    owner = CleanupOwner()
    try:
        manager = factories.loop_manager(backend, node_name=CONTROL_NODE_NAME)
        owner.own("manager", manager.shutdown)

        components = _build_attested_components(config, backend, factories=factories)
        owner.own(
            "attested_components",
            lambda: _close_attested_components(components),
        )

        data_exp_pub = _own_close_if_supported(
            owner,
            "data_exp_pub",
            factories.publisher(backend, STATE_TOPIC_NAME),
        )
        lower_body_policy_status_pub = _own_close_if_supported(
            owner,
            "lower_body_policy_status_pub",
            factories.publisher(backend, LOWER_BODY_POLICY_STATUS_TOPIC),
        )
        joint_safety_status_pub = _own_close_if_supported(
            owner,
            "joint_safety_status_pub",
            factories.publisher(backend, JOINT_SAFETY_STATUS_TOPIC),
        )
        telemetry = factories.telemetry(window_size=100)
        keyboard_listener_pub = factories.keyboard_listener()
        keyboard_estop = factories.keyboard_estop()

        dispatcher = factories.dispatcher(config.keyboard_dispatcher_type)
        owner.own("dispatcher", dispatcher.stop)
        for listener in (
            components.environment,
            components.wbc_policy,
            keyboard_listener_pub,
            keyboard_estop,
        ):
            dispatcher.register(listener)
        dispatcher.start()

        rate = manager.create_rate(config.control_frequency)
        zmq_kw = {"host": config.zmq_host} if backend == "zmq" else {}
        upper_body_policy_subscriber = _own_close_if_supported(
            owner,
            "upper_body_policy_subscriber",
            factories.subscriber(backend, CONTROL_GOAL_TOPIC, **zmq_kw),
        )
        return WbcRuntime(
            manager=manager,
            components=components,
            data_exp_pub=data_exp_pub,
            lower_body_policy_status_pub=lower_body_policy_status_pub,
            joint_safety_status_pub=joint_safety_status_pub,
            telemetry=telemetry,
            keyboard_listener_pub=keyboard_listener_pub,
            keyboard_estop=keyboard_estop,
            dispatcher=dispatcher,
            rate=rate,
            upper_body_policy_subscriber=upper_body_policy_subscriber,
            owner=owner,
        )
    except Exception as error:
        rollback_errors = owner.close()
        if rollback_errors:
            raise RuntimeError(
                f"{error}; complete startup rollback: " + "; ".join(rollback_errors)
            ) from error
        raise


def main(config: ControlLoopConfig):
    runtime = _build_owned_runtime(config)
    manager = runtime.manager
    components = runtime.components
    env = components.environment
    robot_model = components.robot_model
    wbc_policy = components.wbc_policy
    data_exp_pub = runtime.data_exp_pub
    lower_body_policy_status_pub = runtime.lower_body_policy_status_pub
    joint_safety_status_pub = runtime.joint_safety_status_pub
    telemetry = runtime.telemetry
    dispatcher = runtime.dispatcher
    rate = runtime.rate
    upper_body_policy_subscriber = runtime.upper_body_policy_subscriber

    last_teleop_cmd = None
    try:
        while manager.ok():
            t_start = time.monotonic()
            with telemetry.timer("total_loop"):
                # Step simulator if in sync mode
                with telemetry.timer("step_simulator"):
                    if env.sim and config.sim_sync_mode:
                        env.step_simulator()

                # Measure observation time
                with telemetry.timer("observe"):
                    obs = env.observe()
                    wbc_policy.set_observation(obs)

                # Measure policy setup time
                with telemetry.timer("policy_setup"):
                    upper_body_cmd = upper_body_policy_subscriber.get_msg()

                    t_now = time.monotonic()

                    wbc_goal = {}
                    if upper_body_cmd:
                        wbc_goal = upper_body_cmd.copy()
                        last_teleop_cmd = upper_body_cmd.copy()
                        if config.ik_indicator:
                            env.set_ik_indicator(upper_body_cmd)
                    # Send goal to policy
                    if wbc_goal:
                        wbc_goal["interpolation_garbage_collection_time"] = (
                            t_now - 2 * (1 / config.control_frequency)
                        )
                        wbc_policy.set_goal(wbc_goal)

                # Measure policy action calculation time
                with telemetry.timer("policy_action"):
                    wbc_action = wbc_policy.get_action(time=t_now)

                # Measure action queue time
                with telemetry.timer("queue_action"):
                    env.queue_action(wbc_action)

                # Publish status information for InteractiveModeController
                with telemetry.timer("publish_status"):
                    # Get policy status - check if the lower body policy has use_policy_action enabled
                    policy_use_action = False
                    try:
                        # Access the lower body policy through the decoupled whole body policy
                        if hasattr(wbc_policy, "lower_body_policy"):
                            policy_use_action = getattr(
                                wbc_policy.lower_body_policy, "use_policy_action", False
                            )
                    except (AttributeError, TypeError):
                        policy_use_action = False

                    policy_status_msg = {
                        "use_policy_action": policy_use_action,
                        "timestamp": t_now,
                    }
                    lower_body_policy_status_pub.publish(policy_status_msg)

                    # Get joint safety status from G1Env (which already runs the safety monitor)
                    joint_safety_ok = env.get_joint_safety_status()

                    joint_safety_status_msg = {
                        "joint_safety_ok": joint_safety_ok,
                        "timestamp": t_now,
                    }
                    joint_safety_status_pub.publish(joint_safety_status_msg)

                # Start or Stop data collection
                if wbc_goal.get("toggle_data_collection", False):
                    dispatcher.handle_key("c")

                # Abort the current episode
                if wbc_goal.get("toggle_data_abort", False):
                    dispatcher.handle_key("x")

                if env.use_sim and wbc_goal.get("reset_env_and_policy", False):
                    print("Resetting sim environment and policy")
                    # Reset teleop policy & sim env
                    dispatcher.handle_key("k")

                    # Clear upper body commands
                    upper_body_policy_subscriber._msg = None
                    upper_body_cmd = {
                        "target_upper_body_pose": obs["q"][
                            robot_model.get_joint_group_indices("upper_body")
                        ],
                        "wrist_pose": DEFAULT_WRIST_POSE,
                        "base_height_command": DEFAULT_BASE_HEIGHT,
                        "navigate_cmd": DEFAULT_NAV_CMD,
                    }
                    last_teleop_cmd = upper_body_cmd.copy()

                    time.sleep(0.5)

                msg = deepcopy(obs)
                for key in obs.keys():
                    if key.endswith("_image"):
                        del msg[key]

                # exporting data
                if last_teleop_cmd:
                    msg.update(
                        {
                            "action": wbc_action["q"],
                            "action.eef": last_teleop_cmd.get(
                                "wrist_pose", DEFAULT_WRIST_POSE
                            ),
                            "base_height_command": last_teleop_cmd.get(
                                "base_height_command", DEFAULT_BASE_HEIGHT
                            ),
                            "navigate_command": last_teleop_cmd.get(
                                "navigate_cmd", DEFAULT_NAV_CMD
                            ),
                            "timestamps": {
                                "main_loop": time.time(),
                                "proprio": time.time(),
                            },
                        }
                    )
                data_exp_pub.publish(msg)
                end_time = time.monotonic()

            if env.sim and (
                not env.sim.sim_thread or not env.sim.sim_thread.is_alive()
            ):
                raise RuntimeError("Simulator thread is not alive")

            rate.sleep()

            # Log timing information every 100 iterations (roughly every 2 seconds at 50Hz)
            if config.verbose_timing:
                # When verbose timing is enabled, always show timing
                telemetry.log_timing_info(context="G1 Control Loop", threshold=0.0)
            elif (end_time - t_start) > (
                1 / config.control_frequency
            ) and not config.sim_sync_mode:
                # Only show timing when loop is slow and verbose_timing is disabled
                telemetry.log_timing_info(
                    context="G1 Control Loop Missed", threshold=0.001
                )

    except manager.exceptions() as e:
        print(f"Manager interrupted by user: {e}")
    finally:
        runtime.close()


if __name__ == "__main__":
    config = tyro.cli(ControlLoopConfig)
    main(config)
