import pytest
import tyro

from decoupled_wbc.control.main.teleop.configs.configs import ControlLoopConfig


def test_sim_config_serializes_resolved_environment_and_domain():
    config = ControlLoopConfig(interface="sim", domain_id=42)
    payload = config.to_dict()
    assert payload["env_type"] == "sim"
    assert payload["interface"] == "lo"
    assert payload["domain_id"] == 42
    assert config.load_wbc_yaml()["DOMAIN_ID"] == 42


def test_tyro_smoke_flags_are_exact():
    help_text = tyro.extras.get_parser(ControlLoopConfig).format_help()
    for flag in (
        "--enable-waist",
        "--with-hands",
        "--domain-id",
        "--no-enable-onscreen",
        "--no-enable-offscreen",
    ):
        assert flag in help_text


def test_service_is_created_only_after_model_policy_and_attestation():
    from types import SimpleNamespace

    from decoupled_wbc.control.main.teleop.run_g1_control_loop import (
        _build_attested_components,
    )

    events = []
    robot_model = object()
    policy = object()
    service = object()
    factories = SimpleNamespace(
        robot_model=lambda **kwargs: events.append("robot_model") or robot_model,
        environment=lambda **kwargs: SimpleNamespace(sim=False),
        policy=lambda *args, **kwargs: events.append("wbc_policy") or policy,
        model_contract_payload=lambda config, model: (
            events.append("model_contract")
            or {
                "model_contract": {"schema": "decoupled_wbc.g1-model-contract.v1"},
                "model_contract_sha256": "d" * 64,
            }
        ),
        service_server=lambda backend, topic, payload: (
            events.append("service_server") or service
        ),
    )
    components = _build_attested_components(
        ControlLoopConfig(interface="sim", enable_waist=True, domain_id=42),
        backend=object(),
        factories=factories,
    )
    assert events == [
        "robot_model",
        "wbc_policy",
        "model_contract",
        "service_server",
    ]
    assert events.index("robot_model") < events.index("wbc_policy")
    assert events.index("wbc_policy") < events.index("model_contract")
    assert events.index("model_contract") < events.index("service_server")
    assert components.robot_model is robot_model
    assert components.wbc_policy is policy
    assert components.robot_config_server is service
    assert set(components.service_payload) >= {
        "model_contract",
        "model_contract_sha256",
    }


def test_attested_construction_rolls_back_every_created_resource():
    from types import SimpleNamespace

    from decoupled_wbc.control.main.teleop.run_g1_control_loop import (
        _build_attested_components,
    )

    cases = (
        ("policy", ["environment.close"]),
        ("model_contract", ["policy.close", "environment.close"]),
        ("service", ["policy.close", "environment.close"]),
    )
    for failure, expected_tail in cases:
        events = []
        environment = SimpleNamespace(
            sim=True,
            start_simulator=lambda: events.append("simulator.start"),
            close=lambda: events.append("environment.close"),
        )
        policy = SimpleNamespace(close=lambda: events.append("policy.close"))

        def make_policy(*_args, **_kwargs):
            events.append("policy")
            if failure == "policy":
                raise RuntimeError("policy failed")
            return policy

        def make_contract(_config, _model):
            events.append("model_contract")
            if failure == "model_contract":
                raise RuntimeError("attestation failed")
            return {
                "model_contract": {},
                "model_contract_sha256": "d" * 64,
            }

        def make_service(_backend, _topic, _payload):
            events.append("service")
            raise RuntimeError("service failed")

        factories = SimpleNamespace(
            robot_model=lambda **_kwargs: object(),
            environment=lambda **_kwargs: environment,
            policy=make_policy,
            model_contract_payload=make_contract,
            service_server=make_service,
        )
        with pytest.raises(RuntimeError, match="failed"):
            _build_attested_components(
                ControlLoopConfig(interface="sim", enable_waist=True, domain_id=42),
                backend=object(),
                factories=factories,
            )
        assert events[-len(expected_tail) :] == expected_tail


def make_runtime_factories(failure=None):
    from types import SimpleNamespace

    events = []

    def start_simulator():
        events.append("simulator.start")
        raise RuntimeError("simulator start failed")

    environment = SimpleNamespace(
        sim=failure == "simulator_start",
        start_simulator=start_simulator,
        close=lambda: events.append("environment.close"),
    )
    policy = SimpleNamespace(close=lambda: events.append("policy.close"))
    service = SimpleNamespace(close=lambda: events.append("service.close"))
    manager = SimpleNamespace(shutdown=lambda: events.append("manager.shutdown"))

    def create_rate(_frequency):
        events.append("rate")
        if failure == "rate":
            raise RuntimeError("rate failed")
        return SimpleNamespace()

    manager.create_rate = create_rate

    def robot_model(**_kwargs):
        events.append("robot_model")
        if failure == "robot_model":
            raise RuntimeError("robot model failed")
        return object()

    def environment_factory(**_kwargs):
        events.append("environment")
        if failure == "environment":
            raise RuntimeError("environment failed")
        return environment

    def policy_factory(*_args, **_kwargs):
        events.append("policy")
        if failure == "policy":
            raise RuntimeError("policy failed")
        return policy

    def model_contract_payload(_config, _model):
        events.append("model_contract")
        if failure == "model_contract":
            raise RuntimeError("model contract failed")
        return {"model_contract": {}, "model_contract_sha256": "d" * 64}

    def service_server(_backend, _topic, _payload):
        events.append("service")
        if failure == "service":
            raise RuntimeError("service failed")
        return service

    publisher_count = [0]

    def close_endpoint(name):
        events.append(f"{name}.close")
        if failure == f"{name}_close":
            raise RuntimeError(f"{name} close failed")

    def publisher(_backend, topic):
        publisher_count[0] += 1
        number = publisher_count[0]
        events.append(f"publisher_{number}:{topic}")
        if failure == f"publisher_{number}":
            raise RuntimeError(f"publisher {number} failed")
        return SimpleNamespace(close=lambda: close_endpoint(f"publisher_{number}"))

    class Dispatcher:
        def register(self, _listener):
            events.append("dispatcher.register")
            if failure == "dispatcher_register":
                raise RuntimeError("dispatcher register failed")

        def start(self):
            events.append("dispatcher.start")
            if failure == "dispatcher_start":
                raise RuntimeError("dispatcher start failed")

        def stop(self):
            events.append("dispatcher.stop")

    def subscriber(_backend, _topic, **_kwargs):
        events.append("subscriber")
        if failure == "subscriber":
            raise RuntimeError("subscriber failed")
        return SimpleNamespace(close=lambda: close_endpoint("subscriber"))

    def make_simple(stage):
        events.append(stage)
        if failure == stage:
            raise RuntimeError(f"{stage} failed")
        return SimpleNamespace()

    def dispatcher_factory(_kind):
        events.append("dispatcher")
        if failure == "dispatcher":
            raise RuntimeError("dispatcher failed")
        return Dispatcher()

    factories = SimpleNamespace(
        loop_manager=lambda _backend, **_kwargs: events.append("manager") or manager,
        robot_model=robot_model,
        environment=environment_factory,
        policy=policy_factory,
        model_contract_payload=model_contract_payload,
        service_server=service_server,
        publisher=publisher,
        telemetry=lambda **_kwargs: make_simple("telemetry"),
        keyboard_listener=lambda: make_simple("keyboard_listener"),
        keyboard_estop=lambda: make_simple("keyboard_estop"),
        dispatcher=dispatcher_factory,
        subscriber=subscriber,
    )
    return factories, events


def owned_zmq_runtime_config():
    return ControlLoopConfig(
        interface="sim",
        enable_waist=True,
        domain_id=42,
        messaging_backend="zmq",
        keyboard_dispatcher_type="raw",
    )


@pytest.mark.parametrize(
    "failure,expected_cleanup",
    [
        ("robot_model", ["manager.shutdown"]),
        ("environment", ["manager.shutdown"]),
        ("simulator_start", ["environment.close", "manager.shutdown"]),
        ("policy", ["environment.close", "manager.shutdown"]),
        (
            "model_contract",
            ["policy.close", "environment.close", "manager.shutdown"],
        ),
        (
            "service",
            ["policy.close", "environment.close", "manager.shutdown"],
        ),
        (
            "publisher_1",
            [
                "service.close",
                "policy.close",
                "environment.close",
                "manager.shutdown",
            ],
        ),
        (
            "publisher_2",
            [
                "publisher_1.close",
                "service.close",
                "policy.close",
                "environment.close",
                "manager.shutdown",
            ],
        ),
        (
            "publisher_3",
            [
                "publisher_2.close",
                "publisher_1.close",
                "service.close",
                "policy.close",
                "environment.close",
                "manager.shutdown",
            ],
        ),
        (
            "telemetry",
            [
                "publisher_3.close",
                "publisher_2.close",
                "publisher_1.close",
                "service.close",
                "policy.close",
                "environment.close",
                "manager.shutdown",
            ],
        ),
        (
            "keyboard_listener",
            [
                "publisher_3.close",
                "publisher_2.close",
                "publisher_1.close",
                "service.close",
                "policy.close",
                "environment.close",
                "manager.shutdown",
            ],
        ),
        (
            "keyboard_estop",
            [
                "publisher_3.close",
                "publisher_2.close",
                "publisher_1.close",
                "service.close",
                "policy.close",
                "environment.close",
                "manager.shutdown",
            ],
        ),
        (
            "dispatcher",
            [
                "publisher_3.close",
                "publisher_2.close",
                "publisher_1.close",
                "service.close",
                "policy.close",
                "environment.close",
                "manager.shutdown",
            ],
        ),
        (
            "dispatcher_register",
            [
                "dispatcher.stop",
                "publisher_3.close",
                "publisher_2.close",
                "publisher_1.close",
                "service.close",
                "policy.close",
                "environment.close",
                "manager.shutdown",
            ],
        ),
        (
            "dispatcher_start",
            [
                "dispatcher.stop",
                "publisher_3.close",
                "publisher_2.close",
                "publisher_1.close",
                "service.close",
                "policy.close",
                "environment.close",
                "manager.shutdown",
            ],
        ),
        (
            "rate",
            [
                "dispatcher.stop",
                "publisher_3.close",
                "publisher_2.close",
                "publisher_1.close",
                "service.close",
                "policy.close",
                "environment.close",
                "manager.shutdown",
            ],
        ),
        (
            "subscriber",
            [
                "dispatcher.stop",
                "publisher_3.close",
                "publisher_2.close",
                "publisher_1.close",
                "service.close",
                "policy.close",
                "environment.close",
                "manager.shutdown",
            ],
        ),
    ],
)
def test_every_complete_startup_failure_rolls_back_all_owned_resources(
    failure, expected_cleanup
):
    from decoupled_wbc.control.main.teleop.run_g1_control_loop import (
        _build_owned_runtime,
    )

    factories, events = make_runtime_factories(failure)
    with pytest.raises(RuntimeError, match="failed"):
        _build_owned_runtime(owned_zmq_runtime_config(), factories=factories)
    assert events[-len(expected_cleanup) :] == expected_cleanup
    assert events.count("manager.shutdown") == 1


def test_successful_runtime_cleanup_is_reverse_order_complete_and_idempotent():
    from decoupled_wbc.control.main.teleop.run_g1_control_loop import (
        _build_owned_runtime,
    )

    factories, events = make_runtime_factories()
    runtime = _build_owned_runtime(
        owned_zmq_runtime_config(),
        factories=factories,
    )
    runtime.close()
    first_close_events = list(events)
    runtime.close()
    assert events == first_close_events
    assert events[-9:] == [
        "subscriber.close",
        "dispatcher.stop",
        "publisher_3.close",
        "publisher_2.close",
        "publisher_1.close",
        "service.close",
        "policy.close",
        "environment.close",
        "manager.shutdown",
    ]


def test_runtime_cleanup_failure_cannot_skip_later_owned_resources():
    from decoupled_wbc.control.main.teleop.run_g1_control_loop import (
        _build_owned_runtime,
    )

    factories, events = make_runtime_factories()
    runtime = _build_owned_runtime(
        owned_zmq_runtime_config(),
        factories=factories,
    )

    def fail_service_close():
        events.append("service.close.failed")
        raise RuntimeError("service close failed")

    runtime.components.robot_config_server.close = fail_service_close
    with pytest.raises(RuntimeError, match="service close failed"):
        runtime.close()
    assert events[-9:] == [
        "subscriber.close",
        "dispatcher.stop",
        "publisher_3.close",
        "publisher_2.close",
        "publisher_1.close",
        "service.close.failed",
        "policy.close",
        "environment.close",
        "manager.shutdown",
    ]


@pytest.mark.parametrize("failure", ["subscriber_close", "publisher_2_close"])
def test_zmq_endpoint_close_failure_cannot_skip_remaining_endpoints(failure):
    from decoupled_wbc.control.main.teleop.run_g1_control_loop import (
        _build_owned_runtime,
    )

    factories, events = make_runtime_factories(failure)
    runtime = _build_owned_runtime(
        owned_zmq_runtime_config(),
        factories=factories,
    )
    with pytest.raises(RuntimeError, match="close failed"):
        runtime.close()
    assert events[-9:] == [
        "subscriber.close",
        "dispatcher.stop",
        "publisher_3.close",
        "publisher_2.close",
        "publisher_1.close",
        "service.close",
        "policy.close",
        "environment.close",
        "manager.shutdown",
    ]
