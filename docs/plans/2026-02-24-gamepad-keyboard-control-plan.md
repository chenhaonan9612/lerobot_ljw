# Gamepad/Keyboard Control for RobotClient — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add keyboard-triggered mode switching (inference/teleop/reset) and gamepad manual override to `RobotClient`.

**Architecture:** A state machine (`INFERENCE`/`TELEOP`) in the control loop, driven by pynput keyboard events. ← resets everything (client + server + robot home), ↑ enters gamepad teleop, ↓ exits teleop and resumes inference. Gamepad teleop reuses existing `GamepadTeleop` + processor pipeline.

**Tech Stack:** Python, pynput, gRPC/protobuf, existing `GamepadTeleop`/`PiperGamepadController`

---

### Task 1: Add `ResetPolicy` RPC to proto and regenerate

**Files:**
- Modify: `src/lerobot/transport/services.proto:38-46`
- Regenerate: `src/lerobot/transport/services_pb2.py`, `src/lerobot/transport/services_pb2_grpc.py`

**Step 1: Add ResetPolicy RPC to the AsyncInference service**

In `src/lerobot/transport/services.proto`, add `rpc ResetPolicy(Empty) returns (Empty);` inside the `AsyncInference` service block (after line 44):

```protobuf
service AsyncInference {
  rpc SendObservations(stream Observation) returns (Empty);
  rpc GetActions(Empty) returns (Actions);
  rpc SendPolicyInstructions(PolicySetup) returns (Empty);
  rpc UpdateInstruction(InstructionUpdate) returns (Empty);
  rpc ResetPolicy(Empty) returns (Empty);
  rpc Ready(Empty) returns (Empty);
}
```

**Step 2: Regenerate protobuf files**

Run from project root:
```bash
python -m grpc_tools.protoc -I src --python_out=src --grpc_python_out=src src/lerobot/transport/services.proto
```

**Step 3: Verify generated files contain ResetPolicy**

```bash
grep -n "ResetPolicy" src/lerobot/transport/services_pb2_grpc.py
```
Expected: Multiple hits showing the new RPC method stubs.

**Step 4: Commit**

```bash
git add src/lerobot/transport/services.proto src/lerobot/transport/services_pb2.py src/lerobot/transport/services_pb2_grpc.py
git commit -m "feat(proto): add ResetPolicy RPC to AsyncInference service"
```

---

### Task 2: Implement `ResetPolicy` in PolicyServer

**Files:**
- Modify: `src/lerobot/async_inference/policy_server.py:104` (after `_reset_server`)

**Step 1: Add ResetPolicy method to PolicyServer**

Add after the existing `_reset_server` method (around line 119, after the `Ready` method):

```python
def ResetPolicy(self, request, context):  # noqa: N802
    """Reset policy state for a new inference episode.
    Called by the client when the user triggers a full reset (← key)."""
    client_id = context.peer()
    self.logger.info(f"ResetPolicy requested by {client_id}")
    self._reset_server()
    self.shutdown_event.clear()
    self.last_processed_obs = None
    return services_pb2.Empty()
```

**Step 2: Commit**

```bash
git add src/lerobot/async_inference/policy_server.py
git commit -m "feat(policy_server): implement ResetPolicy RPC handler"
```

---

### Task 3: Add teleop config fields to `RobotClientConfig`

**Files:**
- Modify: `src/lerobot/async_inference/configs.py:120-180`

**Step 1: Add new fields to RobotClientConfig**

Add these fields to the `RobotClientConfig` dataclass (before `debug_visualize_queue_size`):

```python
# Teleop configuration (optional, None = no teleop support)
teleop: "GamepadTeleopConfig | None" = field(
    default=None,
    metadata={"help": "Gamepad teleop config. If set, enables ↑/↓ keyboard teleop mode switching."},
)

# Home position for reset (joint angles in radians, None = use robot default)
home_position: list[float] | None = field(
    default=None,
    metadata={"help": "Joint positions for robot homing on reset. None uses robot default init position."},
)
```

No import needed — `GamepadTeleopConfig` is referenced as a string annotation for lazy evaluation. draccus will resolve it at runtime since the config is already imported in `robot_client.py`.

**Step 2: Commit**

```bash
git add src/lerobot/async_inference/configs.py
git commit -m "feat(configs): add teleop and home_position fields to RobotClientConfig"
```

---

### Task 4: Add Mode enum, keyboard listener, and events to RobotClient

**Files:**
- Modify: `src/lerobot/async_inference/robot_client.py`

**Step 1: Add imports and Mode enum**

At the top of `robot_client.py`, add to the existing imports:

```python
from enum import Enum
```

Before the `RobotClient` class definition, add:

```python
class Mode(Enum):
    INFERENCE = "inference"
    TELEOP = "teleop"
```

**Step 2: Add keyboard listener initialization**

Add a module-level function (before the `RobotClient` class):

```python
def _init_keyboard_events():
    """Initialize keyboard listener for RobotClient mode switching.
    Returns (listener, events) tuple. listener is None in headless environments."""
    events = {
        "reset_inference": False,
        "enter_teleop": False,
        "exit_teleop": False,
    }

    try:
        from pynput import keyboard
    except Exception:
        logging.warning("pynput not available. Keyboard controls disabled.")
        return None, events

    def on_press(key):
        try:
            if key == keyboard.Key.left:
                logging.info("← pressed: reset inference")
                events["reset_inference"] = True
            elif key == keyboard.Key.up:
                logging.info("↑ pressed: enter teleop")
                events["enter_teleop"] = True
            elif key == keyboard.Key.down:
                logging.info("↓ pressed: exit teleop")
                events["exit_teleop"] = True
        except Exception as e:
            logging.error(f"Error handling key press: {e}")

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    return listener, events
```

**Step 3: Add new attributes to `__init__`**

At the end of `RobotClient.__init__` (after `self.must_go.set()`), add:

```python
# Mode state machine
self.mode = Mode.INFERENCE

# Keyboard events
self.keyboard_listener, self.events = _init_keyboard_events()

# Teleop (set via set_teleop())
self.teleop = None
self.teleop_action_processor = None
```

**Step 4: Add `set_teleop` method**

Add to `RobotClient` class (after `__init__`):

```python
def set_teleop(self, teleop, teleop_action_processor=None):
    """Configure gamepad teleop for manual override mode.

    Args:
        teleop: Connected GamepadTeleop instance.
        teleop_action_processor: Optional processor pipeline (delta → absolute).
    """
    self.teleop = teleop
    self.teleop_action_processor = teleop_action_processor
    self.logger.info("Teleop configured for manual override")
```

**Step 5: Update `stop()` to clean up listener**

In the `stop()` method, add before `self.channel.close()`:

```python
if self.keyboard_listener is not None:
    self.keyboard_listener.stop()
    self.logger.debug("Keyboard listener stopped")
```

**Step 6: Commit**

```bash
git add src/lerobot/async_inference/robot_client.py
git commit -m "feat(robot_client): add Mode enum, keyboard listener, and teleop setup"
```

---

### Task 5: Add `reset()` and `_clear_state_for_resume()` methods

**Files:**
- Modify: `src/lerobot/async_inference/robot_client.py`

**Step 1: Add `reset()` method**

Add to `RobotClient` class (after `set_teleop`):

```python
def reset(self):
    """Full reset: clear queue, reset counters, notify server, robot go home."""
    self.logger.info("Performing full reset...")

    # 1. Clear action queue
    with self.action_queue_lock:
        self.action_queue = Queue()

    # 2. Reset counters
    with self.latest_action_lock:
        self.latest_action = -1
    self.action_chunk_size = -1
    self._last_sent_action = None

    # 3. Reset must_go event
    self.must_go.set()

    # 4. Notify policy server to reset
    try:
        self.stub.ResetPolicy(services_pb2.Empty())
        self.logger.info("Policy server reset successfully")
    except grpc.RpcError as e:
        self.logger.error(f"Failed to reset policy server: {e}")

    # 5. Robot go home
    self._go_home()

    # 6. Ensure mode is INFERENCE
    self.mode = Mode.INFERENCE
    self.logger.info("Reset complete, ready for new inference")

def _go_home(self):
    """Move robot to home position."""
    home_pos = self.config.home_position
    if home_pos is not None:
        # Use configured home position
        action_dict = {
            key: home_pos[i] for i, key in enumerate(self.robot.action_features)
        }
        self.robot.send_action(action_dict)
        self.logger.info("Robot moving to configured home position")
    elif hasattr(self.robot, 'bus') and hasattr(self.robot.bus, 'init_joint_position'):
        # Use robot's default init position (PiperMotorsBus)
        init_pos = self.robot.bus.init_joint_position
        motor_names = list(self.robot.bus.motors.keys())
        goal = {motor_names[i]: pos for i, pos in enumerate(init_pos) if i < len(motor_names)}
        self.robot.bus.sync_write("Goal_Position", goal)
        self.logger.info("Robot moving to default init position")
    else:
        self.logger.warning("No home position configured and robot has no default init position")
```

**Step 2: Add `_clear_state_for_resume()` method**

Add after `reset()`:

```python
def _clear_state_for_resume(self):
    """Clear action/obs state for resuming inference from current pose."""
    with self.action_queue_lock:
        self.action_queue = Queue()

    with self.latest_action_lock:
        self.latest_action = -1
    self._last_sent_action = None

    # Reset server state too so it starts fresh inference
    try:
        self.stub.ResetPolicy(services_pb2.Empty())
    except grpc.RpcError as e:
        self.logger.error(f"Failed to reset policy server on resume: {e}")

    self.must_go.set()
    self.logger.info("State cleared, ready to resume inference from current pose")
```

**Step 3: Commit**

```bash
git add src/lerobot/async_inference/robot_client.py
git commit -m "feat(robot_client): add reset() and _clear_state_for_resume() methods"
```

---

### Task 6: Add `_teleop_step()` method

**Files:**
- Modify: `src/lerobot/async_inference/robot_client.py`

**Step 1: Add `_teleop_step()` method**

Add to `RobotClient` class (after `_clear_state_for_resume`):

```python
def _teleop_step(self):
    """Execute one step of gamepad teleop control."""
    if self.teleop is None:
        self.logger.warning("Teleop not configured, cannot execute teleop step")
        return

    try:
        # Get delta action from gamepad
        action = self.teleop.get_action()

        # Process through teleop action processor if available
        if self.teleop_action_processor is not None:
            obs = self.robot.get_observation()
            action = self.teleop_action_processor((action, obs))

        # Send action to robot
        self.robot.send_action(action)
    except Exception as e:
        self.logger.error(f"Error in teleop step: {e}")
```

**Step 2: Commit**

```bash
git add src/lerobot/async_inference/robot_client.py
git commit -m "feat(robot_client): add _teleop_step() for gamepad manual control"
```

---

### Task 7: Modify `control_loop()` with mode switching

**Files:**
- Modify: `src/lerobot/async_inference/robot_client.py:474-497`

**Step 1: Replace the while loop body in `control_loop()`**

Replace the `while self.running:` block (lines 483-495) with:

```python
while self.running:
    control_loop_start = time.perf_counter()

    # --- Event handling ---
    # ← key: full reset
    if self.events.get("reset_inference"):
        self.events["reset_inference"] = False
        self.reset()
        continue

    # ↑ key: enter teleop mode
    if self.events.get("enter_teleop"):
        self.events["enter_teleop"] = False
        if self.teleop is not None:
            self.mode = Mode.TELEOP
            self.logger.info("Entering teleop mode (↑)")
        else:
            self.logger.warning("Teleop not configured, ignoring ↑ key")

    # ↓ key: exit teleop, resume inference
    if self.events.get("exit_teleop"):
        self.events["exit_teleop"] = False
        self._clear_state_for_resume()
        self.mode = Mode.INFERENCE
        self.logger.info("Exiting teleop, resuming inference (↓)")

    # --- Mode execution ---
    if self.mode == Mode.TELEOP:
        self._teleop_step()
    elif self.mode == Mode.INFERENCE:
        """Control loop: (1) Performing actions, when available"""
        if self.actions_available():
            _performed_action = self.control_loop_action(verbose)

        """Control loop: (2) Streaming observations to the remote policy server"""
        if self._ready_to_send_observation():
            _captured_observation = self.control_loop_observation(task, verbose)

    self.logger.debug(f"Control loop (ms): {(time.perf_counter() - control_loop_start) * 1000:.2f}")
    # Dynamically adjust sleep time to maintain the desired control frequency
    time.sleep(max(0, self.config.environment_dt - (time.perf_counter() - control_loop_start)))
```

**Step 2: Commit**

```bash
git add src/lerobot/async_inference/robot_client.py
git commit -m "feat(robot_client): integrate mode switching into control_loop()"
```

---

### Task 8: Update entry functions

**Files:**
- Modify: `src/lerobot/async_inference/robot_client.py:499-564`

**Step 1: Update `async_client_with_dynamic_instruction`**

The existing function already has keyboard input via `input()`. Add teleop setup before starting threads. Replace the function (lines 499-530):

```python
@draccus.wrap()
def async_client_with_dynamic_instruction(cfg: RobotClientConfig):
    """Client with dynamic instruction updates and optional gamepad teleop.
    Keyboard controls: ← reset, ↑ enter teleop, ↓ exit teleop."""
    if cfg.robot.type not in SUPPORTED_ROBOTS:
        raise ValueError(f"Robot {cfg.robot.type} not yet supported!")

    client = RobotClient(cfg)

    # Setup teleop if configured
    if cfg.teleop is not None:
        from lerobot.teleoperators.gamepad.teleop_gamepad import GamepadTeleop
        teleop = GamepadTeleop(cfg.teleop)
        teleop.connect()
        client.set_teleop(teleop)

    if client.start():
        action_receiver_thread = threading.Thread(target=client.receive_actions, daemon=True)
        control_loop_thread = threading.Thread(target=client.control_loop, args=(cfg.task,), daemon=True)

        action_receiver_thread.start()
        control_loop_thread.start()

        try:
            while True:
                instruction = input("\nEnter instruction (or 'exit' to quit): ").strip()
                if instruction.lower() == 'exit':
                    break

                client.update_instruction(instruction)
                input("Press Enter when task is done to input next instruction...")

        finally:
            client.stop()
            action_receiver_thread.join()
            control_loop_thread.join()
            if cfg.debug_visualize_queue_size:
                visualize_action_queue_size(client.action_queue_size)
```

**Step 2: Update `async_client` similarly**

Replace the function (lines 532-559):

```python
@draccus.wrap()
def async_client(cfg: RobotClientConfig):
    logging.info(pformat(asdict(cfg)))

    if cfg.robot.type not in SUPPORTED_ROBOTS:
        raise ValueError(f"Robot {cfg.robot.type} not yet supported!")

    client = RobotClient(cfg)

    # Setup teleop if configured
    if cfg.teleop is not None:
        from lerobot.teleoperators.gamepad.teleop_gamepad import GamepadTeleop
        teleop = GamepadTeleop(cfg.teleop)
        teleop.connect()
        client.set_teleop(teleop)

    if client.start():
        client.logger.info("Starting action receiver thread...")

        # Create and start action receiver thread
        action_receiver_thread = threading.Thread(target=client.receive_actions, daemon=True)

        # Start action receiver thread
        action_receiver_thread.start()

        try:
            # The main thread runs the control loop
            client.control_loop(task=cfg.task)

        finally:
            client.stop()
            action_receiver_thread.join()
            if cfg.debug_visualize_queue_size:
                visualize_action_queue_size(client.action_queue_size)
            client.logger.info("Client stopped")
```

**Step 3: Commit**

```bash
git add src/lerobot/async_inference/robot_client.py
git commit -m "feat(robot_client): update entry functions with teleop setup"
```

---

### Task 9: Add tests for new functionality

**Files:**
- Modify: `tests/async_inference/test_robot_client.py`

**Step 1: Add test for `reset()` method**

Append to `tests/async_inference/test_robot_client.py`:

```python
def test_reset_clears_queue_and_counters(robot_client):
    """Verify reset() clears the action queue and resets all counters."""
    from lerobot.async_inference.helpers import TimedAction

    # Fill queue with some actions
    dummy_actions = _make_actions(start_ts=time.time(), start_t=0, count=5)
    for act in dummy_actions:
        robot_client.action_queue.put(act)

    # Set some state
    robot_client.latest_action = 10
    robot_client.action_chunk_size = 20
    robot_client._last_sent_action = torch.zeros(3)

    # Mock the gRPC stub to avoid real network calls
    class MockStub:
        def ResetPolicy(self, request):
            pass
    robot_client.stub = MockStub()

    robot_client.reset()

    assert robot_client.action_queue.empty()
    assert robot_client.latest_action == -1
    assert robot_client.action_chunk_size == -1
    assert robot_client._last_sent_action is None
    assert robot_client.must_go.is_set()


def test_clear_state_for_resume(robot_client):
    """Verify _clear_state_for_resume() clears queue but doesn't go home."""
    dummy_actions = _make_actions(start_ts=time.time(), start_t=0, count=5)
    for act in dummy_actions:
        robot_client.action_queue.put(act)

    robot_client.latest_action = 10
    robot_client._last_sent_action = torch.zeros(3)

    class MockStub:
        def ResetPolicy(self, request):
            pass
    robot_client.stub = MockStub()

    robot_client._clear_state_for_resume()

    assert robot_client.action_queue.empty()
    assert robot_client.latest_action == -1
    assert robot_client._last_sent_action is None
    assert robot_client.must_go.is_set()


def test_mode_starts_as_inference(robot_client):
    """Verify RobotClient starts in INFERENCE mode."""
    from lerobot.async_inference.robot_client import Mode
    assert robot_client.mode == Mode.INFERENCE
```

**Step 2: Run tests**

```bash
cd /home/ljw/projects/lerobotpiper
python -m pytest tests/async_inference/test_robot_client.py -v
```

Expected: All tests pass (existing + new).

**Step 3: Commit**

```bash
git add tests/async_inference/test_robot_client.py
git commit -m "test(robot_client): add tests for reset, clear_state_for_resume, and mode"
```

---

### Task 10: Final integration verification

**Step 1: Run full test suite for async_inference**

```bash
cd /home/ljw/projects/lerobotpiper
python -m pytest tests/async_inference/ -v
```

Expected: All tests pass.

**Step 2: Verify imports work**

```bash
cd /home/ljw/projects/lerobotpiper
python -c "from lerobot.async_inference.robot_client import RobotClient, Mode; print('OK')"
```

Expected: `OK`

**Step 3: Final commit if any fixups needed**

```bash
git add -A
git commit -m "chore: final fixups for gamepad/keyboard control integration"
```
