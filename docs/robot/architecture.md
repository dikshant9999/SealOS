# Dum-Y × SealOS: Architectural Assessment

Status: assessment only. No robot code has been written and no SealOS file has been changed.
Date: 2026-10-05. Based on the SealOS working tree at commit `304a628` ("Phase 4.4, 4.8, 4.9 ...").

This document covers the spec's First Task (section 44):

- A. What SealOS actually is today
- B. Exactly where Dum-Y connects to it
- C. The proposed layering, from SealOS down to the ESP32
- D. A milestone roadmap, starting with the Stage 1 simulator

Conflicts between the spec and the existing code are collected in section E. Read section E before approving any code.

---

## A. Current architecture

### A.1 What exists and what doesn't

The spec (section 2) describes SealOS as already having voice, vision, automation and plugin components. **The code doesn't.** These folders exist but are empty:

| Folder | Contents |
|---|---|
| `voice/` | only a stale `__pycache__` |
| `vision/` | empty |
| `plugins/` | empty |
| `automation/` | empty |
| `speaker/`, `api/`, `ui/`, `desktop/`, `android/` | empty |
| `storage/` | only a stale `__pycache__` |
| `config/` | empty. Configuration actually lives in `core/config.py` plus `sealos.toml` |
| `docs/` | empty (this file is the first one) |

The README confirms this ("Folders such as `voice/`, `vision/` ... are reserved for future phases and contain no code yet"). Smaller differences from the spec's file list: the dependency file is `requirements.txt` (not `requirement.txt`), and `test_extractor.py` and `test_web_search.py` don't exist at the root. Only `test_memory.py` is there, and the real suite lives in `tests/`.

The code that does exist (about 8,000 lines of Python, including tests):

```
app.py                     terminal entry point (input() loop)
core/brain.py              Brain: orchestrates one user turn, returns ChatResult
core/router.py             regex intent detection (deterministic, no LLM)
core/tool_registry.py      Tool / ToolRegistry: validation, permissions, time limits, audit log
core/model_tools.py        ToolBox: the built-in tools; which ones the LLM may call
core/planner.py            plan → draft → self-check prompts for hard *questions* (not robotics)
core/prompt_builder.py     system prompt, memory and web context as untrusted data
core/config.py             validated Settings from env vars + sealos.toml
core/sandbox.py            isolated subprocess runner + path confinement
core/memory_*.py           extract / select / list / explain / forget memories
core/context_selector.py   recent-history window
core/reply_cleanup.py      strips sign-offs, invented "$", bold markers
core/logging_setup.py      rotating file log, errors only on console
llm/ollama_client.py       the only LLM boundary: generate(), generate_stream(tools=...), health check
memory/manager.py          versioned, atomic, crash-safe JSON storage per profile
commands/                  calculator, time tools, web search
tests/                     ~365 test functions (more with parametrize), plus conftest.py isolation
```

### A.2 Core execution path

```
app.main()
  load_settings() → configure_logging() → initialize_profile() → check_health()
  brain = Brain(confirm=ask_permission)
  loop: input("You: ") → print_reply() → brain.respond(message, on_text, on_status)

Brain.respond()            core/brain.py:497   (adds "things I noticed" note after a long break)
 └─ Brain._respond()       core/brain.py:507
     1. normalise_message
     2. intent = detect_intent(message)                         core/router.py:225
     3. deterministic tool intents → _run_tool → ToolBox.call(requested_by_user=True)
        (calculator, clock, timer, stopwatch). No LLM involved.
     4. load history
     5. remember / memory_* intents → answered from memory files only
     6. load + select memory; optional web search (explicit request only)
     7. build_prompt(memory, recent history, message, web_context)
     8. one of three generation paths:
          planned:  plan → draft (with tools) → self-check         (core/planner.py)
          tools:    _generate_with_tools: model may call ToolBox tools, ≤3 rounds × ≤5 calls
          plain:    _generate (streamed)
     9. clean_reply → _record_exchange (save history) → ChatResult
```

Three design principles are already baked into this path, and Dum-Y should inherit all of them:

1. **Deterministic first.** Anything that must not be fabricated (maths, time, memory changes) is handled by regex routing and real tools *before* the LLM is consulted.
2. **Truthful results.** `ChatResult` is a structured record of what actually happened. Memory follows a "never claim a save that didn't happen" rule (`memory_saved_check`, and the system prompt line at `core/prompt_builder.py:19`). This is exactly the "physical-world truth overrides LLM" requirement in spec section 22.
3. **Everything the model can trigger goes through `ToolRegistry`.** Arguments are schema-checked, each tool has a permission policy, and each run is audit-logged.

### A.3 LLM interface

`llm/ollama_client.py` is the only module that talks to a model:

- `generate(messages, model=, think=)` returns a full string. `generate_stream(..., tools=, tool_calls=)` yields text and collects native Ollama tool calls as `(name, arguments)` pairs.
- Errors are classified into `LLMUnavailableError`, `LLMTimeoutError`, `LLMModelMissingError` and `LLMResponseError`. Each one has a `user_message`.
- The model name is configuration (`model = "qwen3:8b"` by default, plus an optional `language_model` for Hindi/Hinglish). Nothing outside `ollama_client.py` and the `think` handling is Qwen-specific. **The architecture is already model-agnostic**, so Dum-Y can stay that way if robot capabilities are exposed as ordinary tool specs.
- There are guards against runaway generation (`_LoopGuard`, a token cap) and inline `<think>` stripping.
- A model that doesn't support tools is detected (`_tools_unsupported`), and SealOS falls back to answering without tools.

### A.4 Command routing

`core/router.py` is pure regex. `detect_intent()` checks, in order: exit, calculator, alarm, timer, stopwatch, date/time, memory commands, remember, web, and otherwise `llm`. The router has no settings and no state. The wake prefix it recognises is `seal` (`(?:hey |ok |okay )?seal[, ]+`). Hindi and Hinglish phrasing is supported for memory and maths.

`INTENT_TOOLS` (`core/brain.py:66`) maps a router intent to a registered tool plus an argument builder. This is the existing, clean way to bind a deterministic phrase to a tool.

### A.5 Tool and "plugin" architecture

There is no plugin loader. `ToolRegistry`/`ToolBox` is the de facto plugin system:

- `Tool(name, description, run, parameters, required, offered_to_model, risk, action, label, timeout_seconds, isolated)`
- `risk` is one of `read`, `change`, `external` or `sensitive`. It maps to a default policy of `allow` or `ask` (`core/tool_registry.py:61`), and the user can override that per tool with `tool_permissions`.
- `call(..., requested_by_user=True)` skips the `ask` prompt, because a direct command counts as consent.
- Argument checking (`_check_arguments`) covers type, enum, minimum/maximum and maxLength, and **drops undeclared keys**. This is a ready-made first validation gate for LLM-produced robot intents.
- `_run_with_time_limit` runs a tool in a daemon thread and **abandons** it on timeout (default 5 s). Isolated tools run in a killed subprocess instead.
- `run_for_model` turns every failure into an `"Error: ..."` string, so the model can never crash the brain.
- File tools are registered conditionally (`ToolBox._register_file_tools`). That is the pattern robot tools should copy.

### A.6 Memory architecture

- `memory/manager.py` stores `memory.json` as `{schema_version: 2, memory: {category: {key: value}}, provenance: {...}}`. Writes are atomic, damaged files are quarantined to `recovery/`, newer schema versions are refused, and the old version is backed up before an upgrade.
- Memory categories are fixed by the extractor: `personal`, `preferences`, `projects`, `people`, `facts`.
- Saving happens only on explicit request. Noticed facts wait in `suggestions.json` for a yes.
- `select_memory` is a keyword match. `build_prompt` puts memories in as data.

This is a *user-fact* store (keys and values about the person). It has no timestamps on observations, no confidence, no notion of place or object, and no expiry.

### A.7 Vision and voice

Neither exists. The system prompt is already written "for natural spoken delivery by a physical assistant", and the README roadmap plans a speaker device. So the code anticipates a physical form, but there is no audio or camera code to reuse.

### A.8 Testing architecture

- pytest. The root `conftest.py` gives **every test** a temporary profile, clears `SEALOS_*` variables, ignores the real `sealos.toml`, blocks the real Ollama client and DDGS web search, and runs a session guard that fails the run if real `data/users` changed.
- `live_ollama` tests are opt-in (`SEALOS_LIVE_OLLAMA=1`).
- Dependency injection is the main test technique: `Brain(generator=..., clock=..., timers=..., confirm=...)`.
- The last cached run (`.pytest_cache/v/cache/lastfailed`) records one failure, `test_calculator_rejects_code_and_resource_attacks[deeply nested parens]`. I couldn't re-run the suite from here because the packages can't be installed in this environment, so run `python -m pytest -q` locally to get a current baseline before robot work starts.

This style (injection, fakes, a guard that blocks real external services) maps directly onto the simulator-first approach. A `SimulatedRobot` is the robot equivalent of the injected `generator`.

---

## B. Integration points

Principle: `robot/` is a self-contained package that **never imports from `core/`**. SealOS imports `robot/`, never the other way round. Only the files below change, and each change is additive.

| Where | Change | Why there |
|---|---|---|
| `core/config.py` (`CONFIG_FILE_KEYS` line 23, `Settings` line 52) | Add two keys: `robot` (`off` / `sim` / `esp32`, default `off`) and `robot_config` (path to `robot.toml`). | `read_config_file` rejects unknown keys and nested tables (line 144), so a `[robot]` table in `sealos.toml` would fail at startup. Robot parameters therefore live in their own validated file (see E.4). |
| `core/router.py` `detect_intent` (line 225) | Add `robot_command(text)`. A bare "stop", "Dum-Y stop", "halt" or "emergency stop" must be checked **first**, before even `exit` and calculator. Other "Dum-Y, ..." commands are checked after the memory intents. Recognise the `dum-y` / `dummy` / `dumy` / `dum e` spellings that speech-to-text will produce. | Same deterministic-first pattern as timers and memory. A stop must never wait for an LLM. |
| `core/brain.py` `Brain.__init__` (line 119) | New injectable `robot=None` (a capability facade). When it's present, register the robot tools in the `ToolBox`. | Same pattern as `clock`, `timers` and `searcher`. Tests inject a simulator. |
| `core/brain.py` `_respond` (line 507) | A `robot_*` intent goes to `_robot_command()`, which calls the capability layer and words the reply **from the controller's outcome**, not from the LLM. The result is recorded with `_record_exchange`. | Mirrors `_memory_command`: the answer comes from ground truth. |
| `core/brain.py` `ChatResult` (line 86) | Add `robot_outcomes: tuple[...] = ()`, the confirmed result of each physical action. | Gives any interface (terminal, voice, app) the structured truth. |
| `core/tool_registry.py` (line 61) | Add risk level `"physical"` with default policy `ask`. Make the stop tool impossible to `block` (refuse it in `set_policies`). | Physical actions need their own risk class, and stop must never be disabled by a settings typo. |
| `core/model_tools.py` `ToolBox` | `_register_robot_tools(robot)`, mirroring `_register_file_tools`. Stage 1 offers the model only `robot_status` (risk `read`). Motion tools come later with `risk="physical"`. | One registry for everything. Argument schemas (enum, min/max) give the first rejection gate for malformed LLM output. |
| `core/prompt_builder.py` | Only when a robot is enabled: add a short, data-only robot state summary, and one rule: "You cannot move Dum-Y yourself. Never say a physical action happened unless the tool result says it completed." | Mirrors the existing "never say you saved" rule. Prompts are unchanged when the robot is `off`, so existing prompt tests still pass. |
| `app.py` `terminal_brain` (line 59), `KeyboardInterrupt` handler (line 116) | Build the robot from settings. On exit, Ctrl+C or any crash path, call `robot.stop()` in a `finally`. Print queued robot events (obstacle, low battery, disconnect) between turns, like `pending_note`. | Ctrl+C is the terminal user's natural panic button. Today it just prints "Goodbye". |
| `conftest.py` `isolated_sealos` (line 101) | Force `SEALOS_ROBOT=off` unless a test opts in, and block real robot transports (same pattern as `_BlockedDDGS`). | Tests must never open a socket to a real ESP32. |
| `memory/` | New world-memory store for object and place observations (`data/users/<id>/robot/world.json`), reusing the manager's versioned atomic JSON pattern. The user-fact `memory.json` stays as it is. | See E.6. Memory is a prior, not proof. |
| `vision/` (Stage 8+) | New package with a `Perception` interface: `detect(frame) -> [Detection(label, confidence, bbox, timestamp)]`. The robot planner depends on the interface, not on a model. | Vision is net-new. Keep it swappable. |
| `voice/` (Stage 11) | New package. Speech → text → `Brain.respond`. Add a local keyword spotter so "stop" works even when speech recognition or the LLM is slow. | Voice is net-new. Stop must not depend on the full pipeline. |
| `automation/`, `plugins/` | No change. Nothing exists to integrate with. Routines such as "patrol" can move to `automation/` once that exists. | Avoid inventing a plugin system. |
| `requirements.txt` | Stage 1: nothing. Stage 2: `websockets`. Stage 8: `opencv-python` plus a detector chosen later. | Keep v1 lean. |

### Files to create (Stage 1)

```
robot/__init__.py
robot/config.py          load + validate robot.toml → RobotConfig (frozen dataclass)
robot/actions.py         Action types (Move, Rotate, Stop, ArmMove, Gripper, Look, Home) + shape validation
robot/state.py           RobotState snapshot model (reported vs commanded, timestamps, staleness)
robot/interface.py       RobotInterface ABC (the contract SimulatedRobot and ESP32Robot both satisfy)
robot/simulator.py       SimulatedRobot (kinematics, timing, injectable faults)
robot/safety.py          SafetyPolicy: limits, state preconditions, authorisation tiers
robot/planner.py         capability → ActionPlan (ordered steps, stop on first failure)
robot/controller.py      RobotController: executes a plan step by step through safety, logs, returns outcomes
robot/action_log.py      append-only JSONL action log (data/logs/robot-actions.jsonl)
commands/robot_commands.py   capability layer: phrase parsing, Tool definitions, reply wording from outcomes
robot.example.toml       documented robot config (the real robot.toml is git-ignored like sealos.toml)
tests/test_robot_*.py    see roadmap
```

`protocol.py` and `connection.py` arrive in Stage 2. `navigation.py`, `arm.py`, `gripper.py`, `sensors.py` and `telemetry.py` arrive only in the stage that needs them, so there are no empty modules (spec section 31).

---

## C. Proposed architecture

```
 USER (text now, voice later)
   │
 ┌─▼──────────────────────────────────────────────────────────────┐
 │ SEALOS  (existing)                                              │
 │  router.detect_intent ── "Dum-Y, wave" ──┐   anything fuzzy ──► │
 │  Brain._respond                          │   LLM + ToolBox      │
 │                                          │   (tool call with    │
 │                                          │    schema-checked    │
 │                                          ▼    args)             │
 ├──────────────────────────────────────────────────────────────── │
 │ ROBOT CAPABILITY    commands/robot_commands.py                  │
 │  "wave", "move forward 30 cm", "status", "stop"                 │
 │  → CapabilityRequest(name, params, requested_by_user)           │
 │  ← ActionOutcome(s) → truthful reply text                       │
 └─┬───────────────────────────────────────────────────────────────┘
   │                      everything below: robot/ (no SealOS imports)
 ┌─▼───────────────┐
 │ ROBOT PLANNER   │  capability → ActionPlan[Action, Action, ...]
 │ robot/planner.py│  e.g. wave = [ArmMove(shoulder,90), ArmMove(wrist,30), ArmMove(wrist,-30), ..., Home]
 └─┬───────────────┘  stops on the first failed step; never "assumes" success
 ┌─▼───────────────┐
 │ SAFETY LAYER    │  per action, against current RobotState + RobotConfig:
 │ robot/safety.py │   • shape/units valid  • within joint/speed/distance/duration limits
 │                 │   • connected & state fresh  • not e-stopped  • no obstacle  • battery ok
 │                 │   • authorisation tier vs autonomy level (may need user confirm)
 └─┬───────────────┘  REJECTS (never silently clamps) with a reason code
 ┌─▼───────────────┐
 │ CONTROLLER      │  single command lock; sends one action, waits for ack + completion
 │ robot/controller│  with a deadline; on timeout/failure → stop(); updates RobotState;
 │                 │  writes the action log; returns ActionOutcome(confirmed | failed | unknown)
 └─┬───────────────┘
 ┌─▼───────────────────────────────────────────────┐
 │ TRANSPORT  = RobotInterface implementation       │
 │   SimulatedRobot          (Stage 1)              │
 │   ESP32Robot → protocol.py → connection.py (WS)  │ (Stage 2)
 └─┬───────────────────────────────────────────────┘
   │ Wi-Fi / WebSocket, JSON, heartbeats
 ┌─▼───────────────┐
 │ ESP32 FIRMWARE  │  re-checks limits independently; watchdog; heartbeat-loss → stop;
 │ firmware/       │  converts "move 30 cm" into PWM/encoder control; reports truth
 └─┬───────────────┘
 ┌─▼───────────────┐
 │ HARDWARE        │  physical E-STOP cuts actuator power directly, independent of
 │                 │  Windows, SealOS, Wi-Fi and ESP32 software
 └─────────────────┘
```

### C.1 Layer responsibilities and contracts

**Robot Capability (`commands/robot_commands.py`).** This is the only robot module that knows about SealOS. It turns phrases or tool calls into a `CapabilityRequest`. It owns the user-facing wording, and builds every reply from `ActionOutcome`s: "Done." / "I stopped after 12 cm: obstacle ahead." / "I can't confirm the gripper closed." It also exposes the capability list as `Tool`s. The LLM only ever sees capability names with bounded, enumerated parameters (spec section 20). It never sees PWM, pins or raw protocol fields.

**Planner (`robot/planner.py`).** This is a *task* planner, separate from `core/planner.py` (which plans *answers*; see E.3). It's deterministic Python, not an LLM. Each capability is a function that builds an `ActionPlan` from the request, the state and the config. The spec's Intent → Plan → Action split (section 35) maps to `CapabilityRequest` → `ActionPlan` → `Action`. In v1 the LLM is allowed to choose a capability, never to write a plan.

**Safety (`robot/safety.py`).** This is a pure function: `check(action, state, config, autonomy) -> Allowed | NeedsConfirmation(reason) | Rejected(code, reason)`. It has no I/O, so it's trivially unit-testable. Stop is always allowed. Rules:

| Rule | Source of limit |
|---|---|
| distance, angle and duration per command | `robot.toml [safety]` |
| speed cap (the controller picks speed, the LLM never does) | `robot.toml [safety]` |
| joint min/max per joint, plus a forbidden-pose list | `robot.toml [arm.joints.*]` |
| state freshness: last telemetry newer than N ms, else reject | `robot.toml [safety]` |
| e-stop latched, obstacle flag, battery below threshold, faults present | live `RobotState` |
| authorisation tier vs configured autonomy level | `robot.toml [autonomy]` |

**Authorisation tiers** (spec section 36), which reuse `Brain.confirm`, so the terminal already has a y/n prompt:

| Tier | Examples | Behaviour |
|---|---|---|
| 0 Always | `stop`, `status`, `observe` | Never blocked, never asks |
| 1 Direct command | wave, look, move ≤ 30 cm, rotate ≤ 90°, gripper open | Runs when the user asked directly. Asks if the LLM proposed it |
| 2 Confirm | long moves, arm moves while carrying, approach a person, pick up | Always asks, even on a direct command |
| 3 Forbidden in v1 | fast moves, anything near stairs, autonomous manipulation | Rejected |

Note that tier 2 deliberately does **not** follow the registry's "a direct command counts as consent" rule (see E.2).

**Controller (`robot/controller.py`).** It holds one lock, so only one physical action is in flight at a time. A stop bypasses the lock. For each action it runs safety, sends the action, waits for ack within `ack_timeout`, then waits for completion within the deadline the planner set. On timeout it sends `stop()` and reports `unknown` or `failed`, never `completed`. It updates `RobotState` from the robot's reports, not from what it commanded, and writes one action-log line per phase (requested, safety result, ack, completed or failed), following spec section 37.

**Transport (`RobotInterface`).** The interface is narrow and the same for every implementation:

```python
class RobotInterface(ABC):
    def connect(self) -> None
    def close(self) -> None
    def send(self, action: Action, *, command_id: str, deadline_s: float) -> CommandHandle
    def wait(self, handle: CommandHandle, timeout_s: float) -> CommandResult   # acked/completed/failed/timeout
    def stop(self) -> None              # best effort, idempotent, never raises
    def emergency_stop(self) -> None    # latches until reset_emergency_stop()
    def reset_emergency_stop(self) -> None
    def snapshot(self) -> RobotState    # last *reported* state with timestamps
```

`SimulatedRobot` implements this with a simulated clock and kinematics. It updates the pose after `distance / speed` seconds of simulated time, respects joint limits in its own "firmware" check, and supports injected faults: drop the ack, never complete, obstacle at distance X, battery sag, disconnect, gripper fails to close. `ESP32Robot` implements it over `protocol.py` and `connection.py`. The spec's `move()`/`rotate()`/`arm_move()` methods are thin helpers over `send()`, so all actions share one ack, timeout and logging path.

**ESP32 firmware.** It is a second, independent safety layer, not a trusted executor. It re-checks limits, stops on heartbeat loss, runs a hardware watchdog, and its stale-command check refuses anything older than its TTL. Full protocol design goes in `docs/robot/protocol.md` (Stage 2). Starting values, to be tuned on hardware:

```json
{"v":1,"type":"cmd","id":"c-000123","seq":123,"ts_ms":1728131000000,"ttl_ms":500,
 "action":"move","params":{"direction":"forward","distance_cm":30}}
{"v":1,"type":"ack","id":"c-000123","seq":123}
{"v":1,"type":"done","id":"c-000123","status":"completed","measured":{"distance_cm":29.4}}
{"v":1,"type":"done","id":"c-000123","status":"failed","error":"obstacle_detected","measured":{"distance_cm":12.1}}
{"v":1,"type":"hb","seq":4411,"estop":false,"battery_mv":7420,"faults":[]}
```

The `ts_ms`/`ttl_ms` pair needs the clocks agreed at connect time, or the ESP32 should use its own receive time. That decision belongs in `protocol.md`. Proposed heartbeat: 5 Hz each way, and the ESP32 stops motors after about 500 ms of silence. Duplicate `id`s are acked again but never executed twice.

### C.2 Robot state model

This refines the spec's section 21 example. The key change is that every value carries where it came from and how old it is, so "SealOS must know the robot's *actual* state" can be enforced:

```python
@dataclass(frozen=True)
class RobotState:
    connected: bool
    last_report_at: float | None          # monotonic seconds; None = never heard from robot
    emergency_stop: bool                  # latched
    obstacle: ObstacleReading | None      # distance_cm, sensor, at
    battery: BatteryReading | None        # voltage_mv, percent_estimate, at
    pose: Pose                            # x_cm, y_cm, heading_deg, source="odometry"|"dead_reckoning", uncertain: bool
    arm: dict[str, JointState]            # name → (commanded_deg, reported_deg, at)
    gripper: GripperState                 # commanded="open"|"closed", reported, grasp="yes"|"no"|"unknown"
    active_command: str | None
    faults: tuple[str, ...]
    autonomy_level: int                   # 0..4, from config; spec section 24
```

`grasp="unknown"` is a valid, common state, and the reply must then say "I can't confirm that I grabbed it" (spec section 33).

### C.3 Configuration

New file `robot.toml` (git-ignored), with `robot.example.toml` committed. It is TOML because SealOS already uses TOML and has no YAML dependency. The values below are placeholders until hardware is chosen:

```toml
[robot]
name = "Dum-Y"
backend = "sim"            # "sim" | "esp32"; sealos.toml's `robot` setting can override

[connection]               # Stage 2
host = "192.168.1.50"
port = 8765
heartbeat_hz = 5
ack_timeout_s = 0.5

[safety]
max_drive_speed_cm_s = 15
max_move_cm = 100
max_rotate_deg = 180
max_command_duration_s = 10
state_stale_after_s = 1.0
obstacle_stop_cm = 15
min_battery_percent = 20

[autonomy]
level = 1                  # 0 manual … 4 context-aware; v1 caps at 2

[arm.joints.base]          # Stage 6; values come from the real mechanics
min_deg = -90
max_deg = 90
home_deg = 0
```

### C.4 Memory integration (later stages)

There's a separate world-memory store of observations: `{object, place, observed_at, source: "vision"|"user", confidence}`. The planner reads it only as a hint for where to look first. Any physical interaction requires a fresh vision detection above the configured threshold (spec section 23). If the user says "remember the screwdriver is on the right of the workbench", that can keep going to `memory.json` as a fact, and the planner can read it as a low-confidence prior too.

---

## D. Implementation roadmap

Rule: each milestone ends with its tests green and the **full existing suite still green**. No physical hardware until M1.6 passes.

### Stage 1: Dum-Y Simulator (no hardware)

**M1.1 Config, actions and state**
- Objective: typed, validated building blocks with no behaviour.
- Files: `robot/__init__.py`, `robot/config.py`, `robot/actions.py`, `robot/state.py`, `robot.example.toml`, `.gitignore` (add `robot.toml`).
- Code: frozen dataclasses. `RobotConfig.load(path)` gives clear `ConfigurationError`-style messages for a missing or out-of-range limit. `Action.from_dict()` rejects unknown actions, unknown fields, wrong types, NaN/inf and missing units.
- Hardware: none.
- Tests: `tests/test_robot_config.py`, `tests/test_robot_actions.py` (malformed, extra keys, `left_motor_pwm` rejected, huge and negative values).
- Expected result: `Action.from_dict({"action":"move","direction":"forward","distance_cm":30})` works, and every malformed variant raises.
- Fails if: any malformed dict produces an Action, or a limit is hard-coded outside `robot.toml`.

**M1.2 Safety policy**
- Objective: a pure, exhaustive gate.
- Files: `robot/safety.py`.
- Code: `check(action, state, config, autonomy) -> Decision`, with a reason code per rejection (`joint_limit`, `distance_limit`, `estop_latched`, `stale_state`, `obstacle`, `battery_low`, `not_connected`, `tier_forbidden`, `needs_confirmation`).
- Hardware: none.
- Tests: `tests/test_robot_safety.py`. One test per rule, stop always allowed, boundary values (exactly at the limit, one over), stale-state rejection.
- Expected result: a table of action × state gives deterministic decisions.
- Fails if: anything is silently clamped, or a stop can be rejected.

**M1.3 Interface and simulator**
- Objective: something that behaves like a robot.
- Files: `robot/interface.py`, `robot/simulator.py`.
- Code: `SimulatedRobot` with an injectable clock (as `Brain` does with `SystemClock`), differential-drive pose update, joint and gripper state, and the fault-injection options listed in C.1.
- Hardware: none.
- Tests: `tests/test_robot_simulator.py`. Move 50 cm updates the pose, rotate 90° updates the heading, faults produce failure or timeout, e-stop latches, and duplicate command ids run once.
- Expected result: the spec's "move forward 50 cm → position += 50 cm".
- Fails if: the simulator reports success for an injected fault, or its state changes without a command.

**M1.4 Controller, planner and action log**
- Objective: the full chain from Planner to Simulator, with truthful outcomes.
- Files: `robot/controller.py`, `robot/planner.py`, `robot/action_log.py`.
- Code: plans for `move`, `rotate`, `stop`, `status`, `wave` (simulated arm), `arm_move`, `gripper_open`, `gripper_close` and `home`. Execution stops on the first failure. The controller issues `stop()` on timeout, and the action log is JSONL.
- Hardware: none.
- Tests: `tests/test_robot_controller.py` (ack timeout → stop + `unknown`; obstacle mid-plan → later steps never sent; concurrent command → refused or queued; stop during a move wins; log lines in the right order).
- Expected result: every path ends in `completed`, `failed(reason)` or `unknown`, and only `completed` comes from a robot-reported completion.
- Fails if: a plan continues after a failed step, or any outcome says `completed` without a report.

**M1.5 SealOS integration**
- Objective: typing "Dum-Y, move forward 30 cm" in `app.py` drives the simulator.
- Files: `commands/robot_commands.py` (new), and minimal additive edits to `core/config.py`, `core/router.py`, `core/brain.py`, `core/tool_registry.py` (risk `physical`), `core/model_tools.py`, `app.py` and `conftest.py`, as listed in section B.
- Code: robot intents in the router (stop first), `Brain(robot=...)`, `ChatResult.robot_outcomes`, replies worded from outcomes, `robot_status` as the only model-offered robot tool, and `stop()` on exit or Ctrl+C.
- Hardware: none.
- Tests: `tests/test_robot.py`, plus "robot off → every existing test unchanged" (run the whole suite). Also: "stop" beats every other intent; an LLM fake that claims "I moved" doesn't change `robot_outcomes`; a model tool call with a bad enum is rejected by `_check_arguments`; a terminal Ctrl+C calls stop.
- Expected result: a terminal demo against the simulator, with honest failure messages.
- Fails if: any existing test changes behaviour with `robot = "off"`, or the LLM can reach a motion tool in Stage 1.

**M1.6 Simulator integration suite**
- Objective: spec section 28's integration path, SealOS → Controller → simulated ESP32.
- Files: `tests/test_robot_integration.py`.
- Code: none beyond tests. A scripted conversation runs against the simulator with faults injected.
- Hardware: none.
- Tests: disconnect mid-move → stop + honest reply; low battery → move rejected; e-stop → everything rejected until reset; stale command; duplicate command; retry only for safe, idempotent actions (status, stop).
- Expected result: **gate to Stage 2.**
- Fails if: any scenario produces a success claim that the simulator didn't confirm.

### Stage 2: ESP32 communication, with an LED instead of motors

- Objective: the real transport, proven on harmless hardware.
- Files: `robot/protocol.py`, `robot/connection.py`, `robot/esp32.py` (`ESP32Robot`), `firmware/dumy_esp32/` (Arduino or PlatformIO sketch), `docs/robot/protocol.md`, and `websockets` added to `requirements.txt`.
- Hardware: an ESP32 dev board (exact board to be chosen and confirmed before any pin mapping), an LED and resistor, and a USB cable.
- Tests: `tests/test_robot_protocol.py` (encode/decode, versioning, seq gaps, duplicate ids, TTL expiry), `tests/test_robot_connection.py` against an in-process fake WebSocket server (heartbeat loss → state disconnected → commands rejected), then a manual hardware checklist.
- Expected result: "Dum-Y, light on" works, and pulling Wi-Fi power turns the LED off within the heartbeat timeout.
- Fails if: the LED stays on after disconnect, or a command older than its TTL executes.

### Stages 3 to 12

These are kept coarse on purpose. Each one is expanded into M-milestones with the same fields when the previous stage passes, because their details depend on hardware that isn't chosen yet.

| Stage | Objective | New/changed files | Hardware needed | Exit test |
|---|---|---|---|---|
| 3 Drive base | forward, back, rotate, stop on real wheels | firmware drive module, `robot.toml` drive params | 2 geared DC motors, driver (sized against the motors' **stall** current), caster, battery, fuse, master switch, **physical e-stop** | 30 cm commanded is within tolerance on a floor; e-stop cuts motor power with SealOS killed |
| 4 Sensors | encoders, distance, IMU, battery | `robot/sensors.py`, firmware sensor tasks | encoders, ToF/ultrasonic, IMU, voltage divider | obstacle stops a move; battery-low rejects moves; sensor dropout → safe mode |
| 5 Body | printed chassis around the chosen parts | `docs/robot/hardware.md`, `assembly.md`, CAD | printer, PLA/PETG | parts fit; electronics serviceable; cable strain relieved |
| 6 Arm (manual) | joints move by explicit command | `robot/arm.py`, joint config | servos sized by torque calculation, separate servo supply, bearings | every joint reaches its limits without stalling |
| 7 Arm safety | homing, limits, safe poses | `robot/safety.py` arm rules | limit switches | out-of-range commands rejected in Python **and** firmware |
| 8 Camera | detections with confidence | `vision/` package | USB webcam | detections logged with confidence; low-light behaviour known |
| 9 Vision ↔ robot | `find_object`, `look_at`, `track_object` | capabilities + planner | — | "find X" reports a location or "I can't see it" |
| 10 Manipulation | `pick_up`, `put_down` with grasp verification | planner, gripper sensing | gripper feedback (switch/current/FSR) | grasp reported only when sensed |
| 11 Voice | "Dum-Y, wave" spoken | `voice/` package, local stop keyword | laptop mic | spoken "stop" halts within the target latency, independent of the LLM |
| 12 Situational | suggestions, not actions | event channel, autonomy ≥ 3 rules | — | Dum-Y *asks* before any physical action it initiated |

---

## E. Conflicts with the existing architecture

These need your attention before code is written. None of them requires rewriting SealOS.

**E.1 Spec says voice, vision, plugins and automation exist. They don't.**
- Impact: there's nothing to reuse for Stages 8, 9 and 11. Those stages are new builds, and the estimate for them should grow accordingly. Stage 1 and 2 are unaffected.

**E.2 "A direct command counts as consent" vs physical-risk confirmation.**
- `ToolRegistry.call(requested_by_user=True)` skips `ask` (`core/tool_registry.py:216`). That's right for web search, but spec section 36 wants some physical actions confirmed even when commanded directly.
- Proposal: keep the registry rule unchanged for existing tools. Robot authorisation tiers live in `robot/safety.py` and call `Brain.confirm` themselves.
- Also, `tool_permissions` lets the user `block` any tool. Blocking `robot_stop` must be refused.

**E.3 Name clash: `core/planner.py` already exists.**
- It plans *answers* (plan → draft → self-check prompts). The robot task planner goes in `robot/planner.py` and is deterministic.
- The two must not be merged, and the LLM answer planner must never be used to produce physical plans.

**E.4 Config format.**
- The spec suggests YAML, but SealOS uses TOML and has no YAML dependency.
- `read_config_file` rejects unknown keys and nested tables, so robot settings can't simply be added to `sealos.toml`.
- Proposal: a separate validated `robot.toml`, plus two flat keys (`robot`, `robot_config`) in `sealos.toml`.

**E.5 Tool time limits abandon threads.**
- `_run_with_time_limit` gives up on a slow tool after 5 s (by default) and *leaves its thread running*. For a motor command, that would mean SealOS reports a timeout while the robot keeps moving.
- Robot tools must therefore never rely on the registry timeout. The controller enforces its own deadline and sends `stop()` on expiry. The robot `Tool.timeout_seconds` is set above the controller's maximum, so the registry timeout can't fire first.
- Robot tools must also never be `isolated=True`: the subprocess sandbox would lose the controller and connection state.

**E.6 Memory model doesn't fit object locations.**
- `memory.json` is user facts (category/key/value, fixed categories, no confidence or observation time).
- Object locations are observations that go stale. They need a separate store, which reuses the manager's atomic, versioned JSON helpers. Those helpers are currently private (`_save_json`, `_load_json`), so expose them, or add a small shared helper.

**E.7 SealOS is synchronous and turn-based.**
- `app.py` blocks on `input()`, and `Brain.respond()` blocks until the reply is done. So nothing can tell the user "obstacle detected" between turns, and nobody can type "stop" while a move is executing.
- v1 mitigation:
  - keep each action short and bounded
  - Ctrl+C calls `robot.stop()`
  - queued robot events are printed at the next prompt
  - the **physical e-stop** is the real stop
- Situational behaviour (Stage 12) and voice "stop" (Stage 11) will need an event channel and a background listener. That's a new capability, deferred deliberately.

**E.8 SealOS's own roadmap puts security before physical control.**
- The README roadmap says phase 7, "Reliability and security ... before Seal gets control of anything physical", and SealOS is currently around phases 3 and 4.
- Stage 1 (simulator) and Stage 2 (an LED) don't conflict with that. Stage 3 (motors) does, unless you decide that the robot's own safety layers plus the physical e-stop satisfy phase 7 for a local, single-user robot.
- That's your call. I'd decide it before Stage 3, not now.

**E.9 Two physical forms. Decided 2026-10-05: separate hardware, one SealOS.**
- The Seal device (the speaker and assistant hardware) and Dum-Y (the robot) are two separate bodies. Both are powered by the same SealOS brain running on the laptop.
- Consequences for this design:
  - **Seal** is the mind and voice. **Dum-Y** is a body that SealOS controls. The existing `seal` wake prefix is unchanged, and "Dum-Y, ..." addresses the robot.
  - Each device is a client of SealOS. Neither runs the LLM. Dum-Y connects through `robot/` (RobotInterface, then ESP32Robot over WebSocket). The Seal device will later connect as a voice/speaker interface over its own link.
  - Seal's speaker and microphones can carry the conversation for both. Dum-Y doesn't need its own audio hardware in v1, which fits spec section 14.
  - The two links share nothing at the hardware level. A failure of the Seal device must never leave Dum-Y moving, and Dum-Y's heartbeat and e-stop rules don't depend on the Seal device being online.
  - Later, a shared device layer (pairing, heartbeats, per-device permissions) could serve both. That's deferred until the Seal device actually exists, to avoid building it twice.

**E.10 Language.**
- SealOS supports Hindi and Hinglish throughout. Stage 1 robot commands will be English only.
- Hinglish robot phrases ("Dum-Y, aage chalo") are a small router addition once the English set is stable.

---

## Summary of what to do next

1. Run `python -m pytest -q` locally to get a current baseline. The last cached run had one calculator failure.
2. Decide E.8 (security phase vs motors). This can wait until before Stage 3.
3. Approve M1.1. It touches no existing file except `.gitignore`.
