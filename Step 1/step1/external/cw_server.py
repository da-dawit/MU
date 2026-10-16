"""A CausalWorld simulator as a worker process (OBS 5.84). Runs under CausalWorld's own Python 3.8 environment
(/tmp/cw38; CausalWorld 1.2 + pybullet 2.8.5 + numpy 1.23); the learner talks to it from Python 3.12 (step1/external/
cw_client.py). Protocol: pickled (command, argument) tuples on stdin, pickled replies on the ORIGINAL stdout; everything the
library prints is redirected to stderr so it cannot corrupt the stream. Arrays travel as plain lists (numpy 1.x and 2.x
cannot unpickle each other's arrays).

Commands:
  ("make", {"task": {...task_generator kwargs incl. task_generator_id}, "world": {...CausalWorld kwargs}})  -> "ok"
  ("reset", None)                       -> obs
  ("step", action list)                 -> (obs, reward, done, {"fractional_success", "success"})
  ("step_sense", action list)           -> the same plus the body's own senses (ADR-E53): {"torques": 9 applied joint
                                           torques, "tip_force": per fingertip total contact normal force (N), "tip_force_cube":
                                           the part from the cube}
  ("intervene", dict)                   -> (ok, obs)          do_intervention (lost on the next reset)
  ("start_state", dict)                 -> (ok, obs)          set_starting_state (kept across resets)
  ("rest", None)                        -> obs: the robot at its rest pose, where the four benchmark tasks start (towers,
                                           general and creative_stacked_blocks start it raised, its fingers straight up,
                                           where the fingertips' inverse kinematics is singular: OBS 5.151)
  ("physics", dict)                     -> (ok, obs): masses and frictions set on the stage directly. They change no
                                           geometry, so CausalWorld's stage-feasibility check (which refuses every change
                                           while drop-placed blocks touch: general, creative_stacked_blocks) is not run
  ("new_goal", seed)                    -> [ok, obs]: env.sample_new_goal() under numpy seed `seed`, applied (do_intervention)
  ("describe", None)                    -> [robot observation keys, stage observation keys]: the flat observation's
                                           layout, robot first, then each object's fields (cw_objects.layout; ADR-E54)
  ("space", "a" | "b")                  -> the task's intervention space as nested lists
  ("state", None)                       -> the current state variables (nested lists; the cube's true mass etc.)
  ("tips", None)                        -> the fingertip positions (9, metres)
  ("render", [w, h])                    -> (w, h, RGB bytes): a camera frame with the goal shown (for rollout videos)
  ("scripted", "reset" | "act" | None)  -> CausalWorld's own scripted grasp program (GraspingPolicy): "reset" starts it,
                                           "act" -> (fingertip targets, its phase) for the latest observation
  ("protocol", {"bench", "name", "seed"}) -> obs: reset under one of the benchmark's own evaluation protocols
                                           (benchmarks.<BENCH>_BENCHMARK, ProtocolWrapper), numpy seeded for pairing
  ("close", None)                       -> "bye" and exit
"""
import os, sys, pickle

PROTO = os.fdopen(os.dup(1), "wb")                 # the protocol channel = the original stdout
os.dup2(2, 1)                                      # anything else written to fd 1 (C or Python) goes to stderr
sys.stdout = sys.stderr

import numpy as np                                 # noqa: E402


def tolist(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, dict):
        return {k: tolist(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tolist(v) for v in x]
    return x


def toarray(x):
    if isinstance(x, dict):
        return {k: toarray(v) for k, v in x.items()}
    if isinstance(x, list):
        return np.asarray(x, dtype=float)
    return x


def reply(obj):
    pickle.dump(obj, PROTO, protocol=4); PROTO.flush()


def _effort_meter(robot):
    """CausalWorld drives the joints in torque-control mode, where pybullet reports zero applied torque; so the server
    wraps the robot's own send_torque_commands and accumulates the squared torques it actually sends (after its safety
    check), over the control step's sub-steps (OBS 5.117)."""
    if getattr(robot, "_mu_meter", None) is None:
        acc = {"sq": np.zeros(9), "n": 0}
        orig = robot.send_torque_commands

        def metered(desired_torque_commands):
            tc = orig(desired_torque_commands=desired_torque_commands)
            acc["sq"] += np.asarray(tc, dtype=float) ** 2; acc["n"] += 1
            return tc
        robot.send_torque_commands = metered; robot._mu_meter = acc
    return robot._mu_meter


def sense(env):
    """The body's own senses after a step: each joint's RMS torque over the step's sub-steps, and per fingertip the
    summed contact normal force, all of it and the part from the cube (any body that is not the robot, floor or stage).
    A finger's contacts are reported on its last collision link (the tip frame's parent), so both count."""
    import pybullet
    from causal_world.configs.world_constants import WorldConstants
    robot = env.get_robot()
    acc = _effort_meter(robot)
    tq = np.sqrt(acc["sq"] / max(acc["n"], 1)); acc["sq"][:] = 0; acc["n"] = 0
    cid = robot._pybullet_client_w_o_goal_id
    if cid is None:
        cid = robot._pybullet_client_full_id
    links = {}
    for f, t in enumerate(robot._finger_tip_ids):
        links[t] = f; links[t - 1] = f
    total, cube = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    other = (WorldConstants.ROBOT_ID, WorldConstants.FLOOR_ID, WorldConstants.STAGE_ID)
    for c in pybullet.getContactPoints(bodyA=WorldConstants.ROBOT_ID, physicsClientId=cid):
        if c[3] in links:
            f = links[c[3]]; total[f] += float(c[9])
            if c[2] not in other:
                cube[f] += float(c[9])
    return {"torques": tolist(tq), "tip_force": total, "tip_force_cube": cube}


def main():
    from causal_world.envs import CausalWorld
    from causal_world.task_generators import generate_task
    env = None
    protos = {}
    scripted = None; last_obs = None
    stdin = sys.stdin.buffer
    while True:
        try:
            cmd, arg = pickle.load(stdin)
        except EOFError:
            break
        try:
            if cmd == "make":
                task = generate_task(**arg.get("task", {"task_generator_id": "pushing"}))
                env = CausalWorld(task=task, **arg.get("world", {})); _effort_meter(env.get_robot()); reply("ok")
            elif cmd == "reset":
                last_obs = env.reset(); reply(tolist(last_obs))
            elif cmd == "step":
                obs, r, done, info = env.step(np.asarray(arg, dtype=float)); last_obs = obs
                reply((tolist(obs), float(r), bool(done),
                       {"fractional_success": float(info["fractional_success"]), "success": bool(info["success"])}))
            elif cmd == "step_sense":                     # MU's interoception and touch (ADR-E53): read after the step
                obs, r, done, info = env.step(np.asarray(arg, dtype=float)); last_obs = obs
                reply((tolist(obs), float(r), bool(done),
                       {"fractional_success": float(info["fractional_success"]), "success": bool(info["success"])},
                       sense(env)))
            elif cmd == "intervene":
                ok, obs = env.do_intervention(toarray(arg)); last_obs = obs; reply((bool(ok), tolist(obs)))
            elif cmd == "start_state":
                ok, obs = env.set_starting_state(toarray(arg)); reply((bool(ok), tolist(obs)))
            elif cmd == "rest":
                rob = env.get_robot()
                rob.reset_state(joint_positions=rob.get_rest_pose()[0], joint_velocities=np.zeros(9))
                last_obs = env._task.filter_structured_observations(); reply(tolist(last_obs))
            elif cmd == "physics":
                try:
                    env._task._stage.apply_interventions(toarray(arg)); ok = True
                except Exception:
                    ok = False
                last_obs = env._task.filter_structured_observations(); reply((ok, tolist(last_obs)))
            elif cmd == "new_goal":                       # a new goal from the task's own sampler (ADR-E54; for tasks
                ok, obs = False, None                        # with no benchmark protocols), seeded for pairing; a goal
                for k in range(5):                           # it cannot place (towers) returns no observation: draw
                    np.random.seed(int(arg) + 7919 * k)      # again, up to five times, then keep the reset world
                    ok, obs = env.do_intervention(env.sample_new_goal())
                    if ok and obs is not None:
                        break
                if obs is None:
                    obs = env.reset()
                reply([bool(ok), tolist(obs)])
            elif cmd == "describe":                       # the task's own observation keys (ADR-E54): which objects,
                reply([list(task._task_robot_observation_keys),   # movable, fixed or goal (step1/external/cw_objects.py)
                       list(task._task_stage_observation_keys)])
            elif cmd == "space":
                reply(tolist(env.get_intervention_space_a() if arg == "a" else env.get_intervention_space_b()))
            elif cmd == "state":
                reply(tolist(env.get_current_state_variables()))
            elif cmd == "tips":
                reply(tolist(env.get_robot().get_latest_full_state()["end_effector_positions"]))
            elif cmd == "render":                         # an RGB frame with the goal silhouette (software renderer)
                import pybullet
                w, h = arg if arg else (320, 240)
                view = pybullet.computeViewMatrixFromYawPitchRoll(cameraTargetPosition=[0, 0, 0.05], distance=0.55,
                                                                  yaw=0, pitch=-55, roll=0, upAxisIndex=2)
                proj = pybullet.computeProjectionMatrixFOV(fov=45, aspect=w / h, nearVal=0.05, farVal=3.0)
                px = pybullet.getCameraImage(width=w, height=h, viewMatrix=view, projectionMatrix=proj,
                                             renderer=pybullet.ER_TINY_RENDERER,
                                             physicsClientId=env._pybullet_client_full_id)[2]
                rgb = np.asarray(px, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
                reply((w, h, rgb.tobytes()))
            elif cmd == "protocol":                       # CausalWorld's own evaluation protocol: reset + its intervention
                import gym
                if not hasattr(gym, "GoalEnv"):            # gym 0.26 dropped GoalEnv; causal_world.wrappers imports it
                    gym.GoalEnv = gym.Env
                from causal_world.benchmark import benchmarks
                from causal_world.wrappers.protocol_wrapper import ProtocolWrapper
                name = arg["name"]                         # "<P>d": protocol <P> with the robot's own default body
                keep_body = name.endswith("d"); base = name[:-1] if keep_body else name
                key = (arg["bench"], base)
                if key not in protos:
                    bench = getattr(benchmarks, arg["bench"].upper() + "_BENCHMARK")
                    p = [q for q in bench["evaluation_protocols"] if q.get_name() == base][0]
                    protos[key] = (p, ProtocolWrapper(env, p))
                p, wrapped = protos[key]
                p.init_protocol(env=env, tracker=env.get_tracker(), fraction=1)   # sets this protocol's space
                np.random.seed(arg["seed"])                # the protocol samples with numpy's global generator
                if not keep_body:
                    last_obs = wrapped.reset(); reply(tolist(last_obs))
                else:                                      # the wrapper's logic, without the finger-link interventions
                    obs = env.reset()
                    for _ in range(6):
                        d = {k: v for k, v in (p.get_intervention(episode=1, timestep=0) or {}).items()
                             if not k.startswith("robot_finger")}
                        ok, obs = env.do_intervention(d)
                        if ok:
                            break
                    last_obs = obs; reply(tolist(obs))
            elif cmd == "scripted":                        # CausalWorld's own scripted grasp program (GraspingPolicy),
                from causal_world.actors.grasping_policy import GraspingPolicy   # used as an innate reflex (OBS 5.105)
                from causal_world.utils.env_utils import scale, unscale
                if arg == "reset":                         # its phase speeds are per call, tuned for 83.3 Hz control:
                    scripted = GraspingPolicy(tool_blocks_order=[0])          # scale them to this control rate
                    k = 0.012 / env.dt
                    scripted._phase_velocities = [v / k for v in scripted._phase_velocities]; reply("ok")
                elif arg == "act" and scripted is not None and last_obs is not None:
                    a = scripted.act(scale(np.asarray(last_obs, dtype=float), env.observation_space))
                    reply((tolist(unscale(np.asarray(a, dtype=float), env.action_space)), int(scripted._phase)))
                else:
                    reply(None)
            elif cmd == "close":
                reply("bye"); break
            else:
                reply(("error", "unknown command %r" % (cmd,)))
        except Exception as e:                     # report, keep serving
            reply(("error", "%s: %s" % (type(e).__name__, e)))
    if env is not None:
        env.close()


if __name__ == "__main__":
    main()
