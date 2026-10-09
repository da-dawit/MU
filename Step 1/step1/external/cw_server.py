"""A CausalWorld simulator as a worker process (OBS 5.84). Runs under CausalWorld's own Python 3.8 environment
(/tmp/cw38; CausalWorld 1.2 + pybullet 2.8.5 + numpy 1.23); the learner talks to it from Python 3.12 (step1/external/
cw_client.py). Protocol: pickled (command, argument) tuples on stdin, pickled replies on the ORIGINAL stdout; everything the
library prints is redirected to stderr so it cannot corrupt the stream. Arrays travel as plain lists (numpy 1.x and 2.x
cannot unpickle each other's arrays).

Commands:
  ("make", {"task": {...task_generator kwargs incl. task_generator_id}, "world": {...CausalWorld kwargs}})  -> "ok"
  ("reset", None)                       -> obs
  ("step", action list)                 -> (obs, reward, done, {"fractional_success", "success"})
  ("intervene", dict)                   -> (ok, obs)          do_intervention (lost on the next reset)
  ("start_state", dict)                 -> (ok, obs)          set_starting_state (kept across resets)
  ("space", "a" | "b")                  -> the task's intervention space as nested lists
  ("state", None)                       -> the current state variables (nested lists; the cube's true mass etc.)
  ("tips", None)                        -> the fingertip positions (9, metres)
  ("render", [w, h])                    -> (w, h, RGB bytes): a camera frame with the goal shown (for rollout videos)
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


def main():
    from causal_world.envs import CausalWorld
    from causal_world.task_generators import generate_task
    env = None
    protos = {}
    stdin = sys.stdin.buffer
    while True:
        try:
            cmd, arg = pickle.load(stdin)
        except EOFError:
            break
        try:
            if cmd == "make":
                task = generate_task(**arg.get("task", {"task_generator_id": "pushing"}))
                env = CausalWorld(task=task, **arg.get("world", {})); reply("ok")
            elif cmd == "reset":
                reply(tolist(env.reset()))
            elif cmd == "step":
                obs, r, done, info = env.step(np.asarray(arg, dtype=float))
                reply((tolist(obs), float(r), bool(done),
                       {"fractional_success": float(info["fractional_success"]), "success": bool(info["success"])}))
            elif cmd == "intervene":
                ok, obs = env.do_intervention(toarray(arg)); reply((bool(ok), tolist(obs)))
            elif cmd == "start_state":
                ok, obs = env.set_starting_state(toarray(arg)); reply((bool(ok), tolist(obs)))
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
                    reply(tolist(wrapped.reset()))
                else:                                      # the wrapper's logic, without the finger-link interventions
                    obs = env.reset()
                    for _ in range(6):
                        d = {k: v for k, v in (p.get_intervention(episode=1, timestep=0) or {}).items()
                             if not k.startswith("robot_finger")}
                        ok, obs = env.do_intervention(d)
                        if ok:
                            break
                    reply(tolist(obs))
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
