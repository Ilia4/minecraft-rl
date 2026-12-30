"""V8.1 training - optimized version of v8.train with identical semantics.

Differences from v8.train:
- Per-stage timing (env.step, reset, observations, platform features,
  inference, CPU/GPU transfer, GAE, PPO update, stats) with CUDA sync awareness.
- Observations/platform features are prepared only for agents that need a new
  action; track() still runs for every agent every tick to keep anchors exact.
- Running statistics instead of growing per-tick lists (lower memory).
- Platform transition statistics (informational, never affects rewards).
- Full checkpoints (weights, optimizer, iteration, stats, RNG) and --resume.
- Automatic unique output directories for new experiments.
- Visualization can be toggled while training via a toggle file.
"""
import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from minecraft_rl import MinecraftPopulationEnv
from training.actions.environment_v71 import sample_actions, evaluate_actions, decode_actions
from .model import transfer
from .vision import Geometry, Vision


def arguments():
    parser = argparse.ArgumentParser()
    for name, default in dict(port=8765, rollout=256, epochs=4, minibatch=512, max_steps=1000,
                              iterations=1, rollouts_per_map=4, seed=42, eval_every=10, slots=4, max_span=16).items():
        parser.add_argument("--"+name.replace("_","-"), type=int, default=default)
    for name, default in dict(lr=.0001, gamma=.995, gae_lambda=.95, target_kl=.03,
                              goal=100., fall=-5., tick=-.02, timeout=-10., progress=0.,
                              radius=16., band=.5, jitter=15., rehearsal=.2).items():
        parser.add_argument("--"+name.replace("_","-"), type=float, default=default)
    parser.add_argument("--mode", choices=["generated","custom"], required=True)
    parser.add_argument("--difficulty", default="mixed", choices=["easy","medium","hard","mixed"])
    parser.add_argument("--platforms", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--init", default="models/v73_stages/stage_03_best.pth")
    parser.add_argument("--spawns", type=Path)
    parser.add_argument("--validation-spawns", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--evaluate-only",action="store_true")
    viz = parser.add_mutually_exclusive_group()
    viz.add_argument("--visualize", dest="visualize", action="store_true", default=None,
                     help="Show all 50 agents in Minecraft (default)")
    viz.add_argument("--no-visualize", dest="visualize", action="store_false",
                     help="Run without in-game visualization")
    parser.add_argument("--resume", action="store_true",
                        help="Resume weights, optimizer, iteration, stats and RNG from the output directory")
    args = parser.parse_args()
    if args.visualize is None:
        args.visualize = True
    if args.radius <= 0 or args.band < 0 or args.max_span <= 0:
        parser.error("Invalid geometry options")
    if args.seed < 0 or min(args.rollouts_per_map,args.rollout,args.epochs,args.minibatch,args.max_steps,args.iterations,args.slots) < 1:
        parser.error("Positive counts required")
    if args.mode=="custom" and not args.full and not args.spawns and not args.evaluate_only:
        parser.error("Use --spawns or --full for custom")
    return args


def unique_output(path: Path) -> Path:
    """Create a fresh unique directory; never reuse or delete an existing one."""
    if not path.exists():
        path.mkdir(parents=True)
        return path
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for n in range(1000):
        candidate = path.with_name(f"{path.name}-{stamp}" + (f"-{n}" if n else ""))
        if not candidate.exists():
            candidate.mkdir(parents=True)
            return candidate
    raise RuntimeError("Too many existing experiment directories")


def curriculum(env, ids, starts, phase, args, held_out=False):
    if args.mode != "custom":
        return
    if held_out and args.validation_spawns:
        env.set_spawns({agent: starts[k % len(starts)] for k,agent in enumerate(ids)})
        return
    if args.full or held_out:
        env.clear_spawn()
        return
    batch = {}
    for agent in ids:
        if random.random() < .1 + .85 * phase:
            continue
        first = max(0,len(starts)-3-int(phase*len(starts)))
        point = random.choice(starts if random.random()<args.rehearsal else starts[first:])
        batch[agent] = dict(point, yaw=point["yaw"]+random.uniform(-args.jitter,args.jitter))
    env.clear_spawn(agent_ids=ids)
    if batch:
        env.set_spawns(batch)


def gae(episodes, bootstrap, gamma, lam):
    samples = []
    for path, tail in zip(episodes,bootstrap):
        advantage = 0.
        for state,action,logp,value,reward,n,done,horizon in reversed(path):
            discount = gamma**n
            delta = reward + (0 if done else discount*tail) - value
            advantage = delta + (0 if done else (gamma*lam)**n*advantage)
            samples.append((state,action,logp,advantage,value+advantage,horizon))
            tail=value
    return samples


def memory_mb():
    """Resident memory of this process in MiB (psutil when available)."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1048576
    except ImportError:
        return -1.0


class Transitions:
    """Informational platform transition statistics; never touches rewards.

    Watches the platform group each active agent stands on and counts
    transitions between groups. Also tracks the specific tower question:
    agents starting at spawn (-6.5, -47, 69.5) landing on the platform
    near (-3.5, -47, 72.5).
    """

    def __init__(self, geometry=None, spawn_point=(-6.5, -47, 69.5), target_point=(-3.5, -47, 72.5),
                 radius=1.5):
        self.geometry = geometry
        self.spawn_point = np.asarray(spawn_point, dtype=float)
        self.target_point = np.asarray(target_point, dtype=float)
        self.radius = radius
        self.last = {}            # agent index -> platform index
        self.origin = {}          # agent index -> episode_origin tuple
        self.counts = Counter()   # (from, to) -> count, platform indices
        self.total = 0
        self.start_matches = Counter()  # episode origin near spawn -> episodes
        self.landed_on_target = 0
        self.target_group = self._group_of(self.target_point) if geometry is not None else -1

    def set_geometry(self, geometry):
        """Attach (or replace) the course geometry, e.g. after map generation."""
        self.geometry = geometry
        self.target_group = self._group_of(self.target_point) if geometry is not None else -1

    def _group_of(self, point):
        """Platform group index of the surface under a standing position."""
        x, y, z = np.floor(point).astype(int)
        for dy in (0, -1):
            for dx in (0, -1, 1):
                for dz in (0, -1, 1):
                    index = self.geometry.surfaces.get((x+dx, y+dy, z+dz), -1)
                    if index >= 0:
                        return index
        return -1

    def near_spawn(self, origin):
        if origin is None:
            return False
        return float(np.linalg.norm(np.asarray(origin, dtype=float) - self.spawn_point)) <= self.radius

    def note_origin(self, agent, origin):
        self.origin[agent] = tuple(origin)
        if self.near_spawn(origin):
            self.start_matches[str(tuple(origin))] += 1

    def note(self, agent, info):
        """Call once per active agent per tick with the current info."""
        if self.geometry is None:
            return
        platform = self.geometry.platform(info)
        self.note_origin(agent, info.get("episode_origin"))
        previous = self.last.get(agent)
        self.last[agent] = platform
        if previous is not None and platform >= 0 and platform != previous:
            self.counts[(previous, platform)] += 1
            self.total += 1
            if platform == self.target_group and self.near_spawn(self.origin.get(agent)):
                self.landed_on_target += 1

    def forget(self, agent):
        self.last.pop(agent, None)

    def summary(self):
        top = sorted(self.counts.items(), key=lambda kv: kv[1], reverse=True)[:10]
        return {
            "transitions_total": self.total,
            "transitions_top": [[f"{a}->{b}", c] for (a, b), c in top],
            "spawn_origin_episodes": dict(self.start_matches),
            "spawn_to_target_landings": self.landed_on_target,
            "target_group": self.target_group,
        }


def collect(env, net, geometry, starts, phase, args, evaluate=False, optimizer=None,
            timings=None, transitions=None, output=None):
    """Identical semantics to v8.train.collect, with stage timings and less copying."""
    sync = args.device.startswith("cuda") and torch.cuda.is_available()
    timings = timings if timings is not None else {}

    def stage(name):
        return _Stage(timings, name, sync)

    count = env.num_agents
    t_reset = time.perf_counter()
    curriculum(env, env.agent_ids, starts, phase, args, evaluate)
    obs, infos = env.reset()
    timings["env_reset_and_spawns"] = timings.get("env_reset_and_spawns", 0.0) + time.perf_counter() - t_reset
    active = np.ones(count, bool)
    remain = np.zeros(count, int)
    moves = np.zeros((count, 12), np.int64)
    command = np.zeros((count, 12), np.int64)
    paths = [[] for _ in range(count)]
    visited = [set() for _ in range(count)]
    returns = np.zeros(count)
    stats = Counter()
    by_spawn = {}
    # Running height statistics instead of a growing list (memory).
    height_sum = 0.0
    height_max = -np.inf
    height_count = 0
    times = []
    started = time.perf_counter()
    total = args.max_steps if evaluate else args.rollout * args.rollouts_per_map
    updates = []
    viz_toggle = output / "toggle_visualize" if output is not None else None
    last_step_speed = 0.

    for tick in range(total):
        if tick % 64 == 0:
            elapsed = time.perf_counter() - started
            speed = stats["physical_ticks"] / max(elapsed, 0.001)
            last_step_speed = speed
            extra = ""
            if transitions is not None:
                extra = f" | Transitions: {transitions.total} | Spawn->target landings: {transitions.landed_on_target}"
            print(
                f"Tick {tick}/{total} | "
                f"Episodes: {stats['episodes']} | "
                f"Wins: {stats['goal']} | "
                f"Falls: {stats['fall']} | "
                f"Speed: {speed:.0f} steps/s (mean) | "
                f"RAM: {memory_mb():.0f} MiB" + extra,
                flush=True
            )
        if viz_toggle is not None and tick % 64 == 0 and viz_toggle.exists():
            # Toggle visualization without stopping training.
            try:
                env.view(enabled=not getattr(env, "_v81_viz", args.visualize))
                env._v81_viz = not getattr(env, "_v81_viz", args.visualize)
                viz_toggle.unlink(missing_ok=True)
                print(f"Visualization toggled: {env._v81_viz}", flush=True)
            except Exception as error:
                print(f"Visualization toggle failed: {error}", flush=True)
        ready = np.flatnonzero(active & (remain == 0))
        if len(ready):
            with stage("prepare_observations"):
                state = geometry.prepare(obs, infos, ready)
            with stage("inference"):
                with torch.no_grad():
                    logits, values = net(torch.as_tensor(state, device=args.device))
                    horizon = args.rollout - tick % args.rollout
                    if not evaluate and horizon < 4:
                        logits[:, 15+horizon:] = -torch.inf
                    if evaluate:
                        chosen = torch.stack([group.argmax(-1) for group in logits.split([3, 3, 2, 2, 5, 4], -1)], -1)
                        logp = torch.zeros_like(values)
                    else:
                        chosen, logp, _ = sample_actions(logits)
                    moves[ready], remain[ready] = decode_actions(chosen)
            with stage("cpu_gpu_transfer"):
                chosen_np = chosen.cpu().numpy()
                logp_list = logp.tolist()
                values_list = values.tolist()
                for k, i in enumerate(ready):
                    paths[i].append([state[k], chosen_np[k], logp_list[k], values_list[k], 0., 0, False, horizon])
        command[:] = moves
        command[:, 9:11] = 0
        command[ready, 9:11] = moves[ready, 9:11]
        t_step = time.perf_counter()
        obs, _, terminated, truncated, infos = env.step(command)
        timings["env_step"] = timings.get("env_step", 0.0) + time.perf_counter() - t_step
        ended = []
        active_now = np.flatnonzero(active)
        with stage("stats_processing"):
            for i in active_now:
                info = infos[i]
                remain[i] -= 1
                stats["physical_ticks"] += 1
                y = info["world_position"][1]
                height_sum += y
                height_count += 1
                if y > height_max:
                    height_max = y
                p = geometry.track(info)
                if p >= 0:
                    visited[i].add(p)
                if transitions is not None:
                    transitions.note(int(i), info)
                done = bool(terminated[i] or truncated[i])
                event = info["reason"]
                reward = args.tick
                if event == "goal":
                    reward += args.goal
                elif event in ("death", "fall"):
                    reward += args.fall
                elif event == "step_limit":
                    reward += args.timeout
                if args.progress:
                    # Single-use registered milestones, no reward for arbitrary floor visits.
                    reward += args.progress * len(info["new_checkpoints"])
                returns[i] += reward
                row = paths[i][-1]
                row[4] += args.gamma ** row[5] * reward
                row[5] += 1
                row[6] = done
                if done:
                    stats["episodes"] += 1
                    stats[event] += 1
                    stats["total_reward"] += returns[i]
                    stats["visited"] += len(visited[i])
                    key = str(info["episode_origin"])
                    record = by_spawn.setdefault(key, dict(episodes=0, wins=0))
                    record["episodes"] += 1
                    record["wins"] += int(event == "goal")
                    if event == "goal":
                        times.append(info["episode_ticks"] / 20)
                    ended.append(i)
                    active[i] = False
        if evaluate and not active.any():
            break
        if ended and not evaluate and tick + 1 < total:
            t_reset = time.perf_counter()
            ids = [env.agent_ids[i] for i in ended]
            curriculum(env, ids, starts, phase, args)
            obs, infos = env.reset(agent_ids=ids)
            timings["env_reset_and_spawns"] = timings.get("env_reset_and_spawns", 0.0) + time.perf_counter() - t_reset
            for i in ended:
                active[i] = True
                remain[i] = 0
                returns[i] = 0
                visited[i].clear()
                if transitions is not None:
                    transitions.forget(i)
        if not evaluate and (tick + 1) % args.rollout == 0:
            with stage("bootstrap_inference"):
                with torch.no_grad():
                    tail = net(torch.as_tensor(geometry.prepare(obs, infos), device=args.device))[1].cpu().tolist()
            with stage("gae"):
                samples = gae(paths, tail, args.gamma, args.gae_lambda)
            with stage("ppo_update"):
                updates.append(update(net, optimizer, samples, args))
            paths = [[] for _ in range(count)]
    elapsed = time.perf_counter() - started
    episodes = stats["episodes"]
    log = dict(episodes=episodes, wins=stats["goal"], falls=stats["fall"], deaths=stats["death"],
               timeouts=stats["step_limit"], success_pct=100 * stats["goal"] / max(episodes, 1),
               by_spawn=by_spawn, mean_height=height_sum / max(height_count, 1),
               max_height=height_max if height_count else 0.0,
               mean_reward=stats["total_reward"] / episodes if episodes else None,
               visited_mean=stats["visited"] / episodes if episodes else None,
               seconds_to_goal=float(np.mean(times)) if times else None,
               last_speed=last_step_speed,
               ticks_per_second=(tick + 1) / elapsed, agent_ticks_per_second=stats["physical_ticks"] / elapsed,
               observation_ms=1000 * timings.get("prepare_observations", 0.) / (tick + 1),
               ram_mb=memory_mb())
    if transitions is not None:
        log["platform_transitions"] = transitions.summary()
    log["stage_seconds"] = dict(timings)
    if updates:
        log.update({key: float(np.mean([u[key] for u in updates])) for key in updates[0]})
    return log


class _Stage:
    """Context manager adding one stage's wall time to the timings dict."""

    def __init__(self, timings, name, sync):
        self.timings = timings
        self.name = name
        self.sync = sync

    def __enter__(self):
        if self.sync:
            torch.cuda.synchronize()
        self.started = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.sync:
            torch.cuda.synchronize()
        self.timings[self.name] = self.timings.get(self.name, 0.0) + time.perf_counter() - self.started
        return False


def update(model, optimizer, samples, args):
    x, a, old, adv, returns, horizon = [torch.as_tensor(np.asarray(field), device=args.device) for field in zip(*samples)]
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    metrics = []
    for epoch in range(args.epochs):
        for ix in torch.randperm(len(x), device=args.device).split(args.minibatch):
            logits, values = model(x[ix])
            logits[:, 15:] = logits[:, 15:].masked_fill(
                torch.arange(4, device=args.device)[None, :] >= horizon[ix, None], -torch.inf)
            logp, entropy = evaluate_actions(logits, a[ix])
            delta = logp - old[ix]
            ratio = delta.exp()
            kl = (ratio - 1 - delta).mean()
            if kl.item() > args.target_kl and metrics:
                return dict(zip(("actor", "critic", "entropy", "kl"), np.mean(metrics, axis=0).tolist()))
            actor = -torch.minimum(adv[ix] * ratio, adv[ix] * ratio.clamp(.8, 1.2)).mean()
            critic = (returns[ix] - values).square().mean()
            loss = actor + .5 * critic - .01 * entropy.mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
            metrics.append([actor.item(), critic.item(), entropy.mean().item(), kl.item()])
    return dict(zip(("actor", "critic", "entropy", "kl"), np.mean(metrics, axis=0).tolist()))


def main():
    args = arguments()
    if args.target_kl <= 0 or args.lr <= 0 or not 0 <= args.gamma <= 1 or not 0 <= args.gae_lambda <= 1:
        raise ValueError("Invalid PPO parameters")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = Vision(args.slots, args.radius, args.band, args.max_span)
    starts = json.loads(args.spawns.read_text(encoding="utf-8-sig")) if args.spawns else []
    validation = json.loads(args.validation_spawns.read_text(encoding="utf-8-sig")) if args.validation_spawns else []
    if args.validation_spawns and (not validation or args.mode != "custom" or args.full):
        raise ValueError("Held-out starts require a nonempty custom validation set outside full runs")
    if not 0 <= args.rehearsal <= 1 or args.jitter < 0:
        raise ValueError("Invalid rehearsal or jitter")
    if args.spawns and not starts:
        raise ValueError("Empty spawn set")
    net = transfer(args.init, args.device, args.slots)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    start_iteration = 0
    accumulated = Counter()
    if args.resume:
        from .checkpoint import load_checkpoint
        state = load_checkpoint(args.output, net, optimizer, args.device)
        start_iteration = state.get("iteration", -1) + 1
        accumulated.update(state.get("stats", {}))
        print(f"Resuming from iteration {state.get('iteration', 0)}", flush=True)
    else:
        args.output = unique_output(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    transitions = Transitions(None)
    with MinecraftPopulationEnv(
        num_agents=50,
        mode=args.mode,
        port=args.port,
        include_navigation=True,
        clock="fast",
        ticks=1,
        max_steps=args.max_steps,
        visualize=args.visualize
    ) as env:
        geometry = None
        if args.mode == "custom":
            geometry = Geometry.capture(env, config)
            reserved = {tuple(p[k] for k in ("x", "y", "z")) for p in starts}
            reserved.add(tuple(env.settings["start"]))
            if any(tuple(p[k] for k in ("x", "y", "z")) in reserved for p in validation):
                raise ValueError("Validation and training positions must be disjoint")
            for point in starts + validation:
                env.set_spawn(**point)
            env.clear_spawn()
        transitions.set_geometry(geometry)
        with (args.output / "stats.jsonl").open("a" if args.resume else "x", encoding="utf-8") as log:
            for iteration in range(start_iteration, args.iterations):
                phase = 0.0
                for evaluation in ((True,) if args.evaluate_only else (False, True)):
                    if evaluation and not args.evaluate_only and (not args.eval_every or (iteration + 1) % args.eval_every):
                        continue
                    seed = args.seed + iteration if not evaluation or args.evaluate_only else -1 - (iteration + 1)
                    if args.mode == "generated":
                        profile = ({"difficulty": args.difficulty} if args.difficulty != "mixed" else
                                  [{"difficulty": "easy", "turn_probability": 0.0},
                                   {"difficulty": "medium", "turn_probability": .75},
                                   {"difficulty": "hard"},
                                   {"difficulty": "medium", "min_size": 1, "max_size": 3, "turn_probability": .55}][iteration % 4])
                        from minecraft_rl import ProtocolError
                        for retry in range(10):
                            try:
                                env.generate_map(seed=seed, platforms=args.platforms, **profile)
                                break
                            except ProtocolError as error:
                                if error.code != "generation_failed" or "verified route" not in str(error) or retry == 9:
                                    raise
                                seed += (-1 if evaluation else 1) * args.iterations
                        geometry = Geometry.capture(env, config)
                        transitions.set_geometry(geometry)
                    net.train(not evaluation)
                    timings = {}
                    row = collect(env, net, geometry, validation if evaluation else starts, phase, args,
                                  evaluation, optimizer, timings=timings, transitions=transitions,
                                  output=args.output)
                    if not evaluation:
                        from .checkpoint import save_checkpoint
                        accumulated.update({k: v for k, v in row.items() if isinstance(v, (int, float))})
                        save_checkpoint(args.output, net, optimizer, iteration,
                                        dict(accumulated), extra=dict(stats_row=row))
                        torch.save(net.state_dict(), args.output / "v8.pth")
                    row.update(iteration=iteration, evaluation=evaluation, seed=seed, mode=args.mode)
                    print(json.dumps(row, default=float), file=log, flush=True)
                    summary = {k: row[k] for k in ("iteration", "evaluation", "episodes", "wins", "falls",
                                                   "success_pct", "mean_reward", "agent_ticks_per_second")
                               if k in row}
                    print(summary, flush=True)
                    stage_text = " | ".join(f"{name}={value:.2f}s" for name, value in
                                            sorted(row.get("stage_seconds", {}).items(),
                                                   key=lambda kv: kv[1], reverse=True)[:6])
                    print(f"Stages: {stage_text}", flush=True)


if __name__ == "__main__":
    main()