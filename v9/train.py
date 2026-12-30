"""V9 training - Teacher-Student curriculum on top of V8.2.

Modes:
* ``--tasks FILE``  - Teacher curriculum with local ParkourTask goals. The
  Teacher chooses a task for every finished episode; tasks are spawned with
  one batched atomic ``population_respawn`` request per tick.
* ``--full-map``    - unchanged V8.2 full-map training/evaluation (global
  finish goal, spawn curriculum from ``--spawns``); reuses v82.train.collect.

Everything else (network, 978 features, PPO, rewards constants, atomic
respawn, checkpoint format, profiling, platform transitions, visualization)
is reused from V8.1/V8.2. See README.md for the task JSON schema and commands.
"""
import argparse
import json
import math
import random
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch
from minecraft_rl import MinecraftPopulationEnv
from training.actions.environment_v71 import sample_actions, decode_actions
from v81.model import transfer
from v81.vision import Vision
from v81.checkpoint import load_checkpoint, save_checkpoint
from v81.train import _Stage, gae, memory_mb, Transitions, unique_output, update
from v82.train import (OperationProfiler, merge_respawn, record_reset_profile,
                       collect as collect_full_map)
from v9.tasks import load_tasks, jittered_spawn, fixed_spawn
from v9.teacher import Teacher, STRATEGIES
from v9.vision import Geometry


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
    parser.add_argument("--evaluate-only", action="store_true")
    viz = parser.add_mutually_exclusive_group()
    viz.add_argument("--visualize", dest="visualize", action="store_true", default=None,
                     help="Show all 50 agents in Minecraft (default)")
    viz.add_argument("--no-visualize", dest="visualize", action="store_false",
                     help="Run without in-game visualization")
    parser.add_argument("--resume", action="store_true",
                        help="Resume weights, optimizer, iteration, stats, RNG and Teacher from the output directory")
    parser.add_argument("--legacy-reset", action="store_true",
                        help="Full-map mode only: use the old V8.1 three-request reset (A/B)")
    # V9 curriculum mode and Teacher
    parser.add_argument("--tasks", type=Path, help="ParkourTask JSON file (Teacher curriculum mode)")
    parser.add_argument("--full-map", action="store_true",
                        help="Full-map mode without local goals (V8.2 behaviour)")
    parser.add_argument("--strategy", choices=list(STRATEGIES), default="learning-progress")
    parser.add_argument("--teacher-progress-share", type=float, default=0.6)
    parser.add_argument("--teacher-rehearsal-share", type=float, default=0.2)
    parser.add_argument("--teacher-explore-share", type=float, default=0.2)
    parser.add_argument("--teacher-window", type=int, default=20)
    parser.add_argument("--teacher-min-episodes", type=int, default=10)
    parser.add_argument("--teacher-smoothing", type=float, default=2.0)
    parser.add_argument("--teacher-epsilon", type=float, default=0.05)
    parser.add_argument("--teacher-starve-window", type=float, default=50.0)
    parser.add_argument("--teacher-max-share", type=float, default=0.5)
    parser.add_argument("--mastery-threshold", type=float, default=0.8)
    parser.add_argument("--mastery-min-episodes", type=int, default=None)
    parser.add_argument("--no-difficulty-gating", action="store_true")
    # evaluation on fixed / unseen tasks and full map
    parser.add_argument("--eval-tasks", type=Path, help="Fixed evaluation task set (not used for training)")
    parser.add_argument("--unseen-tasks", type=Path, help="Previously unseen task set for evaluation")
    parser.add_argument("--eval-episodes", type=int, default=1, help="Episodes per task in fixed/unseen evaluation")
    parser.add_argument("--full-map-eval", action="store_true",
                        help="Task mode: also run a full-map evaluation with global goal")
    parser.add_argument("--step-budget", type=int, default=None,
                        help="Training physical-step budget (whole iterations of 50*rollout*rollouts_per_map)")
    args = parser.parse_args()
    if args.visualize is None:
        args.visualize = True
    if args.radius <= 0 or args.band < 0 or args.max_span <= 0:
        parser.error("Invalid geometry options")
    if args.seed < 0 or min(args.rollouts_per_map,args.rollout,args.epochs,args.minibatch,args.max_steps,args.iterations,args.slots) < 1:
        parser.error("Positive counts required")
    if (args.tasks is None) == (not args.full_map):
        parser.error("Choose exactly one of --tasks FILE or --full-map")
    if args.tasks is not None and args.mode != "custom":
        parser.error("--tasks requires --mode custom")
    if args.full_map and args.mode == "custom" and not args.full and not args.spawns and not args.evaluate_only:
        parser.error("Use --spawns or --full for custom full-map")
    if args.full_map_eval and args.tasks is None:
        parser.error("--full-map-eval is only meaningful together with --tasks")
    if args.eval_episodes < 1:
        parser.error("--eval-episodes must be >= 1")
    if args.step_budget is not None and args.step_budget < 1:
        parser.error("--step-budget must be >= 1")
    return args


# --------------------------------------------------------------------------
# task helpers
# --------------------------------------------------------------------------
def task_goal_points(tasks_of, infos):
    """Local goal points (nearest target top-centre) aligned with ``infos``."""
    rows = []
    for k, task in enumerate(tasks_of):
        if task is None:
            rows.append((0.0, 0.0, 0.0))
            continue
        tuples = task.point_tuples
        if len(tuples) == 1:
            rows.append(tuples[0])
        else:
            points = task.points
            delta = points - infos[k]["world_position"]
            rows.append(tuples[int((delta * delta).sum(axis=1).argmin())])
    return np.asarray(rows, dtype=np.float64).reshape(len(tasks_of), 3)


def task_step_outcome(task, info, ticks, args):
    """One tick of a local task episode.

    Returns (done, event, reward). Success requires an actual landing: the
    server-reported ``supporting_block_pos`` (present only on the ground) must
    be one of the task's target blocks. Being in the air above a target block
    never counts. Reward constants are the V8.2 PPO constants: per-tick
    penalty, goal bonus for a successful landing, fall penalty and timeout
    penalty for server limits, local max_ticks or off-task terminations.
    """
    reward = args.tick
    if args.progress:
        reward += args.progress * len(info["new_checkpoints"])
    support = info.get("supporting_block_pos")
    if support is not None and tuple(int(v) for v in support[:3]) in task.target_set:
        return True, "success", reward + args.goal
    reason = info["reason"]
    if reason in ("fall", "death"):
        return True, reason, reward + args.fall
    if reason in ("step_limit", "unloaded", "goal"):
        return True, "timeout", reward + args.timeout
    if ticks >= task.max_ticks:
        return True, "timeout", reward + args.timeout
    return False, None, reward


def _eval_tick_bound(schedule, count):
    """Graham bound on the makespan of the fixed evaluation schedule."""
    longest = max(task.max_ticks for task in schedule)
    work = sum(task.max_ticks for task in schedule)
    return math.ceil(work / max(1, count)) + longest + 5


# --------------------------------------------------------------------------
# task-mode collect (training and fixed/unseen evaluation)
# --------------------------------------------------------------------------
def collect_tasks(env, net, geometry, args, tasks=None, teacher=None, evaluate=False, optimizer=None,
                  timings=None, transitions=None, output=None, operations=None, schedule=None):
    """Collect rollouts over ParkourTask episodes with local goals.

    Training (evaluate=False): Teacher selects tasks, episodes end locally on
    a successful landing / task timeout or on a server termination, finished
    agents receive a new task and are respawned in one atomic request.
    Evaluation (evaluate=True): tasks come from ``schedule`` in order, start
    orientation is not jittered, actions are deterministic (argmax), Teacher
    statistics and PPO state are not touched.
    """
    sync = args.device.startswith("cuda") and torch.cuda.is_available()
    timings = timings if timings is not None else {}
    operations = operations if operations is not None else OperationProfiler()

    def stage(name):
        return _Stage(timings, name, sync)

    count = env.num_agents
    agent_ids = list(env.agent_ids)
    started = time.perf_counter()
    t_reset = time.perf_counter()
    tasks_of = [None] * count
    active = np.zeros(count, bool)
    eval_stats = {}
    eval_queue = deque()
    if evaluate:
        schedule = list(schedule or [])
        if not schedule:
            raise ValueError("evaluation requires a non-empty task schedule")
        for task in schedule:
            eval_stats.setdefault(task.id, {
                "episodes": 0, "wins": 0, "falls": 0, "deaths": 0, "timeouts": 0, "landings": 0,
                "total_reward": 0.0, "total_ticks": 0, "success_ticks": 0})
        obs, infos = env.reset()
        iterator = iter(schedule)
        batch = {}
        first_indices = []
        for i in range(count):
            task = next(iterator, None)
            if task is None:
                break
            tasks_of[i] = task
            active[i] = True
            first_indices.append(i)
            batch[agent_ids[i]] = fixed_spawn(task)
        eval_queue.extend(iterator)
        if batch:
            with operations.measure("respawn_request"):
                part_obs, part_infos = env.respawn([agent_ids[i] for i in first_indices], batch)
            record_reset_profile(operations, env)
            with operations.measure("merge_observations"):
                merge_respawn(obs, infos, first_indices, part_obs, part_infos)
    else:
        if teacher is None or tasks is None:
            raise ValueError("training collect_tasks requires teacher and tasks")
        with operations.measure("teacher_select"):
            for i in range(count):
                tasks_of[i] = teacher.select()
        batch = {agent_ids[i]: jittered_spawn(tasks_of[i], random) for i in range(count)}
        with operations.measure("respawn_request"):
            obs, infos = env.respawn(None, batch)
        record_reset_profile(operations, env)
        active[:] = True
    timings["env_reset_and_spawns"] = timings.get("env_reset_and_spawns", 0.0) + time.perf_counter() - t_reset

    remain = np.zeros(count, int)
    moves = np.zeros((count, 12), np.int64)
    command = np.zeros((count, 12), np.int64)
    paths = [[] for _ in range(count)]
    visited = [set() for _ in range(count)]
    returns = np.zeros(count)
    task_ticks = np.zeros(count, int)
    stats = Counter()
    steps_delta = Counter()
    height_sum = 0.0
    height_max = -np.inf
    height_count = 0
    times = []
    updates = []
    total = args.rollout * args.rollouts_per_map if not evaluate else _eval_tick_bound(schedule, count)
    viz_toggle = output / "toggle_visualize" if output is not None else None
    last_step_speed = 0.0
    tick = 0

    for tick in range(total):
        if tick % 64 == 0:
            elapsed = time.perf_counter() - started
            speed = stats["physical_ticks"] / max(elapsed, 0.001)
            last_step_speed = speed
            print(
                f"Tick {tick}/{total} | Episodes: {stats['episodes']} | Wins: {stats['success']} | "
                f"Falls: {stats['fall']} | Timeouts: {stats['timeout']} | "
                f"Speed: {speed:.0f} steps/s (mean) | RAM: {memory_mb():.0f} MiB",
                flush=True)
        if viz_toggle is not None and tick % 64 == 0 and viz_toggle.exists():
            try:
                env.view(enabled=not getattr(env, "_v81_viz", args.visualize))
                env._v81_viz = not getattr(env, "_v81_viz", args.visualize)
                viz_toggle.unlink(missing_ok=True)
                print(f"Visualization toggled: {env._v81_viz}", flush=True)
            except Exception as error:
                print(f"Visualization toggle failed: {error}", flush=True)
        ready = np.flatnonzero(active & (remain == 0))
        if len(ready):
            with stage("prepare_goals"):
                goals = task_goal_points(tasks_of, infos)
            with stage("prepare_observations"):
                state = geometry.prepare(obs, infos, ready, goals=goals)
            with stage("inference"):
                with torch.no_grad():
                    logits, values = net(torch.as_tensor(state, device=args.device))
                    horizon = args.rollout - tick % args.rollout
                    if not evaluate and horizon < 4:
                        logits[:, 15 + horizon:] = -torch.inf
                    if evaluate:
                        chosen = torch.stack(
                            [group.argmax(-1) for group in logits.split([3, 3, 2, 2, 5, 4], -1)], -1)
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
                task = tasks_of[i]
                remain[i] -= 1
                task_ticks[i] += 1
                stats["physical_ticks"] += 1
                steps_delta[task.id] += 1
                y = info["world_position"][1]
                height_sum += y
                height_count += 1
                if y > height_max:
                    height_max = y
                platform = geometry.track(info)
                if platform >= 0:
                    visited[i].add(platform)
                if transitions is not None:
                    transitions.note(int(i), info)
                done, event, reward = task_step_outcome(task, info, task_ticks[i], args)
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
                    if event == "success":
                        times.append(task_ticks[i] / 20.0)
                    if evaluate:
                        ev = eval_stats[task.id]
                        ev["episodes"] += 1
                        if event == "success":
                            ev["wins"] += 1
                            ev["landings"] += 1
                            ev["success_ticks"] += int(task_ticks[i])
                        elif event in ("fall", "death"):
                            ev["falls"] += 1
                            if event == "death":
                                ev["deaths"] += 1
                        else:
                            ev["timeouts"] += 1
                        ev["total_reward"] += float(returns[i])
                        ev["total_ticks"] += int(task_ticks[i])
                    else:
                        teacher.record_episode(task.id, event, reward=float(returns[i]),
                                               ticks=int(task_ticks[i]))
                    ended.append(i)
        if evaluate and not active.any():
            break
        if ended and tick + 1 < total:
            new_tasks = {}
            if evaluate:
                for i in ended:
                    if eval_queue:
                        new_tasks[i] = eval_queue.popleft()
                    else:
                        active[i] = False
            else:
                with operations.measure("teacher_select"):
                    for i in ended:
                        new_tasks[i] = teacher.select()
            respawn_indices = [i for i in ended if i in new_tasks]
            if respawn_indices:
                t_reset = time.perf_counter()
                if evaluate:
                    batch = {agent_ids[i]: fixed_spawn(new_tasks[i]) for i in respawn_indices}
                else:
                    batch = {agent_ids[i]: jittered_spawn(new_tasks[i], random) for i in respawn_indices}
                with operations.measure("respawn_request"):
                    part_obs, part_infos = env.respawn([agent_ids[i] for i in respawn_indices], batch)
                record_reset_profile(operations, env)
                with operations.measure("merge_observations"):
                    merge_respawn(obs, infos, respawn_indices, part_obs, part_infos)
                timings["env_reset_and_spawns"] = timings.get("env_reset_and_spawns", 0.0) + time.perf_counter() - t_reset
            for i in ended:
                if i in new_tasks:
                    tasks_of[i] = new_tasks[i]
                    task_ticks[i] = 0
                    active[i] = True
                remain[i] = 0
                returns[i] = 0.0
                visited[i].clear()
                moves[i] = 0
                if transitions is not None:
                    transitions.forget(i)
        if evaluate and not active.any():
            break
        if not evaluate and (tick + 1) % args.rollout == 0:
            with stage("bootstrap_goals"):
                bootstrap_goals = task_goal_points(tasks_of, infos)
            with stage("bootstrap_inference"):
                with torch.no_grad():
                    tail = net(torch.as_tensor(
                        geometry.prepare(obs, infos, goals=bootstrap_goals), device=args.device))[1].cpu().tolist()
            with stage("gae"):
                samples = gae(paths, tail, args.gamma, args.gae_lambda)
            with stage("ppo_update"):
                updates.append(update(net, optimizer, samples, args))
            paths = [[] for _ in range(count)]

    elapsed = time.perf_counter() - started
    if not evaluate and teacher is not None:
        teacher.add_physical_steps(steps_delta)
    episodes = stats["episodes"]
    log = dict(
        episodes=episodes, wins=stats["success"], falls=stats["fall"], deaths=stats["death"],
        timeouts=stats["timeout"], success_pct=100 * stats["success"] / max(episodes, 1),
        mean_height=height_sum / max(height_count, 1), max_height=height_max if height_count else 0.0,
        mean_reward=stats["total_reward"] / episodes if episodes else None,
        visited_mean=stats["visited"] / episodes if episodes else None,
        seconds_to_goal=float(np.mean(times)) if times else None,
        last_speed=last_step_speed,
        ticks_per_second=(tick + 1) / elapsed, agent_ticks_per_second=stats["physical_ticks"] / elapsed,
        observation_ms=1000 * timings.get("prepare_observations", 0.0) / (tick + 1),
        physical_steps=stats["physical_ticks"], ram_mb=memory_mb())
    if transitions is not None:
        log["platform_transitions"] = transitions.summary()
    log["stage_seconds"] = dict(timings)
    log["reset_operations"] = operations.snapshot()
    if updates:
        log.update({key: float(np.mean([u[key] for u in updates])) for key in updates[0]})
    if evaluate:
        log["tasks"] = _eval_task_summary(eval_stats, schedule, steps_delta)
        log["scheduled_episodes"] = len(schedule)
    else:
        snapshot = teacher.snapshot()
        log["tasks"] = snapshot["tasks"]
        log["skills"] = snapshot["skills"]
        log["teacher"] = {"strategy": snapshot["strategy"], "total_episodes": snapshot["total_episodes"],
                          "total_selections": snapshot["total_selections"],
                          "available": snapshot["available"]}
    return log


def _eval_task_summary(eval_stats, schedule, steps_delta):
    meta = {}
    scheduled = Counter()
    for task in schedule:
        meta.setdefault(task.id, task)
        scheduled[task.id] += 1
    out = {}
    for task_id, task in meta.items():
        ev = eval_stats.get(task_id, {})
        episodes = ev.get("episodes", 0)
        wins = ev.get("wins", 0)
        out[task_id] = {
            "skill": task.skill, "difficulty": task.difficulty,
            "scheduled": scheduled[task_id], "episodes": episodes, "wins": wins,
            "falls": ev.get("falls", 0), "deaths": ev.get("deaths", 0),
            "timeouts": ev.get("timeouts", 0), "landings": ev.get("landings", 0),
            "success_rate": wins / episodes if episodes else 0.0,
            "mean_reward": ev.get("total_reward", 0.0) / episodes if episodes else 0.0,
            "mean_ticks": ev.get("total_ticks", 0) / episodes if episodes else 0.0,
            "mean_seconds_to_success": (ev.get("success_ticks", 0) / wins / 20.0) if wins else None,
            "physical_steps": steps_delta.get(task_id, 0),
        }
    return out


def format_eval_summary(log):
    tasks = log.get("tasks", {})
    lines = [f"episodes={log.get('episodes')} scheduled={log.get('scheduled_episodes')} "
             f"success={log.get('wins')} falls={log.get('falls')} timeouts={log.get('timeouts')} "
             f"success%={log.get('success_pct', 0):.1f} steps={log.get('physical_steps')}"]
    lines.append(f"{'task':<24}{'skill':<20}{'D':>2}{'sched':>6}{'ep':>5}{'win%':>6}{'rew':>8}{'tick':>7}")
    for task_id, row in tasks.items():
        lines.append(f"{task_id[:23]:<24}{row['skill'][:19]:<20}{row['difficulty']:>2}"
                     f"{row['scheduled']:>6}{row['episodes']:>5}{100 * row['success_rate']:>6.0f}"
                     f"{row['mean_reward']:>8.1f}{row['mean_ticks']:>7.1f}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    args = arguments()
    if args.target_kl <= 0 or args.lr <= 0 or not 0 <= args.gamma <= 1 or not 0 <= args.gae_lambda <= 1:
        raise ValueError("Invalid PPO parameters")
    if not 0 <= args.teacher_epsilon < 1 or args.eval_episodes < 1:
        raise ValueError("Invalid teacher epsilon or eval episodes")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = Vision(args.slots, args.radius, args.band, args.max_span)

    tasks = teacher = eval_fixed = eval_unseen = None
    if args.tasks is not None:
        tasks = load_tasks(args.tasks)
        teacher = Teacher(
            tasks, args.strategy,
            progress_share=args.teacher_progress_share,
            rehearsal_share=args.teacher_rehearsal_share,
            explore_share=args.teacher_explore_share,
            window=args.teacher_window,
            min_episodes=args.teacher_min_episodes,
            smoothing=args.teacher_smoothing,
            epsilon=args.teacher_epsilon,
            mastery_threshold=args.mastery_threshold,
            mastery_min_episodes=args.mastery_min_episodes,
            difficulty_gating=not args.no_difficulty_gating,
            starve_window=args.teacher_starve_window,
            max_share=args.teacher_max_share,
            rng=random)
        eval_fixed = load_tasks(args.eval_tasks) if args.eval_tasks else None
        eval_unseen = load_tasks(args.unseen_tasks) if args.unseen_tasks else None
        has_eval = bool(eval_fixed or eval_unseen or args.full_map_eval)
    else:
        has_eval = True

    starts = []
    validation = []
    if args.full_map or args.full_map_eval:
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
        state = load_checkpoint(args.output, net, optimizer, args.device)
        start_iteration = state.get("iteration", -1) + 1
        accumulated.update(state.get("stats", {}))
        if teacher is not None:
            saved = state.get("teacher")
            if saved:
                if state.get("task_ids") not in (None, [task.id for task in tasks]):
                    raise ValueError("Checkpoint tasks differ from the --tasks file")
                teacher.load_state_dict(saved)
                print(f"Restored Teacher: {teacher.total_episodes} episodes, {teacher.total_selections} selections", flush=True)
            else:
                print("Checkpoint has no Teacher state (V8.x); Teacher statistics start fresh", flush=True)
        print(f"Resuming from iteration {state.get('iteration', 0)}", flush=True)
    else:
        args.output = unique_output(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    transitions = Transitions(None)
    planned_steps = 50 * args.rollout * args.rollouts_per_map
    stop_iteration = args.iterations
    if args.step_budget is not None:
        already = int(accumulated.get("physical_steps", 0)) if args.resume else 0
        allowed = max(0, (args.step_budget - already) // planned_steps)
        stop_iteration = min(stop_iteration, start_iteration + allowed)
        print(f"Step budget {args.step_budget}: running {allowed} full iteration(s) "
              f"x {planned_steps} planned physical steps", flush=True)

    with MinecraftPopulationEnv(
        num_agents=50, mode=args.mode, port=args.port, include_navigation=True,
        clock="fast", ticks=1, max_steps=args.max_steps, visualize=args.visualize,
    ) as env:
        geometry = None
        if args.mode == "custom":
            geometry = Geometry.capture(env, config)
            if args.full_map:
                reserved = {tuple(p[k] for k in ("x", "y", "z")) for p in starts}
                reserved.add(tuple(env.settings["start"]))
                if any(tuple(p[k] for k in ("x", "y", "z")) in reserved for p in validation):
                    raise ValueError("Validation and training positions must be disjoint")
                for point in starts + validation:
                    env.set_spawn(**point)
                env.clear_spawn()
        transitions.set_geometry(geometry)
        with (args.output / "stats.jsonl").open("a" if args.resume else "x", encoding="utf-8") as log:
            for iteration in range(start_iteration, stop_iteration):
                phase = 0.0
                for evaluation in ((True,) if args.evaluate_only else (False, True)):
                    if evaluation and not args.evaluate_only and (not args.eval_every or (iteration + 1) % args.eval_every):
                        continue
                    if evaluation and args.tasks is not None and not has_eval:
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
                    operations = OperationProfiler()
                    if args.full_map:
                        row = collect_full_map(
                            env, net, geometry, validation if evaluation else starts, phase, args,
                            evaluation, optimizer, timings=timings, transitions=transitions,
                            output=args.output, operations=operations)
                        if not evaluation:
                            row["physical_steps"] = planned_steps
                    elif not evaluation:
                        row = collect_tasks(
                            env, net, geometry, args, tasks=tasks, teacher=teacher, evaluate=False,
                            optimizer=optimizer, timings=timings, transitions=transitions,
                            output=args.output, operations=operations)
                    else:
                        row = {"evaluation": True}
                        if eval_fixed is not None:
                            row["fixed_eval"] = collect_tasks(
                                env, net, geometry, args, evaluate=True,
                                schedule=[t for t in eval_fixed for _ in range(args.eval_episodes)],
                                transitions=None, output=args.output)
                        if eval_unseen is not None:
                            row["unseen_eval"] = collect_tasks(
                                env, net, geometry, args, evaluate=True,
                                schedule=[t for t in eval_unseen for _ in range(args.eval_episodes)],
                                transitions=None, output=args.output)
                        if args.full_map_eval:
                            row["full_map_eval"] = collect_full_map(
                                env, net, geometry, validation if args.validation_spawns else starts,
                                phase, args, True, optimizer, transitions=None, output=args.output)
                    if not evaluation:
                        accumulated.update({k: v for k, v in row.items() if isinstance(v, (int, float))})
                        extra = dict(stats_row=row)
                        if teacher is not None:
                            extra["teacher"] = teacher.state_dict()
                            extra["task_ids"] = [task.id for task in tasks]
                        save_checkpoint(args.output, net, optimizer, iteration, dict(accumulated), **extra)
                        torch.save(net.state_dict(), args.output / "v8.pth")
                    row.update(iteration=iteration, evaluation=evaluation, seed=seed, mode=args.mode,
                               strategy=("full-map" if args.full_map else args.strategy))
                    print(json.dumps(row, default=float), file=log, flush=True)
                    if args.full_map or not evaluation:
                        summary = {k: row[k] for k in ("iteration", "evaluation", "episodes", "wins", "falls",
                                                       "timeouts", "success_pct", "mean_reward",
                                                       "agent_ticks_per_second", "physical_steps")
                                   if k in row}
                        print(summary, flush=True)
                        stage_text = " | ".join(f"{name}={value:.2f}s" for name, value in
                                                sorted(row.get("stage_seconds", {}).items(),
                                                       key=lambda kv: kv[1], reverse=True)[:6])
                        print(f"Stages: {stage_text}", flush=True)
                        reset_text = " | ".join(f"{name}={op['calls']}x/{op['mean_ms']:.2f}ms" for name, op in
                                                sorted(row.get("reset_operations", {}).items(),
                                                       key=lambda kv: kv[1]["total_s"], reverse=True)[:7])
                        print(f"Reset ops: {reset_text}", flush=True)
                        if teacher is not None:
                            print(teacher.format_table(), flush=True)
                    else:
                        for name in ("fixed_eval", "unseen_eval", "full_map_eval"):
                            if name in row:
                                print(f"=== {name} ===", flush=True)
                                if name == "full_map_eval":
                                    print(f"episodes={row[name].get('episodes')} wins={row[name].get('wins')} "
                                          f"falls={row[name].get('falls')} success%={row[name].get('success_pct', 0):.1f}",
                                          flush=True)
                                else:
                                    print(format_eval_summary(row[name]), flush=True)


if __name__ == "__main__":
    main()