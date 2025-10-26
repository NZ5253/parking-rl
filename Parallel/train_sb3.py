import os, glob, torch, argparse, math
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from parking_env import ParkingEnvEasy, Cfg

def make_env(seed=0):
    cfg = Cfg(
        obstacles=(),
        parked_neighbors=True,
        goal_area=(15.0, 8.0, 17.5, 14.0),
        goal_theta=math.radians(90),
        goal_th_tol=math.radians(5),
        start_x_range=(10.0, 13.0),
        start_y_range=(8.0, 14.0),
        max_steps=300,
    )
    env = ParkingEnvEasy(cfg)
    env.reset(seed=seed)
    return env

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def latest_file(pattern: str):
    files = glob.glob(pattern)
    if not files:
        return None
    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]

def try_resume(out_dir: str):
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    latest_ckpt = latest_file(os.path.join(ckpt_dir, "*.zip"))
    if latest_ckpt:
        print(f"[RESUME] Using latest checkpoint: {latest_ckpt}")
        return latest_ckpt
    best = os.path.join(out_dir, "best_model.zip")
    if os.path.exists(best):
        print(f"[RESUME] Using best model: {best}")
        return best
    final = os.path.join(out_dir, "final_model.zip")
    if os.path.exists(final):
        print(f"[RESUME] Using final model: {final}")
        return final
    return None

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=2_000_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--buffer-size", type=int, default=500_000)
    p.add_argument("--out", type=str, default="sac_parking")
    p.add_argument("--ckpt-every", type=int, default=100_000)
    p.add_argument("--eval-every", type=int, default=50_000)
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--vec", choices=["dummy", "subproc"], default="dummy")
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()

    ensure_dir(args.out)
    ckpt_dir = os.path.join(args.out, "checkpoints")
    ensure_dir(ckpt_dir)

    def env_fn_factory(s):
        def fn():
            return Monitor(make_env(seed=s))
        return fn

    if args.vec == "subproc" and args.n_envs > 1:
        env = SubprocVecEnv([env_fn_factory(args.seed + i) for i in range(args.n_envs)])
        eval_env = DummyVecEnv([env_fn_factory(args.seed + 123)])
    else:
        env = DummyVecEnv([env_fn_factory(args.seed)])
        eval_env = DummyVecEnv([env_fn_factory(args.seed + 123)])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")
    resume_path = None if args.no_resume else try_resume(args.out)
    if resume_path:
        print("[INFO] Loading model from:", resume_path)
        model = SAC.load(resume_path, env=env, device="cpu")
        for opt in (model.actor.optimizer, model.critic.optimizer, model.ent_coef_optimizer):
            opt.param_groups[0]["lr"] = args.lr
        model.learning_rate = args.lr
        model.lr_schedule = lambda _: args.lr
        if hasattr(model, "buffer_size") and model.buffer_size != args.buffer_size:
            print(f"[RESUME] Adjusting replay buffer to {args.buffer_size}")
            model.buffer_size = args.buffer_size
            model.replay_buffer = model.replay_buffer_class(
                model.buffer_size,
                model.observation_space,
                model.action_space,
                device=model.device,
                n_envs=model.n_envs,
                optimize_memory_usage=model.optimize_memory_usage,
                **model.replay_buffer_kwargs,
            )
    else:
        print("[INFO] Starting fresh model")
        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=args.lr,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            gamma=args.gamma,
            tau=0.005,
            train_freq=(1, "step"),
            gradient_steps=1,
            target_update_interval=1,
            ent_coef="auto",
            target_entropy=-2.0,
            verbose=1,
            tensorboard_log=args.out,
            device="cpu",
        )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=args.out,
        log_path=args.out,
        eval_freq=max(1, args.eval_every // max(1, args.n_envs)),
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(1, args.ckpt_every // max(1, args.n_envs)),
        save_path=ckpt_dir,
        name_prefix="ckpt",
        save_replay_buffer=True,
        save_vecnormalize=False,
    )

    model.learn(total_timesteps=args.timesteps, callback=[eval_cb, ckpt_cb])
    final_path = os.path.join(args.out, "final_model")
    model.save(final_path)
    print("Saved:", final_path)

if __name__ == "__main__":
    main()
