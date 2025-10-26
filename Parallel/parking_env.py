from dataclasses import dataclass
import math, numpy as np
import gymnasium as gym
from gymnasium import spaces

@dataclass
class Cfg:
    width: float = 20.0
    height: float = 20.0
    dt: float = 0.15
    max_steps: int = 300
    max_speed: float = 1.6
    max_accel: float = 3.0
    wheelbase: float = 2.7
    max_steer_angle: float = math.radians(35)
    max_steer_angle_rate: float = math.radians(80)
    goal_area: tuple = (15.0, 8.0, 17.5, 14.0)
    goal_theta: float = math.radians(90)
    goal_th_tol: float = math.radians(5)
    obstacles: tuple = ()
    sensor_fov_angles_deg: tuple = (-135, -90, -45, 0, 45, 90, 135, 180)
    sensor_max_range: float = 7.0
    sensor_noise_std: float = 0.01
    r_success: float = 300.0
    r_collision: float = -120.0
    r_step: float = -0.05
    r_progress_gain: float = 8.0
    r_heading_gain_near: float = 1.0
    start_x_range: tuple = (10.0, 13.0)
    start_y_range: tuple = (8.0, 14.0)
    parked_neighbors: bool = True
    neighbor_clearance: float = 0.25
    car_length: float = 4.2
    car_width: float = 1.8
    success_clearance: float = 0.05
    min_stop_speed: float = 0.25

class ParkingEnvEasy(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 15}

    def __init__(self, cfg: Cfg | None = None, render_mode=None):
        super().__init__()
        self.cfg = cfg or Cfg()
        self.render_mode = render_mode
        self.ray_angles = np.radians(np.array(self.cfg.sensor_fov_angles_deg, np.float32))
        self.n_rays = len(self.ray_angles)
        self.obstacles_static = list(self.neighbor_cars())
        obs_dim = self.n_rays + 5
        low = np.full(obs_dim, -1.0, dtype=np.float32)
        high = np.full(obs_dim, 1.0, dtype=np.float32)
        low[:self.n_rays] = 0.0
        high[:self.n_rays] = 1.0
        low[self.n_rays] = -self.cfg.max_speed
        high[self.n_rays] = self.cfg.max_speed
        low[self.n_rays + 1] = -1.0
        high[self.n_rays + 1] = 1.0
        low[self.n_rays + 2] = 0.0
        high[self.n_rays + 2] = 1.0
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = spaces.Box(low=np.array([-1., -1.], np.float32),
                                       high=np.array([1., 1.], np.float32), dtype=np.float32)
        self.v = 0.0
        self.delta = 0.0
        self.pose = [0.0, 0.0, 0.0]
        gx = (self.cfg.goal_area[0] + self.cfg.goal_area[2]) / 2.0
        gy = (self.cfg.goal_area[1] + self.cfg.goal_area[3]) / 2.0
        self.goal_center = (gx, gy)
        self.prev_dist = 0.0
        self.steps = 0
        self.current_stage = 0

    def neighbor_cars(self):
        if not self.cfg.parked_neighbors:
            return []
        gx1, gy1, gx2, gy2 = self.cfg.goal_area
        x1, x2 = gx1, gx2
        front = (x1, gy2 + self.cfg.neighbor_clearance,
                 x2, gy2 + self.cfg.neighbor_clearance + self.cfg.car_length)
        rear = (x1, gy1 - self.cfg.neighbor_clearance - self.cfg.car_length,
                x2, gy1 - self.cfg.neighbor_clearance)
        return [front, rear]

    def get_car_corners(self, x, y, th):
        L = self.cfg.car_length
        W = self.cfg.car_width
        corners = np.array([
            [L / 2, W / 2],
            [L / 2, -W / 2],
            [-L / 2, -W / 2],
            [-L / 2, W / 2],
        ], dtype=float)
        R = np.array([[np.cos(th), -np.sin(th)],
                      [np.sin(th), np.cos(th)]], dtype=float)
        return (corners @ R.T) + np.array([x, y])

    def rects_with_bounds(self):
        W, H = self.cfg.width, self.cfg.height
        return list(self.obstacles_static) + [
            (-0.1, -0.1, W + 0.1, 0.0),
            (-0.1, H, W + 0.1, H + 0.1),
            (-0.1, -0.1, 0.0, H + 0.1),
            (W, -0.1, W + 0.1, H + 0.1)
        ]

    @staticmethod
    def intersect_ray_rect(ox, oy, dx, dy, rect):
        x1, y1, x2, y2 = rect
        tmin, tmax = -1e9, 1e9
        if abs(dx) < 1e-8:
            if ox < x1 or ox > x2: return None
        else:
            tx1, tx2 = (x1 - ox) / dx, (x2 - ox) / dx
            tmin = max(tmin, min(tx1, tx2)); tmax = min(tmax, max(tx1, tx2))
        if abs(dy) < 1e-8:
            if oy < y1 or oy > y2: return None
        else:
            ty1, ty2 = (y1 - oy) / dy, (y2 - oy) / dy
            tmin = max(tmin, min(ty1, ty2)); tmax = min(tmax, max(ty1, ty2))
        if tmax >= max(tmin, 0.0):
            t = tmin if tmin >= 0 else tmax
            if t >= 0: return t
        return None

    def sense(self, x, y, th):
        dists = []
        rects = self.rects_with_bounds()
        for a in self.ray_angles:
            ang = th + a
            dx, dy = math.cos(ang), math.sin(ang)
            best = None
            for R in rects:
                t = self.intersect_ray_rect(x, y, dx, dy, R)
                if t is not None and t >= 0 and (best is None or t < best):
                    best = t
            if best is None or best > self.cfg.sensor_max_range:
                best = self.cfg.sensor_max_range
            best = max(0.0, min(self.cfg.sensor_max_range,
                                best + np.random.normal(0.0, self.cfg.sensor_noise_std)))
            dists.append(best)
        d = np.array(dists, np.float32) / self.cfg.sensor_max_range
        return np.clip(d, 0.0, 1.0)

    def inside_goal(self, x, y):
        x1, y1, x2, y2 = self.cfg.goal_area
        return (x1 <= x <= x2) and (y1 <= y <= y2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.current_stage = 0
        gx, gy = ((self.cfg.goal_area[0] + self.cfg.goal_area[2]) / 2.0,
                  (self.cfg.goal_area[1] + self.cfg.goal_area[3]) / 2.0)
        x = float(self.np_random.uniform(*self.cfg.start_x_range))
        y = float(self.np_random.uniform(*self.cfg.start_y_range))
        th_toward_bay = math.atan2((gy - y), (gx - x))
        th_noise = float(self.np_random.uniform(-math.radians(25), math.radians(25)))
        th = th_toward_bay + th_noise
        self.v = 0.0
        self.delta = 0.0
        self.pose = [x, y, th]
        self.prev_dist = 0.0
        return self.make_obs(), {}

    def make_obs(self):
        x, y, th = self.pose
        sensors = self.sense(x, y, th)
        gx, gy = self.goal_center
        dx, dy = gx - x, gy - y
        dist = math.hypot(dx, dy)
        dist_clip = math.tanh(dist / 5.0)
        bear = math.atan2(dy, dx) - th
        delta_norm = self.delta / self.cfg.max_steer_angle
        return np.concatenate([
            sensors,
            [self.v, delta_norm, dist_clip, math.sin(bear), math.cos(bear)]
        ], axis=0).astype(np.float32)

    def step(self, action):
        self.steps += 1
        a = np.clip(action, -1, 1).astype(np.float32)
        steer_angle_rate = float(a[0]) * self.cfg.max_steer_angle_rate
        accel = float(a[1]) * self.cfg.max_accel
        x, y, th = self.pose
        dt = self.cfg.dt
        L = self.cfg.wheelbase
        self.delta += steer_angle_rate * dt
        self.delta = float(np.clip(self.delta, -self.cfg.max_steer_angle, self.cfg.max_steer_angle))
        self.v = float(np.clip(self.v + accel * dt, -self.cfg.max_speed, self.cfg.max_speed))
        x += self.v * math.cos(th) * dt
        y += self.v * math.sin(th) * dt
        th += (self.v / L) * math.tan(self.delta) * dt
        reward = self.cfg.r_step
        terminated = False
        truncated = False
        info = {}
        if not terminated:
            corners = self.get_car_corners(x, y, th)
            for (cx, cy) in corners:
                if not (0 <= cx <= self.cfg.width and 0 <= cy <= self.cfg.height):
                    reward += self.cfg.r_collision
                    terminated = True
                    info["collision_bounds"] = True
                    break
            if not terminated:
                for (rx1, ry1, rx2, ry2) in self.obstacles_static:
                    for (cx, cy) in corners:
                        if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                            reward += self.cfg.r_collision
                            terminated = True
                            info["collision_neighbor"] = True
                            break
                    if terminated:
                        break
        if not terminated:
            gx, gy = self.goal_center
            gx1, gy1, gx2, gy2 = self.cfg.goal_area
            current_stage = 0 if x <= 13.0 else 1
            if current_stage == 0:
                approach_target_x = gx
                approach_target_y = gy2 + 1.5
                dist = math.hypot(approach_target_x - x, approach_target_y - y)
                target_heading = math.atan2(approach_target_y - y, approach_target_x - x)
                reward_heading_gain = self.cfg.r_heading_gain_near
            else:
                target_heading = self.cfg.goal_theta
                if gy1 <= y <= gy2:
                    dist = abs(x - gx)
                    reward_heading_gain = 2.0
                else:
                    dist = math.hypot(gx - x, gy - y)
                    reward_heading_gain = self.cfg.r_heading_gain_near
            if dist < 4.0:
                reward += reward_heading_gain * math.cos(th - target_heading)
            if current_stage != self.current_stage or self.steps == 1:
                self.prev_dist = dist
            self.current_stage = current_stage
            progress = self.prev_dist - dist
            reward += self.cfg.r_progress_gain * progress
            self.prev_dist = dist
        if not terminated:
            is_stopped = abs(self.v) < self.cfg.min_stop_speed
            if self.inside_goal(x, y):
                reward += -0.2
                gx1, gy1, gx2, gy2 = self.cfg.goal_area
                bay_center_x = (gx1 + gx2) / 2.0
                ang_err = math.atan2(math.sin(th - self.cfg.goal_theta),
                                     math.cos(th - self.cfg.goal_theta))
                alignment_reward = (math.cos(ang_err) + 1.0) / 2.0
                reward += 0.5 * alignment_reward
                lateral_err = abs(x - bay_center_x)
                max_lat_err = (gx2 - gx1) / 2.0
                centering_reward = max(0.0, 1.0 - lateral_err / max_lat_err)
                reward += 0.5 * centering_reward
                stop_reward = max(0.0, 1.0 - abs(self.v) / (self.cfg.min_stop_speed + 1e-6))
                reward += 0.5 * stop_reward
                if is_stopped and abs(ang_err) <= self.cfg.goal_th_tol:
                    corners = self.get_car_corners(x, y, th)
                    c = self.cfg.success_clearance
                    all_in = True
                    for (cx, cy) in corners:
                        if not (gx1 + c <= cx <= gx2 - c and gy1 + c <= cy <= gy2 - c):
                            all_in = False
                            break
                    if all_in:
                        reward += self.cfg.r_success
                        terminated = True
                        info["success"] = True
        if self.steps >= self.cfg.max_steps and not terminated:
            truncated = True
        self.pose = [x, y, th]
        return self.make_obs(), float(reward), terminated, truncated, info

    def render(self):
        import matplotlib.pyplot as plt
        if not hasattr(self, "render_fig") or self.render_fig is None:
            self.render_fig, self.render_ax = plt.subplots(figsize=(6, 6))
        ax = self.render_ax
        ax.clear()
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(0, self.cfg.width)
        ax.set_ylim(0, self.cfg.height)
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.grid(True, alpha=0.2)
        ax.plot([0, self.cfg.width, self.cfg.width, 0, 0],
                [0, 0, self.cfg.height, self.cfg.height, 0],
                lw=1.0)
        x1, y1, x2, y2 = self.cfg.goal_area
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, linewidth=2.0))
        for (rx1, ry1, rx2, ry2) in self.obstacles_static:
            ax.add_patch(plt.Rectangle((rx1, ry1), rx2 - rx1, ry2 - ry1, alpha=0.3))
        x, y, th = self.pose
        L = self.cfg.car_length
        W = self.cfg.car_width
        corners = np.array([
            [L / 2, W / 2],
            [L / 2, -W / 2],
            [-L / 2, -W / 2],
            [-L / 2, W / 2],
        ], dtype=float)
        R = np.array([[np.cos(th), -np.sin(th)],
                      [np.sin(th), np.cos(th)]], dtype=float)
        world = (corners @ R.T) + np.array([x, y])
        ax.plot([*world[:, 0], world[0, 0]], [*world[:, 1], world[0, 1]], lw=2.0)
        ax.arrow(x, y, 0.8 * np.cos(th), 0.8 * np.sin(th), head_width=0.3, length_includes_head=True)
        gx, gy = self.goal_center
        ax.scatter([gx], [gy], s=25)
        ax.set_title("Parking (parallel)")
        return ax

    def close(self):
        if hasattr(self, "render_fig") and self.render_fig:
            try:
                import matplotlib.pyplot as plt
                plt.close(self.render_fig)
            except Exception:
                pass
        self.render_fig = None
        self.render_ax = None
