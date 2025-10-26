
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
    goal_area: tuple = (14.5, 3.0, 17.5, 6.0)
    goal_theta: float = math.radians(-90)
    goal_th_tol: float = math.radians(12)
    randomize_bay: bool = True
    bay_center_range_x: tuple = (5.0, 15.0)
    bay_center_range_y: tuple = (4.0, 10.0)
    bay_size_range_w: tuple = (2.8, 2.8)
    bay_size_range_h: tuple = (5.2, 5.2)
    sensor_fov_angles_deg: tuple = (-135, -90, -45, 0, 45, 90, 135, 180)
    sensor_max_range: float = 7.0
    sensor_noise_std: float = 0.01
    r_success: float = 400.0
    r_collision: float = -160.0
    r_step: float = -0.05
    r_progress_gain: float = 8.0
    r_heading_gain_near: float = 1.0
    spawn_front_dist_range: tuple = (4.5, 8.0)
    spawn_lat_offset_range: tuple = (-3.5, 3.5)
    start_heading_noise_deg: float = 25.0
    parked_neighbors: bool = True
    neighbor_presence_prob: tuple = (0.95, 0.95)
    neighbor_clearance_range: tuple = (0.15, 0.6)
    neighbor_width_range: tuple = (1.7, 2.2)
    car_length: float = 4.2
    car_width: float = 1.8
    success_clearance: float = 0.08
    min_stop_speed: float = 0.25
    slow_success_speed: float = 0.35
    bay_jitter_xy: float = 0.2
    neighbor_jitter_xy: float = 0.2

class ParkingEnvEasy(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 15}

    def __init__(self, cfg: Cfg | None = None, render_mode=None):
        super().__init__()
        self.cfg = cfg or Cfg()
        self.render_mode = render_mode
        self.ray_angles = np.radians(np.array(self.cfg.sensor_fov_angles_deg, np.float32))
        self.n_rays = len(self.ray_angles)
        self.neighbors = []
        self.neighbors_base = []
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
        self.goal_area_cur = tuple(self.cfg.goal_area)
        self.goal_center = ((self.goal_area_cur[0] + self.goal_area_cur[2]) / 2.0,
                            (self.goal_area_cur[1] + self.goal_area_cur[3]) / 2.0)
        self.prev_dist = 0.0
        self.prev_center_offset = 0.0
        self.prev_ang_err = 0.0
        self.steps = 0
        self.inside_not_valid_steps = 0
        self.outside_idle_steps = 0
        self.difficulty = 0

    def set_difficulty(self, level: int):
        self.difficulty = int(np.clip(level, 0, 2))

    def difficulty_scale(self):
        d = self.difficulty
        if d == 0:
            return dict(ang_tol=math.radians(20), size_shrink=0.0, noise=1.0)
        if d == 1:
            return dict(ang_tol=math.radians(12), size_shrink=0.0, noise=1.4)
        return dict(ang_tol=math.radians(8), size_shrink=0.0, noise=1.8)

    @staticmethod
    def segments_intersect(p1, p2, p3, p4):
        def orient(a, b, c):
            return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
        def on_seg(a, b, c):
            return (min(a[0], b[0]) - 1e-9 <= c[0] <= max(a[0], b[0]) + 1e-9 and
                    min(a[1], b[1]) - 1e-9 <= c[1] <= max(a[1], b[1]) + 1e-9)
        o1 = orient(p1, p2, p3)
        o2 = orient(p1, p2, p4)
        o3 = orient(p3, p4, p1)
        o4 = orient(p3, p4, p2)
        if (o1 == 0 and on_seg(p1, p2, p3)) or (o2 == 0 and on_seg(p1, p2, p4)) or            (o3 == 0 and on_seg(p3, p4, p1)) or (o4 == 0 and on_seg(p3, p4, p2)):
            return True
        return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)

    @staticmethod
    def point_in_rect(px, py, rect):
        x1, y1, x2, y2 = rect
        return (x1 - 1e-9 <= px <= x2 + 1e-9) and (y1 - 1e-9 <= py <= y2 + 1e-9)

    @staticmethod
    def point_in_poly(pt, poly):
        x, y = pt
        sign = None
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i+1) % n]
            cross = (x2 - x1)*(y - y1) - (y2 - y1)*(x - x1)
            if cross == 0:
                continue
            s = cross > 0
            if sign is None:
                sign = s
            elif sign != s:
                return False
        return True if sign is not None else False

    @classmethod
    def poly_rect_overlap(cls, poly, rect):
        for (px, py) in poly:
            if cls.point_in_rect(px, py, rect):
                return True
        x1, y1, x2, y2 = rect
        rect_corners = [(x1,y1),(x1,y2),(x2,y1),(x2,y2)]
        for rc in rect_corners:
            if cls.point_in_poly(rc, poly):
                return True
        rect_edges = [((x1,y1),(x1,y2)),((x1,y2),(x2,y2)),((x2,y2),(x2,y1)),((x2,y1),(x1,y1))]
        for i in range(len(poly)):
            a = poly[i]; b = poly[(i+1) % len(poly)]
            for (c, d) in rect_edges:
                if cls.segments_intersect(a, b, c, d):
                    return True
        return False

    def random_bay_area(self):
        cx = float(self.np_random.uniform(*self.cfg.bay_center_range_x))
        cy = float(self.np_random.uniform(*self.cfg.bay_center_range_y))
        w = float(self.np_random.uniform(*self.cfg.bay_size_range_w))
        h = float(self.np_random.uniform(*self.cfg.bay_size_range_h))
        shrink = self.difficulty_scale()["size_shrink"]
        w = max(1.8, w * (1.0 - shrink))
        h = max(3.2, h * (1.0 - shrink))
        jx = float(self.np_random.uniform(-self.cfg.bay_jitter_xy, self.cfg.bay_jitter_xy))
        jy = float(self.np_random.uniform(-self.cfg.bay_jitter_xy, self.cfg.bay_jitter_xy))
        cx += jx; cy += jy
        x1, y1 = cx - w / 2.0, cy - h / 2.0
        x2, y2 = cx + w / 2.0, cy + h / 2.0
        x1 = max(0.5, min(x1, self.cfg.width - 0.5))
        x2 = max(0.5, min(x2, self.cfg.width - 0.5))
        y1 = max(0.5, min(y1, self.cfg.height - 0.5))
        y2 = max(0.5, min(y2, self.cfg.height - 0.5))
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        return (x1, y1, x2, y2), (cx, cy)

    def neighbors_random(self, goal_area):
        if not self.cfg.parked_neighbors:
            return [], []
        x1, y1, x2, y2 = goal_area
        left_exists = (self.np_random.random() < self.cfg.neighbor_presence_prob[0])
        right_exists = (self.np_random.random() < self.cfg.neighbor_presence_prob[1])
        rects, bases = [], []
        if left_exists:
            clr = float(self.np_random.uniform(*self.cfg.neighbor_clearance_range))
            w = float(self.np_random.uniform(*self.cfg.neighbor_width_range))
            left = (x1 - clr - w, y1, x1 - clr, y2)
            rects.append(left); bases.append(left)
        if right_exists:
            clr = float(self.np_random.uniform(*self.cfg.neighbor_clearance_range))
            w = float(self.np_random.uniform(*self.cfg.neighbor_width_range))
            right = (x2 + clr, y1, x2 + clr + w, y2)
            rects.append(right); bases.append(right)
        new_rects = []
        for (rx1, ry1, rx2, ry2) in rects:
            jx = float(self.np_random.uniform(-self.cfg.neighbor_jitter_xy, self.cfg.neighbor_jitter_xy))
            jy = float(self.np_random.uniform(-self.cfg.neighbor_jitter_xy, self.cfg.neighbor_jitter_xy))
            new_rects.append((rx1 + jx, ry1 + jy, rx2 + jx, ry2 + jy))
        return new_rects, bases

    def rects_with_bounds(self):
        W, H = self.cfg.width, self.cfg.height
        return list(self.neighbors) + [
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
            if ox < x1 or ox > x2:
                return None
        else:
            tx1, tx2 = (x1 - ox) / dx, (x2 - ox) / dx
            tmin = max(tmin, min(tx1, tx2)); tmax = min(tmax, max(tx1, tx2))
        if abs(dy) < 1e-8:
            if oy < y1 or oy > y2:
                return None
        else:
            ty1, ty2 = (y1 - oy) / dy, (y2 - oy) / dy
            tmin = max(tmin, min(ty1, ty2)); tmax = min(tmax, max(ty1, ty2))
        if tmax >= max(tmin, 0.0):
            t = tmin if tmin >= 0 else tmax
            if t >= 0:
                return t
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
                                best + np.random.normal(0.0, self.cfg.sensor_noise_std * self.difficulty_scale()["noise"])))
            dists.append(best)
        d = np.array(dists, np.float32) / self.cfg.sensor_max_range
        return np.clip(d, 0.0, 1.0)

    def car_corners(self, x, y, th):
        L = self.cfg.car_length
        W = self.cfg.car_width
        corners = np.array([[L/2, W/2],[L/2,-W/2],[-L/2,-W/2],[-L/2,W/2]], dtype=float)
        R = np.array([[math.cos(th), -math.sin(th)],[math.sin(th), math.cos(th)]])
        return (corners @ R.T) + np.array([x, y])

    def footprint_inside_goal(self, x, y, th):
        X = self.car_corners(x, y, th)
        x1, y1, x2, y2 = self.goal_area_cur
        sc = self.cfg.success_clearance
        sx1, sy1, sx2, sy2 = x1 + sc, y1 + sc, x2 - sc, y2 - sc
        return bool(((X[:, 0] >= sx1).all() and (X[:, 0] <= sx2).all() and (X[:, 1] >= sy1).all() and (X[:, 1] <= sy2).all()))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.inside_not_valid_steps = 0
        self.outside_idle_steps = 0
        if self.cfg.randomize_bay:
            self.goal_area_cur, self.goal_center = self.random_bay_area()
        else:
            gx1, gy1, gx2, gy2 = self.cfg.goal_area
            cx, cy = (gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0
            jx = float(self.np_random.uniform(-self.cfg.bay_jitter_xy, self.cfg.bay_jitter_xy))
            jy = float(self.np_random.uniform(-self.cfg.bay_jitter_xy, self.cfg.bay_jitter_xy))
            cx += jx; cy += jy
            w = (gx2 - gx1); h = (gy2 - gy1)
            self.goal_area_cur = (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
            self.goal_center = (cx, cy)
        self.neighbors, self.neighbors_base = self.neighbors_random(self.goal_area_cur)
        cx, cy = self.goal_center
        front_d = float(self.np_random.uniform(*self.cfg.spawn_front_dist_range))
        lat_off = float(self.np_random.uniform(*self.cfg.spawn_lat_offset_range))
        x = cx + lat_off
        y = cy + front_d
        th_toward_bay = math.atan2((cy - y), (cx - x))
        th_noise = float(self.np_random.uniform(-math.radians(self.cfg.start_heading_noise_deg),
                                                math.radians(self.cfg.start_heading_noise_deg)))
        th = th_toward_bay + th_noise
        self.v = 0.0
        self.delta = 0.0
        self.pose = [x, y, th]
        self.prev_dist = math.hypot(cx - x, cy - y)
        self.prev_center_offset = self.prev_dist
        self.prev_ang_err = abs(math.atan2(math.sin(th - self.cfg.goal_theta), math.cos(th - self.cfg.goal_theta)))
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
        return np.concatenate([sensors,[self.v, delta_norm, dist_clip, math.sin(bear), math.cos(bear)]], axis=0).astype(np.float32)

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
        corners = self.car_corners(x, y, th)
        hit_neighbor = False
        for R in self.neighbors:
            if self.poly_rect_overlap(corners.tolist(), R):
                hit_neighbor = True
                break
        if hit_neighbor:
            reward += self.cfg.r_collision
            info["collision_neighbor"] = True
            terminated = True
        if x < 0 or x > self.cfg.width or y < 0 or y > self.cfg.height:
            reward += self.cfg.r_collision
            info["collision_bounds"] = True
            terminated = True
        def dist_to_rect(px, py, rect):
            x1, y1, x2, y2 = rect
            cx = min(max(px, x1), x2)
            cy = min(max(py, y1), y2)
            return math.hypot(px - cx, py - cy)
        min_neighbor_d = min([dist_to_rect(x, y, R) for R in self.neighbors]) if self.neighbors else 10.0
        reward += -0.02 * max(0.0, (1.0 - min_neighbor_d))
        gx, gy = self.goal_center
        dist = math.hypot(gx - x, gy - y)
        progress = self.prev_dist - dist
        reward += self.cfg.r_progress_gain * progress
        x1, y1, x2, y2 = self.goal_area_cur
        ang_tol = self.difficulty_scale()["ang_tol"]
        ang_err = abs(math.atan2(math.sin(th - self.cfg.goal_theta), math.cos(th - self.cfg.goal_theta)))
        center_offset = math.hypot(x - gx, y - gy)
        straight_penalty = 0.6 * abs(math.sin(ang_err))
        if dist < 3.0:
            straight_penalty *= 1.5
        reward -= straight_penalty
        align_delta = self.prev_ang_err - ang_err
        center_delta = self.prev_center_offset - center_offset
        reward += 1.5 * align_delta + 1.5 * center_delta
        inside_frac = np.mean([(x1 <= cx <= x2 and y1 <= cy <= y2) for cx, cy in corners])
        reward += 1.0 * align_delta * (1.0 + inside_frac)
        reward += -0.25 * (ang_err / math.radians(90))
        reward += -0.15 * min(center_offset / 3.0, 1.0)
        reward += 6.0 * inside_frac
        if self.footprint_inside_goal(x, y, th) and ang_err <= ang_tol and abs(self.v) > self.cfg.slow_success_speed:
            reward -= 2.0 * (abs(self.v) - self.cfg.slow_success_speed)
        inside_fp_now = (inside_frac == 1.0)
        if inside_fp_now:
            if not (ang_err <= ang_tol and abs(self.v) < self.cfg.min_stop_speed):
                self.inside_not_valid_steps += 1
                reward -= 0.35 + 0.02 * self.inside_not_valid_steps
            else:
                self.inside_not_valid_steps = 0
        else:
            if abs(self.v) < 0.05 and progress < 1e-3 and dist > 2.0:
                self.outside_idle_steps += 1
                reward -= 0.02 * min(self.outside_idle_steps, 20)
            else:
                self.outside_idle_steps = 0
        if dist < 3.0:
            reward += self.cfg.r_heading_gain_near * math.cos(th - self.cfg.goal_theta)
        self.prev_center_offset = center_offset
        self.prev_ang_err = ang_err
        self.prev_dist = dist
        if (not terminated) and self.footprint_inside_goal(x, y, th) and ang_err <= ang_tol and abs(self.v) <= self.cfg.slow_success_speed:
            reward += self.cfg.r_success
            align_score = max(0.0, math.cos(ang_err))
            center_score = max(0.0, 1.0 - (center_offset / 1.5))
            perfect_score = 0.5 * align_score + 0.5 * center_score
            reward += 200.0 * perfect_score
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
                [0, 0, self.cfg.height, self.cfg.height, 0], lw=1.0)
        x1, y1, x2, y2 = self.goal_area_cur
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, linewidth=2.0))
        for (rx1, ry1, rx2, ry2) in self.neighbors:
            ax.add_patch(plt.Rectangle((rx1, ry1), rx2 - rx1, ry2 - ry1, alpha=0.3))
        x, y, th = self.pose
        L = self.cfg.car_length
        W = self.cfg.car_width
        corners = np.array([[L/2, W/2],[L/2,-W/2],[-L/2,-W/2],[-L/2,W/2]], dtype=float)
        R = np.array([[np.cos(th), -np.sin(th)],[np.sin(th),  np.cos(th)]])
        world = (corners @ R.T) + np.array([x, y])
        ax.plot([*world[:, 0], world[0, 0]], [*world[:, 1], world[0, 1]], lw=2.0)
        ax.arrow(x, y, 0.8 * np.cos(th), 0.8 * np.sin(th), head_width=0.3, length_includes_head=True)
        gx, gy = self.goal_center
        ax.scatter([gx], [gy], s=25)
        ax.set_title(f"ParkingEnv (level={self.difficulty})")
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
