#!/usr/bin/env python3
"""Potential-field goal allocator for two robots.

Follows the potential-field part of "Active visual SLAM using potential fields
and model predictive control" (Hierholz et al., Control Engineering Practice,
2026).

From the merged occupancy grid it builds three Gaussian potential fields:
  frontier cells (free cells next to unknown)  -> attractive (negative)
  unknown cells                                -> attractive (negative), weaker
  occupied cells                               -> repulsive  (positive)
The weighted sum is normalised to 0..1 (low = go there). Each robot is sent to
a low point of the field. For picking goals and for display, the field is
rescaled so that 1.0 means "a typical free cell" and 0 the most attractive one
(otherwise the huge wall repulsion squeezes everything else into a tiny range).
The same goal topics as the frontier allocator are used.

Goal selection for several robots (not from the paper): robots pick one at a
time, and each chosen goal adds a repulsive bump so the next robot goes
somewhere else. A small distance term prefers nearby low points.

Outputs:
  /<robot>/frontier_goal   PoseStamped, in the merged map's frame
  /potential_field         the rescaled field as an OccupancyGrid (0..100; 50 = typical free cell)
  /goal_markers            a sphere on each goal
  metrics.csv              time, free area, coverage %, distance per robot

Run:  python3 potential_field_allocator.py --ros-args -p use_sim_time:=true -p stuck_check:=false
      (leave out use_sim_time on real robots; use stuck_check:=true once a planner drives the robots)
"""
import csv
import math
import sys

import numpy as np

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.node import Node
    from visualization_msgs.msg import Marker, MarkerArray
except ImportError:  # ROS not sourced
    rclpy = None
    Node = object


# ------------------------------------------------------------ potential field

def conv1d(a, k, axis):
    """Convolve a 2D array with a 1D kernel along one axis (zero padding)."""
    r = (len(k) - 1) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    padded = np.pad(a, pad)
    n = a.shape[axis]
    out = np.zeros_like(a)
    for i, w in enumerate(k):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + n)
        out += w * padded[tuple(sl)]
    return out


def gaussian_sum(mask, sigma_cells):
    """Sum of Gaussians centred on every True cell, cut off at 3 sigma (paper eq. 6).

    exp(-0.5 * (dx^2 + dy^2) / s^2) factors into an x part and a y part, so it
    is computed as two 1D passes. The cut-off window is square, not round.
    """
    sigma_cells = max(sigma_cells, 0.5)
    r = int(math.ceil(3.0 * sigma_cells))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_cells) ** 2).astype(np.float32)
    a = mask.astype(np.float32)
    return conv1d(conv1d(a, k, 0), k, 1)


def frontier_mask(grid):
    """True where a free cell (0) touches an unknown cell (-1)."""
    free = grid == 0
    unknown = grid == -1
    near_unknown = np.zeros_like(unknown)
    near_unknown[1:, :] |= unknown[:-1, :]
    near_unknown[:-1, :] |= unknown[1:, :]
    near_unknown[:, 1:] |= unknown[:, :-1]
    near_unknown[:, :-1] |= unknown[:, 1:]
    return free & near_unknown


def potential_field(grid, res, sigma_fr, sigma_un, sigma_occ, lam_fr, lam_un, lam_occ):
    """Normalised potential field (paper eqs. 6-8). Sigmas are in meters.

    Returns (U in 0..1, number of frontier cells). Low values attract.
    """
    frontier = frontier_mask(grid)
    unknown = grid == -1
    occupied = grid >= 50
    total = (-lam_fr * gaussian_sum(frontier, sigma_fr / res)
             - lam_un * gaussian_sum(unknown, sigma_un / res)
             + lam_occ * gaussian_sum(occupied, sigma_occ / res))
    lo, hi = float(total.min()), float(total.max())
    if hi - lo < 1e-9:
        return np.zeros_like(total), int(frontier.sum())
    return (total - lo) / (hi - lo), int(frontier.sum())


# ------------------------------------------------------------ allocator logic

class PotentialAllocator:
    """Goal bookkeeping with no ROS in it, so it can be tested on its own."""

    def __init__(self, robots, sigma_fr=1.2, sigma_un=0.6, sigma_occ=0.25,
                 lam_fr=100.0, lam_un=1.0, lam_occ=5000.0,
                 distance_weight=0.05, sep_sigma=1.5, sep_weight=1.0,
                 min_frontier_cells=5, commit_time=10.0, reached=0.4,
                 tabu_time=20.0, stuck_check=True, stuck_ticks=4,
                 stuck_dist=0.1, stuck_tabu_time=30.0):
        self.robots = list(robots)
        self.sig = (sigma_fr, sigma_un, sigma_occ)
        self.lam = (lam_fr, lam_un, lam_occ)
        self.distance_weight = distance_weight
        self.sep_sigma, self.sep_weight = sep_sigma, sep_weight
        self.min_frontier_cells = min_frontier_cells
        self.commit_time, self.reached = commit_time, reached
        self.tabu_time, self.stuck_tabu_time = tabu_time, stuck_tabu_time
        self.stuck_check, self.stuck_ticks, self.stuck_dist = stuck_check, stuck_ticks, stuck_dist
        self.goal = {r: None for r in self.robots}
        self.t_goal = {r: 0.0 for r in self.robots}
        self.last_pos = {r: None for r in self.robots}
        self.stuck = {r: 0 for r in self.robots}
        self.tabu = []  # (x, y, expiry): spots to stay away from for a while

    def _bumps(self, X, Y, centers):
        """Repulsive Gaussian bumps at the given world points."""
        add = np.zeros((Y.shape[0], X.shape[1]), dtype=np.float32)
        for cx, cy in centers:
            d2 = (X - cx) ** 2 + (Y - cy) ** 2
            add += self.sep_weight * np.exp(-0.5 * d2 / self.sep_sigma ** 2)
        return add

    def step(self, grid, origin, res, positions, now):
        """positions: {robot: (x, y)} in the same coordinates as the map origin.

        Returns (goals {robot: (x, y) or None}, display field (0..1), frontier cell count, done).
        """
        U, n_frontier = potential_field(grid, res, *self.sig, *self.lam)
        free = grid == 0
        if free.any():  # rescale so 1.0 = a typical free cell and 0 = the most attractive one
            lo = float(U[free].min())
            V = (U - lo) / max(float(np.median(U[free])) - lo, 1e-3)
        else:
            V = U
        display = np.clip(V / 2.0, 0.0, 1.0)   # 0 = most attractive, 0.5 = typical, 1 = wall
        H, W = grid.shape
        X = (origin[0] + (np.arange(W) + 0.5) * res)[None, :]
        Y = (origin[1] + (np.arange(H) + 0.5) * res)[:, None]
        self.tabu = [t for t in self.tabu if t[2] > now]

        # 1. keep or drop each robot's current goal
        for r in self.robots:
            if r not in positions:
                continue
            px, py = positions[r]
            last = self.last_pos[r]
            if last is not None and math.hypot(px - last[0], py - last[1]) < self.stuck_dist:
                self.stuck[r] += 1
            else:
                self.stuck[r] = 0
            self.last_pos[r] = (px, py)
            g = self.goal[r]
            if g is None:
                continue
            if math.hypot(g[0] - px, g[1] - py) < self.reached:
                self.tabu.append((g[0], g[1], now + self.tabu_time))
                self.goal[r] = None
            elif self.stuck_check and self.stuck[r] >= self.stuck_ticks:
                self.tabu.append((g[0], g[1], now + self.stuck_tabu_time))
                self.goal[r] = None
            elif now - self.t_goal[r] >= self.commit_time:
                self.goal[r] = None            # re-choose with the updated field

        if n_frontier < self.min_frontier_cells:   # nothing left to explore
            for r in self.robots:
                self.goal[r] = None
            return dict(self.goal), display, n_frontier, True

        # 2. choose goals for robots that have none
        field = V + self._bumps(X, Y, [(t[0], t[1]) for t in self.tabu] +
                                [g for g in self.goal.values() if g is not None])
        needing = [r for r in self.robots if self.goal[r] is None and r in positions]
        while needing and free.any():
            best = None
            for r in needing:
                px, py = positions[r]
                cost = field + self.distance_weight * np.hypot(X - px, Y - py)
                cost = np.where(free, cost, np.inf)
                idx = np.unravel_index(int(np.argmin(cost)), cost.shape)
                if np.isfinite(cost[idx]) and (best is None or cost[idx] < best[0]):
                    best = (cost[idx], r, float(X[0, idx[1]]), float(Y[idx[0], 0]))
            if best is None:
                break
            _, r, gx, gy = best
            self.goal[r] = (gx, gy)
            self.t_goal[r] = now
            self.stuck[r] = 0
            field = field + self._bumps(X, Y, [(gx, gy)])
            needing.remove(r)
        return dict(self.goal), display, n_frontier, False


# ------------------------------------------------------------ ROS node

class PotentialNode(Node):
    def __init__(self):
        super().__init__('potential_field_allocator')
        self.declare_parameter('robots', ['burger_1', 'burger_2'])
        self.declare_parameter('map_topic', '/global_map')
        # start pose of each robot in the merged map's frame (robot 1's frame)
        self.declare_parameter('start_x', [0.0, 0.0])
        self.declare_parameter('start_y', [0.0, 0.3])
        self.declare_parameter('period', 3.0)
        # paper values, converted to meters (6 and 3 cells at 0.2 m); occupied sized for a TurtleBot3
        self.declare_parameter('sigma_fr', 1.2)
        self.declare_parameter('sigma_un', 0.6)
        self.declare_parameter('sigma_occ', 0.25)
        self.declare_parameter('lam_fr', 100.0)
        self.declare_parameter('lam_un', 1.0)
        self.declare_parameter('lam_occ', 5000.0)
        self.declare_parameter('distance_weight', 0.05)
        self.declare_parameter('sep_sigma', 1.5)
        self.declare_parameter('commit_time', 10.0)
        self.declare_parameter('stuck_check', True)   # set false if no planner is driving
        self.declare_parameter('free_area_m2', 0.0)   # total free area of the world, for coverage %
        self.declare_parameter('metrics_file', 'metrics.csv')

        p = self.get_parameter
        self.robots = list(p('robots').value)
        self.start_x = list(p('start_x').value)
        self.start_y = list(p('start_y').value)
        self.free_area = float(p('free_area_m2').value)
        self.alloc = PotentialAllocator(
            self.robots, sigma_fr=float(p('sigma_fr').value),
            sigma_un=float(p('sigma_un').value), sigma_occ=float(p('sigma_occ').value),
            lam_fr=float(p('lam_fr').value), lam_un=float(p('lam_un').value),
            lam_occ=float(p('lam_occ').value),
            distance_weight=float(p('distance_weight').value),
            sep_sigma=float(p('sep_sigma').value),
            commit_time=float(p('commit_time').value),
            stuck_check=bool(p('stuck_check').value))

        self.map = None
        self.pos = {}
        self.dist = {r: 0.0 for r in self.robots}
        self.finished = False
        self.t0 = self.get_clock().now().nanoseconds / 1e9

        self.create_subscription(OccupancyGrid, p('map_topic').value, self.map_cb, 10)
        self.goal_pubs = {}
        for i, robot in enumerate(self.robots):
            self.create_subscription(Odometry, f'/{robot}/odom',
                                     lambda m, i=i, robot=robot: self.odom_cb(m, i, robot), 10)
            self.goal_pubs[robot] = self.create_publisher(PoseStamped, f'/{robot}/frontier_goal', 10)
        self.field_pub = self.create_publisher(OccupancyGrid, '/potential_field', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/goal_markers', 10)

        self.csv_file = open(p('metrics_file').value, 'w', newline='')
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(['time_s', 'free_area_m2', 'coverage_pct', 'frontier_cells'] +
                          [f'dist_{r}_m' for r in self.robots] + ['total_dist_m'])
        self.create_timer(float(p('period').value), self.tick)
        self.get_logger().info(f'Waiting for {p("map_topic").value} and robot odometry...')

    def map_cb(self, msg):
        self.map = msg

    def odom_cb(self, msg, i, robot):
        x = msg.pose.pose.position.x + self.start_x[i]
        y = msg.pose.pose.position.y + self.start_y[i]
        if robot in self.pos:
            self.dist[robot] += math.hypot(x - self.pos[robot][0], y - self.pos[robot][1])
        self.pos[robot] = (x, y)

    def tick(self):
        if self.finished or self.map is None or len(self.pos) < len(self.robots):
            return
        m = self.map
        res = m.info.resolution
        grid = np.array(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
        origin = (m.info.origin.position.x, m.info.origin.position.y)
        frame = m.header.frame_id
        now = self.get_clock().now().nanoseconds / 1e9

        goals, shown, n_frontier, done = self.alloc.step(grid, origin, res, dict(self.pos), now)

        self.publish_field(shown, m)
        self.publish_goals(goals, frame)
        self.publish_markers(goals, frame)
        free_area = float(np.count_nonzero(grid == 0)) * res * res
        coverage = f'{min(100.0, 100.0 * free_area / self.free_area):.1f}' if self.free_area > 0 else ''
        self.csv.writerow([f'{now - self.t0:.1f}', f'{free_area:.2f}', coverage, n_frontier] +
                          [f'{self.dist[r]:.2f}' for r in self.robots] +
                          [f'{sum(self.dist.values()):.2f}'])
        self.csv_file.flush()

        text = ', '.join(f'{r} -> ({g[0]:.2f}, {g[1]:.2f})' for r, g in goals.items() if g is not None)
        if text:
            self.get_logger().info(f'{text}; {n_frontier} frontier cells', throttle_duration_sec=6.0)
        if done:
            self.finished = True
            self.get_logger().info(f'Exploration finished at {now - self.t0:.1f} s, '
                                   f'total distance {sum(self.dist.values()):.1f} m.')

    def publish_field(self, shown, src):
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = src.header.frame_id
        msg.info.resolution = src.info.resolution
        msg.info.width, msg.info.height = src.info.width, src.info.height
        msg.info.origin.position.x = src.info.origin.position.x
        msg.info.origin.position.y = src.info.origin.position.y
        msg.info.origin.orientation.w = 1.0
        msg.data = np.rint(shown * 100.0).astype(np.int8).flatten().tolist()
        self.field_pub.publish(msg)

    def publish_goals(self, goals, frame):
        for r, g in goals.items():
            if g is None:
                continue
            msg = PoseStamped()
            msg.header.frame_id = frame
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.pose.position.x, msg.pose.position.y = g
            msg.pose.orientation.w = 1.0
            self.goal_pubs[r].publish(msg)

    def publish_markers(self, goals, frame):
        colors = [(0.0, 1.0, 0.2), (1.0, 0.4, 0.0)]
        ma = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        for i, r in enumerate(self.robots):
            g = goals.get(r)
            if g is None:
                continue
            m = Marker()
            m.header.frame_id = frame
            m.ns, m.id, m.type, m.action = 'goals', i, Marker.SPHERE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = g[0], g[1], 0.1
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.3
            c = colors[i % len(colors)]
            m.color.r, m.color.g, m.color.b, m.color.a = c[0], c[1], c[2], 0.9
            ma.markers.append(m)
        self.marker_pub.publish(ma)


def main():
    if rclpy is None:
        sys.exit('ROS 2 is not sourced. Run: source /opt/ros/lyrical/setup.bash')
    rclpy.init()
    node = PotentialNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.csv_file.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()