#!/usr/bin/env python3
import math
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid
from dstar_lite_interfaces.action import Pathfinding


class FrontierToPathfindingNode(Node):
    def __init__(self):
        super().__init__('frontier_to_pathfinding_node')

        self.current_map = None
        self.current_pose = None

        # Match slam_toolbox transient_local QoS so we receive the map immediately
        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        # Subscriptions
        self.map_sub = self.create_subscription(
            OccupancyGrid,
            '/burger_1/map',
            self.map_callback,
            map_qos,
        )

        # Note: /burger_1/pose from slam_toolbox is PoseWithCovarianceStamped
        self.pose_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            '/burger_1/pose',
            self.pose_callback,
            10,
        )

        self.frontier_sub = self.create_subscription(
            PoseStamped,
            '/burger_1/frontier_goal',
            self.frontier_callback,
            10,
        )

        # Action client for D* Lite pathfinding
        self.action_client = ActionClient(self, Pathfinding, '/burger_1/pathfinding')
        self.get_logger().info('FrontierToPathfindingNode ready. Waiting for map, pose, and frontier goals...')

    def map_callback(self, msg: OccupancyGrid):
        self.current_map = msg

    def pose_callback(self, msg: PoseWithCovarianceStamped):
        self.current_pose = msg.pose.pose

    def meters_to_pixel(self, x_m: float, y_m: float):
        """Convert world coordinates (meters) to map grid pixel indices."""
        res = self.current_map.info.resolution
        ox = self.current_map.info.origin.position.x
        oy = self.current_map.info.origin.position.y

        px = float(math.floor((x_m - ox) / res))
        py = float(math.floor((y_m - oy) / res))
        return px, py

    def frontier_callback(self, msg: PoseStamped):
        if self.current_map is None:
            self.get_logger().warning('Received frontier goal, but no /burger_1/map received yet.')
            return

        if self.current_pose is None:
            self.get_logger().warning('Received frontier goal, but no /burger_1/pose received yet.')
            return

        if not self.action_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().error('Action server /pathfinding not available!')
            return

        # Convert start (robot pose) and goal (frontier goal) from meters to pixel coordinates
        start_px, start_py = self.meters_to_pixel(
            self.current_pose.position.x,
            self.current_pose.position.y,
        )
        goal_px, goal_py = self.meters_to_pixel(
            msg.pose.position.x,
            msg.pose.position.y,
        )

        # Build the Pathfinding action goal
        goal_msg = Pathfinding.Goal()

        goal_msg.start.header.frame_id = 'burger_1/map'
        goal_msg.start.header.stamp = self.get_clock().now().to_msg()
        goal_msg.start.pose.position.x = start_px
        goal_msg.start.pose.position.y = start_py
        goal_msg.start.pose.position.z = 0.0
        goal_msg.start.pose.orientation.w = 1.0

        goal_msg.goal.header.frame_id = 'burger_1/map'
        goal_msg.goal.header.stamp = self.get_clock().now().to_msg()
        goal_msg.goal.pose.position.x = goal_px
        goal_msg.goal.pose.position.y = goal_py
        goal_msg.goal.pose.position.z = 0.0
        goal_msg.goal.pose.orientation.w = 1.0

        self.get_logger().info(
            f'Sending Pathfinding goal: start_px=({start_px}, {start_py}) -> goal_px=({goal_px}, {goal_py})'
        )

        send_goal_future = self.action_client.send_goal_async(
            goal_msg,
            feedback_callback=self.feedback_callback,
        )
        send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warning('Pathfinding goal was rejected.')
            return

        self.get_logger().info('Pathfinding goal accepted.')
        get_result_future = goal_handle.get_result_async()
        get_result_future.add_done_callback(self.get_result_callback)

    def feedback_callback(self, feedback_msg):
        progress = feedback_msg.feedback.progress
        self.get_logger().info(f'Pathfinding progress: {progress:.1f}%')

    def get_result_callback(self, future):
        result = future.result().result
        if result.success:
            self.get_logger().info(f'Pathfinding SUCCEEDED: {result.message}')
        else:
            self.get_logger().warning(f'Pathfinding FAILED: {result.message}')


def main(args=None):
    rclpy.init(args=args)
    node = FrontierToPathfindingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
