#!/usr/bin/env python3
"""Spawn the per-agent ROS nodes for an arbitrary number of robots.

This file contains only launch/orchestration logic. It does not implement or
modify the NMPC controller.
"""

import rospy
import roslaunch
from geometry_msgs.msg import Pose


class MultiRobotSpawner:
    def __init__(self):
        self.n_robots = int(rospy.get_param("~n_robots", 3))
        self.max_dist = float(rospy.get_param("~max_dist", 6.0))
        self.data_assoc_start_delay = float(
            rospy.get_param("~data_assoc_start_delay", 5.0)
        )
        self.data_assoc_delay_step = float(
            rospy.get_param("~data_assoc_delay_step", 1.0)
        )
        self.publish_initial_poses = bool(
            rospy.get_param("~publish_initial_poses", True)
        )
        self.initial_pose_wait = float(rospy.get_param("~initial_pose_wait", 5.0))
        self.initial_poses = rospy.get_param("~initial_poses", [])

        if self.n_robots < 1:
            raise ValueError("~n_robots must be >= 1")

        self.launch = roslaunch.scriptapi.ROSLaunch()
        self.launch.start()
        self.processes = []

        rospy.on_shutdown(self.shutdown)

    @staticmethod
    def _launch_prefix(delay):
        if delay <= 0.0:
            return None
        return "bash -c 'sleep {:.6f}; exec $0 $@'".format(delay)

    def launch_agents(self):
        """Create /agent_i/data_association_node and /agent_i/main_node."""
        for agent_id in range(1, self.n_robots + 1):
            namespace = "/agent_{}".format(agent_id)
            delay = self.data_assoc_start_delay + (
                agent_id - 1
            ) * self.data_assoc_delay_step

            data_association = roslaunch.core.Node(
                package="nmpc_ros",
                node_type="multi_data_association_node_2classes.py",
                name="data_association_node",
                namespace=namespace,
                args="_n_agent:={}".format(agent_id),
                output="screen",
                launch_prefix=self._launch_prefix(delay),
            )

            nmpc = roslaunch.core.Node(
                package="nmpc_ros",
                node_type="multi_nmpc_ros_node_2classes.py",
                name="main_node",
                namespace=namespace,
                args=(
                    "_n_agent:={} _n_robots:={} _R:={}".format(
                        agent_id, self.n_robots, self.max_dist
                    )
                ),
                output="screen",
            )

            self.processes.append(self.launch.launch(data_association))
            self.processes.append(self.launch.launch(nmpc))

            rospy.loginfo(
                "Spawned agent %d/%d in namespace %s",
                agent_id,
                self.n_robots,
                namespace,
            )

    def publish_start_poses(self):
        """Optionally reproduce the one-shot initial cmd/pose publishers.

        initial_poses is a list with one entry per robot. Each entry is
        [x, y, z] or [x, y, z, yaw]. The original launch used yaw=0.
        """
        if not self.publish_initial_poses:
            return

        if len(self.initial_poses) < self.n_robots:
            rospy.logwarn(
                "publish_initial_poses=true but only %d poses were provided for "
                "%d robots. Initial pose publication is skipped. Add one pose "
                "per robot or set publish_initial_poses:=false.",
                len(self.initial_poses),
                self.n_robots,
            )
            return

        publishers = []
        messages = []
        for agent_id in range(1, self.n_robots + 1):
            pose_data = self.initial_poses[agent_id - 1]
            if len(pose_data) not in (3, 4):
                raise ValueError(
                    "Each initial pose must be [x,y,z] or [x,y,z,yaw]"
                )

            x, y, z = map(float, pose_data[:3])
            yaw = float(pose_data[3]) if len(pose_data) == 4 else 0.0

            pose = Pose()
            pose.position.x = x
            pose.position.y = y
            pose.position.z = z
            # Pure yaw quaternion.
            pose.orientation.z = __import__("math").sin(yaw / 2.0)
            pose.orientation.w = __import__("math").cos(yaw / 2.0)

            pub = rospy.Publisher(
                "/agent_{}/cmd/pose".format(agent_id),
                Pose,
                queue_size=1,
                latch=True,
            )
            publishers.append(pub)
            messages.append(pose)

        # Match rostopic pub -1 semantics more closely: allow subscribers to
        # connect, publish once, then keep the message alive briefly.
        deadline = rospy.Time.now() + rospy.Duration(self.initial_pose_wait)
        rate = rospy.Rate(20)
        while not rospy.is_shutdown() and rospy.Time.now() < deadline:
            if all(pub.get_num_connections() > 0 for pub in publishers):
                break
            rate.sleep()

        for pub, pose in zip(publishers, messages):
            pub.publish(pose)

        rospy.sleep(0.5)
        for pub in publishers:
            pub.unregister()

        rospy.loginfo("Published %d initial robot poses", self.n_robots)

    def shutdown(self):
        for process in self.processes:
            try:
                if process is not None and process.is_alive():
                    process.stop()
            except Exception:
                pass
        try:
            self.launch.stop()
        except Exception:
            pass


def main():
    rospy.init_node("multi_robot_spawner", anonymous=False)
    spawner = MultiRobotSpawner()

    # Launch immediately so the original per-agent delay schedule starts from
    # process startup. Initial pose publication remains an orchestration concern.
    spawner.launch_agents()
    spawner.publish_start_poses()
    rospy.spin()


if __name__ == "__main__":
    main()
