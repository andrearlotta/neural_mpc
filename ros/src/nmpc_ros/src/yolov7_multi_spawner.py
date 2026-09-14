#!/usr/bin/env python3
"""Launch one YOLOv7 single-agent launch file for each robot.

Only orchestration is handled here. The YOLO configuration and processing
inside yolov7_multi_single_agent.launch are left unchanged.
"""

import os
import signal
import subprocess
import rospy
import rospkg


class YoloMultiSpawner:
    def __init__(self):
        self.n_robots = int(rospy.get_param("~n_robots", 3))
        if self.n_robots < 1:
            raise ValueError("~n_robots must be >= 1")

        self.processes = []
        rospy.on_shutdown(self.shutdown)

        rospack = rospkg.RosPack()
        pkg_path = rospack.get_path("yolov7_ros")
        self.single_agent_launch = os.path.join(
            pkg_path, "launch", "yolov7_multi_single_agent.launch"
        )

        if not os.path.isfile(self.single_agent_launch):
            raise RuntimeError(
                "Launch file not found: {}".format(self.single_agent_launch)
            )

    def launch_agents(self):
        for agent_id in range(1, self.n_robots + 1):
            cmd = [
                "roslaunch",
                "yolov7_ros",
                "yolov7_multi_single_agent.launch",
                "agent_id:={}".format(agent_id),
            ]

            rospy.loginfo(
                "Launching YOLO pipeline for agent %d/%d",
                agent_id,
                self.n_robots,
            )

            proc = subprocess.Popen(
                cmd,
                preexec_fn=os.setsid,
            )
            self.processes.append(proc)

    def shutdown(self):
        for proc in self.processes:
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGINT)
                except ProcessLookupError:
                    pass

        for proc in self.processes:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass

    def spin(self):
        self.launch_agents()
        rospy.spin()


if __name__ == "__main__":
    rospy.init_node("yolov7_multi_spawner")
    YoloMultiSpawner().spin()
