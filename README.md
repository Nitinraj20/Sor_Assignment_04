# Object Hunt Robot (ROS2 + YOLOv8)

This project is a ROS2-based autonomous robot system that detects and tracks a target object using YOLOv8 and depth sensing, then navigates toward it safely.

## Features

- Real-time object detection using YOLOv8
- Depth-based distance estimation
- Autonomous navigation toward target object
- Search, track, and approach behavior
- Emergency stop for safety
- Smooth alignment and motion control
- Depth filtering for stable distance estimation

## System Overview

The robot works in these states:

WAIT → waiting for user input  
SEARCH → rotates to find object  
APPROACH → moves toward object  
DONE → mission completed

## Requirements

- ROS2 (Humble / Jazzy)
- Python 3
- OpenCV
- NumPy
- Ultralytics YOLOv8
- cv_bridge

Install Python dependencies:

pip install ultralytics opencv-python numpy

ROS2 dependencies:

sudo apt install ros-${ROS_DISTRO}-cv-bridge
sudo apt install ros-${ROS_DISTRO}-vision-opencv

## How to Run

Build workspace:

colcon build
source install/setup.bash

Run node:

ros2 run erc_gazebo_sensors_py object_hunt_node

## Usage

Run the program  
Enter target object name (example: bottle, chair, person)  
Robot will search, detect, approach, and stop automatically

## Safety Features

- Emergency stop when too close
- Depth validation to reduce errors
- Frame confirmation before stopping
- Smooth velocity control

## Project Structure

src/
erc_gazebo_sensors_py/
object_hunt_node.py

## Author

Nitin Raj
