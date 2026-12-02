#!/usr/bin/env python3
import subprocess
import datetime


subprocess.run(["ros2", "launch", "fast_lio" , "mapping.launch.py"  , "config_file:=mid360.yaml"])