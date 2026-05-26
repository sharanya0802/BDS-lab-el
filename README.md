# RL-Based Adaptive Scheduling for Distributed Spark Clusters

## Overview

This project implements and compares traditional scheduling algorithms and a Reinforcement Learning (RL)-based adaptive scheduler for distributed data processing workloads running on an Apache Spark cluster deployed using Docker.

The system evaluates:

- FIFO (First In First Out)
- SJF (Shortest Job First)
- PPO-based Reinforcement Learning Scheduler

The objective is to explore how RL can dynamically adapt scheduling policies based on workload characteristics and cluster behavior.

---

# Problem Statement

Traditional cluster schedulers such as FIFO and SJF use static heuristics and do not adapt to changing workload conditions.

This project explores whether Reinforcement Learning can improve scheduling decisions by:
- observing workload characteristics
- adapting policies dynamically
- reducing completion time
- improving cluster efficiency

---

# Technologies Used

- Python
- Apache Spark
- Docker
- Reinforcement Learning
- PPO (Proximal Policy Optimization)
- Stable-Baselines3
- NumPy

---

# Project Architecture

```text
Workloads
    ↓
Scheduler Controller
    ↓
Scheduling Policy
    ↓
Spark Cluster
    ↓
Metrics Collection
    ↓
Performance Evaluation
