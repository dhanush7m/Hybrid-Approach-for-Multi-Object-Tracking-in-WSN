# Import necessary libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.model_selection import GridSearchCV
import time

# Extended Kalman Filter (EKF) Class with enhanced Q matrix
class ExtendedKalmanFilter:
    def __init__(self):
        self.state = np.zeros(4)  # [x, y, vx, vy]
        self.covariance = np.eye(4)
        self.Q_pos = 0.2
        self.Q_vel = 0.8
        self.Q = np.diag([self.Q_pos, self.Q_pos, self.Q_vel, self.Q_vel])
        self.R = np.eye(2) * 1.0
        self.last_prediction = None

    def predict(self, dt=1):
        x, y, vx, vy = self.state
        self.last_prediction = np.array([x + vx * dt, y + vy * dt, vx, vy])
        self.state = self.last_prediction

        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt

        self.Q = np.diag([
            self.Q_pos * dt,
            self.Q_pos * dt,
            self.Q_vel * dt,
            self.Q_vel * dt
        ])

        self.covariance = F @ self.covariance @ F.T + self.Q

    def update(self, measurement):
        H = np.eye(2, 4)
        innovation = measurement - H @ self.state
        S = H @ self.covariance @ H.T + self.R
        K = self.covariance @ H.T @ np.linalg.inv(S)
        self.state += K @ innovation
        self.covariance = (np.eye(4) - K @ H) @ self.covariance

    def adapt_noise(self, speed, acceleration):
        if speed > 5 or acceleration > 2:
            self.Q_pos = 1.0
            self.Q_vel = 1.5
        else:
            self.Q_pos = 0.3
            self.Q_vel = 0.5

# Hybrid Sensor Topology (WSN) Class
class WSN:
    def __init__(self, grid_size, random_count, region_size):
        self.grid_size = grid_size
        self.random_count = random_count
        self.region_size = region_size
        self.sensors = self.create_hybrid_topology()

    def create_hybrid_topology(self):
        x = np.linspace(0, self.region_size, self.grid_size)
        y = np.linspace(0, self.region_size, self.grid_size)
        grid_sensors = np.array([(i, j) for i in x for j in y])
        random_sensors = np.random.rand(self.random_count, 2) * self.region_size
        return np.vstack((grid_sensors, random_sensors))

    def activate_sensors(self, target_position, radius):
        distances = np.linalg.norm(self.sensors - target_position, axis=1)
        return np.where(distances <= radius)[0]

# Particle Swarm Optimization (PSO) Class
class PSO:
    def __init__(self, sensors, target_position, num_particles=20, max_iters=50):
        self.sensors = sensors
        self.target_position = target_position
        self.num_particles = num_particles
        self.max_iters = max_iters
        self.particles = np.random.randint(0, len(sensors), size=(num_particles, 1))
        self.velocities = np.zeros_like(self.particles)
        self.best_particle_positions = self.particles.copy()
        self.best_particle_scores = np.full(num_particles, np.inf)
        self.global_best_position = None
        self.global_best_score = np.inf

    def fitness(self, particle):
        sensor_position = self.sensors[particle[0]]
        return np.linalg.norm(sensor_position - self.target_position)

    def optimize(self):
        for _ in range(self.max_iters):
            for i, particle in enumerate(self.particles):
                score = self.fitness(particle)
                if score < self.best_particle_scores[i]:
                    self.best_particle_scores[i] = score
                    self.best_particle_positions[i] = particle
                if score < self.global_best_score:
                    self.global_best_score = score
                    self.global_best_position = particle
            for i in range(self.num_particles):
                inertia = 0.5 * self.velocities[i]
                cognitive = 2 * np.random.rand() * (self.best_particle_positions[i] - self.particles[i])
                social = 2 * np.random.rand() * (self.global_best_position - self.particles[i])
                self.velocities[i] = inertia + cognitive + social
                self.particles[i] = np.clip(self.particles[i] + self.velocities[i], 0, len(self.sensors) - 1).astype(int)
        return self.global_best_position

# Generate Random Non-Linear Motion Data
def generate_motion_data(num_points, region_size, start_positions):
    data = []
    for start_position in start_positions:
        position = start_position.copy()
        object_data = []
        for i in range(num_points):
            if i % 20 == 0:
                linear_step = np.random.choice([-1, 1], size=2) * np.random.uniform(5, 10, size=2)
                position += linear_step
            else:
                random_step = np.random.uniform(-5, 5, size=2)
                nonlinear_factor = np.sin(np.random.uniform(0, 2 * np.pi, size=2))
                position += random_step * nonlinear_factor
            position = np.clip(position, 0, region_size)
            object_data.append(position.copy())
        data.append(object_data)
    return np.array(data)

# Prepare Data for Random Forest
def prepare_random_forest_data(data, time_steps=10):
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data[i:i+time_steps].flatten())
        y.append(data[i+time_steps])
    return np.array(X), np.array(y)

# Run the simulation
def simulate(num_objects=3):
    num_points = 200
    region_size = 100
    activation_radius = 10
    time_steps = 10
    
    start_positions = [np.random.rand(2) * region_size for _ in range(num_objects)]
    motion_data = generate_motion_data(num_points, region_size, start_positions)

    X, y = [], []
    for data in motion_data:
        X_obj, y_obj = prepare_random_forest_data(data, time_steps)
        X.append(X_obj)
        y.append(y_obj)
    X = np.vstack(X)
    y = np.vstack(y)

    param_grid = {
        'n_estimators': [30, 50],
        'max_depth': [3, 5],
    }
    rf_model = RandomForestRegressor(random_state=42)
    grid_search = GridSearchCV(estimator=rf_model, param_grid=param_grid, cv=3, n_jobs=-1, verbose=0)
    grid_search.fit(X, y)
    rf_model = grid_search.best_estimator_

    ekfs = [ExtendedKalmanFilter() for _ in range(num_objects)]
    for i, ekf in enumerate(ekfs):
        ekf.state[:2] = motion_data[i][0]
        ekf.R = np.eye(2) * 1.5

    wsn = WSN(grid_size=3, random_count=10, region_size=region_size)

    historical_data = generate_motion_data(num_points=1000, region_size=100,
                                           start_positions=[np.random.rand(2) * 100 for _ in range(10)])
    historical_data_flat = historical_data.reshape(-1, 2)
    anomaly_model = IsolationForest(contamination=0.15, random_state=42)
    anomaly_model.fit(historical_data_flat)

    throughput = 0
    power_consumed = 0
    delays = []
    tracking_accuracy_list = []
    threshold_distance = 5
    previous_velocity = [np.zeros(2) for _ in range(num_objects)]

    plt.figure(figsize=(14, 14))
    colors = ['red', 'blue', 'green', 'purple', 'orange'][:num_objects]
    markers = ['o', 's', '^', 'D', 'p'][:num_objects]
    path_alphas = [0.4] * num_objects

    start_time = time.time()
    for step in range(time_steps, len(motion_data[0])):
        step_start = time.time()
        plt.clf()
        plt.scatter(wsn.sensors[:, 0], wsn.sensors[:, 1], color='gray', label='All Sensors', s=30, alpha=0.3)

        for i in range(num_objects):
            if step > time_steps:
                speed = np.linalg.norm(ekfs[i].state[2:])
                acceleration = np.linalg.norm(ekfs[i].state[2:] - previous_velocity[i])
                ekfs[i].adapt_noise(speed, acceleration)

            input_data = motion_data[i][step-time_steps:step].flatten().reshape(1, -1)
            rf_prediction = rf_model.predict(input_data).reshape(-1)
            true_position = motion_data[i][step]

            if np.random.rand() < 0.2:
                noisy_measurement = true_position + np.random.randn(2) * 8
            else:
                noisy_measurement = true_position + np.random.randn(2) * 2

            ekfs[i].predict()
            ekfs[i].update(noisy_measurement)
            previous_velocity[i] = ekfs[i].state[2:].copy()

            is_anomaly = anomaly_model.predict([ekfs[i].state[:2]])
            anomaly_color = 'black' if is_anomaly == -1 else colors[i]

            pso = PSO(wsn.sensors, ekfs[i].state[:2])
            best_sensor_idx = pso.optimize()
            active_sensors = wsn.activate_sensors(ekfs[i].state[:2], activation_radius * 0.7)

            throughput += len(active_sensors)
            power_consumed += len(active_sensors) * 0.1
            delays.append(time.time() - step_start)

            rf_dist = np.linalg.norm(rf_prediction - true_position)
            ekf_dist = np.linalg.norm(ekfs[i].state[:2] - true_position)
            tracking_accuracy = 1 if min(rf_dist, ekf_dist) <= threshold_distance else 0
            tracking_accuracy_list.append(tracking_accuracy)

            plt.plot(motion_data[i][:step, 0], motion_data[i][:step, 1],
                     color=colors[i], linestyle='-', alpha=path_alphas[i], linewidth=2,
                     label=f'Object {i+1} Path')
            plt.scatter(true_position[0], true_position[1], color=anomaly_color, marker=markers[i],
                        s=200, label=f'Object {i+1} Position')
            plt.scatter(wsn.sensors[active_sensors, 0], wsn.sensors[active_sensors, 1],
                        color=colors[i], marker='o', s=100, alpha=0.5,
                        label=f'Active Sensors (Obj {i+1})')
            plt.scatter(wsn.sensors[best_sensor_idx, 0], wsn.sensors[best_sensor_idx, 1],
                        color=colors[i], marker='*', s=300,
                        label=f'Optimal Sensor (Obj {i+1})')
            plt.scatter(ekfs[i].state[0], ekfs[i].state[1],
                        color=colors[i], marker='X', s=150,
                        label=f'EKF Prediction (Obj {i+1})')
            plt.scatter(rf_prediction[0], rf_prediction[1],
                        color=colors[i], marker='P', s=150,
                        label=f'RF Prediction (Obj {i+1})')

        plt.xlim(0, region_size)
        plt.ylim(0, region_size)
        plt.title(f'Multi-Object Tracking Simulation - Step {step}', fontsize=14)
        plt.xlabel('X Coordinate', fontsize=12)
        plt.ylabel('Y Coordinate', fontsize=12)

        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        plt.legend(by_label.values(), by_label.keys(), loc='upper right', bbox_to_anchor=(1.35, 1), fontsize=10)

        plt.grid(True, alpha=0.3)
        plt.pause(0.1)

    end_time = time.time()
    simulation_duration = end_time - start_time
    average_delay = np.mean(delays)
    tracking_accuracy_percentage = np.mean(tracking_accuracy_list) * 100
    energy_efficiency = throughput / (power_consumed * simulation_duration)

    print("\n=== Simulation Results ===")
    print(f"Total Simulation Time: {simulation_duration:.2f} seconds")
    print(f"Power Consumed: {power_consumed:.2f} W")
    print(f"Average Delay: {average_delay:.4f} seconds")
    print(f"Tracking Accuracy: {tracking_accuracy_percentage:.2f}%")
    print(f"Energy Efficiency: {energy_efficiency:.4f}")
    print(f"Total Throughput: {throughput} sensor activations")

    plt.show()

# Run the simulation
simulate(num_objects=3)
