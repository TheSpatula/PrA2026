import math
import random
import numpy as np
from Z_car import Car


def _uniform_crossover(arr1, arr2):
    mask = np.random.rand(*arr1.shape) < 0.5
    return np.where(mask, arr1, arr2)


def _mutate_array(arr, mutation_rate = 0.08, mutation_scale = 0.04):
    mask = np.random.rand(*arr.shape) < mutation_rate
    noise = np.random.uniform(-mutation_scale, mutation_scale, size = arr.shape)
    return arr + np.where(mask, noise, 0.0)


def _sample_safe_spawn(track, ray_count, car_w = 15, car_h = 30, pos_jitter = 6.0, angle_jitter = 0.12, attempts = 8):
    spawn_x, spawn_y = track.start_pos
    spawn_angle = track.start_angle

    for _ in range(attempts):
        cand_x = spawn_x + random.uniform(-pos_jitter, pos_jitter)
        cand_y = spawn_y + random.uniform(-pos_jitter, pos_jitter)
        cand_angle = spawn_angle + random.uniform(-angle_jitter, angle_jitter)

        probe = Car(cand_x, cand_y, w = car_w, h = car_h, ray_count = ray_count)
        probe.angle = cand_angle
        if not probe.check_for_collision(track.mask):
            return cand_x, cand_y, cand_angle

    return spawn_x, spawn_y, spawn_angle


class DWNNElement:
    def __init__(
        self,
        hidden_neurons = 16,
        ray_count = 7,
        car_w = 15,
        car_h = 30,
        start_pos = (50, 479),
        start_angle = 0,
        color = "WHITE",
        allow_reverse = True,
        init_weights = None,
    ):
        self.hidden_neurons = hidden_neurons
        self.ray_count = ray_count
        self.input_size = ray_count + 1
        self.output_size = 5
        self.car_w = car_w
        self.car_h = car_h
        self.color = color
        self.allow_reverse = allow_reverse
        self.car = Car(start_pos[0], start_pos[1], w = car_w, h = car_h, ray_count = ray_count, ray_length = 150, color = color)
        self.car.angle = start_angle

        if init_weights is not None:
            self._set_weights(init_weights)
        else:
            scale = 0.12
            self.input_weights = scale * np.random.randn(self.input_size, hidden_neurons)
            self.input_biases = np.random.uniform(0.02, 0.1, size = (1, hidden_neurons))

            self.hidden1_weights = scale * np.random.randn(hidden_neurons, hidden_neurons)
            self.hidden1_biases = np.random.uniform(0.02, 0.1, size = (1, hidden_neurons))

            self.hidden2_weights = scale * np.random.randn(hidden_neurons, self.output_size)
            self.hidden2_biases = np.random.uniform(0.02, 0.1, size = (1, self.output_size))

    def _get_weights(self):
        return {
            "w_in": self.input_weights.copy(),
            "b_in": self.input_biases.copy(),
            "w_h1": self.hidden1_weights.copy(),
            "b_h1": self.hidden1_biases.copy(),
            "w_h2": self.hidden2_weights.copy(),
            "b_h2": self.hidden2_biases.copy(),
        }

    def _set_weights(self, w):
        self.input_weights = w["w_in"].copy()
        self.input_biases = w["b_in"].copy()
        self.hidden1_weights = w["w_h1"].copy()
        self.hidden1_biases = w["b_h1"].copy()
        self.hidden2_weights = w["w_h2"].copy()
        self.hidden2_biases = w["b_h2"].copy()

    def clone(self):
        return DWNNElement(
            hidden_neurons = self.hidden_neurons,
            ray_count = self.ray_count,
            car_w = self.car_w,
            car_h = self.car_h,
            start_pos = (self.car.x, self.car.y),
            start_angle = self.car.angle,
            color = self.color,
            allow_reverse = self.allow_reverse,
            init_weights = self._get_weights(),
        )

    def prepare_for_track(self, track, is_training = True, pos_jitter = 6.0, angle_jitter = 0.12):
        if is_training:
            spawn_x, spawn_y, spawn_angle = _sample_safe_spawn(
                track,
                self.ray_count,
                car_w = self.car_w,
                car_h = self.car_h,
                pos_jitter = pos_jitter,
                angle_jitter = angle_jitter,
            )
        else:
            spawn_x, spawn_y = track.start_pos
            spawn_angle = track.start_angle

        self.car.reset(spawn_x, spawn_y, angle = spawn_angle, color = self.color)
        self.car.sensor.update(track.mask)

    @staticmethod
    def _relu(values):
        return np.maximum(0.0, values)

    def choose_action(self):
        readings = self.car.sensor.readings
        if len(readings) != self.ray_count:
            return 0

        speed_norm = self.car.speed / max(0.01, self.car.max_speed)
        features = list(readings) + [speed_norm]
        x = np.asarray(features, dtype = np.float64).reshape(1, -1)
        h1 = self._relu(x @ self.input_weights + self.input_biases)
        h2 = self._relu(h1 @ self.hidden1_weights + self.hidden1_biases)
        out = h2 @ self.hidden2_weights + self.hidden2_biases
        return int(np.argmax(out))

    def breed(self, partner, track):
        child_weights = {
            "w_in": _uniform_crossover(self.input_weights, partner.input_weights),
            "b_in": _uniform_crossover(self.input_biases, partner.input_biases),
            "w_h1": _uniform_crossover(self.hidden1_weights, partner.hidden1_weights),
            "b_h1": _uniform_crossover(self.hidden1_biases, partner.hidden1_biases),
            "w_h2": _uniform_crossover(self.hidden2_weights, partner.hidden2_weights),
            "b_h2": _uniform_crossover(self.hidden2_biases, partner.hidden2_biases),
        }
        return DWNNElement(
            hidden_neurons = self.hidden_neurons,
            ray_count = self.ray_count,
            car_w = self.car_w,
            car_h = self.car_h,
            start_pos = track.start_pos,
            start_angle = track.start_angle,
            color = self.color,
            allow_reverse = self.allow_reverse,
            init_weights = child_weights,
        )

    def mutate(self, mutation_rate = 0.08, mutation_scale = 0.04):
        self.input_weights = _mutate_array(self.input_weights, mutation_rate = mutation_rate, mutation_scale = mutation_scale)
        self.input_biases = _mutate_array(self.input_biases, mutation_rate = mutation_rate, mutation_scale = mutation_scale)
        self.hidden1_weights = _mutate_array(self.hidden1_weights, mutation_rate = mutation_rate, mutation_scale = mutation_scale)
        self.hidden1_biases = _mutate_array(self.hidden1_biases, mutation_rate = mutation_rate, mutation_scale = mutation_scale)
        self.hidden2_weights = _mutate_array(self.hidden2_weights, mutation_rate = mutation_rate, mutation_scale = mutation_scale)
        self.hidden2_biases = _mutate_array(self.hidden2_biases, mutation_rate = mutation_rate, mutation_scale = mutation_scale)


class DWNNModel:
    def __init__(
        self,
        name = "DW_NN",
        population_size = 300,
        hidden_neurons = 16,
        ray_count = 7,
        color = "WHITE",
        allow_reverse = True,
        elite_fraction = 0.06,
        immigrant_fraction = 0.04,
    ):
        self.name = name
        self.population_size = population_size
        self.hidden_neurons = hidden_neurons
        self.ray_count = ray_count
        self.color = color
        self.allow_reverse = allow_reverse
        self.elite_fraction = elite_fraction
        self.immigrant_fraction = immigrant_fraction

        self.elements = []
        self.best_element = None
        self.best_train_score = -1.0

    def generate_population(self, track):
        self.elements = [
            DWNNElement(
                hidden_neurons = self.hidden_neurons,
                ray_count = self.ray_count,
                start_pos = track.start_pos,
                start_angle = track.start_angle,
                color = self.color,
                allow_reverse = self.allow_reverse,
            )
            for _ in range(self.population_size)
        ]
        return self.elements

    def _next_checkpoint_bonus(self, element, track):
        if not track.checkpoints:
            return 0.0
        next_id = (element.car.checkpoint_reached % len(track.checkpoints)) + 1
        target_cp = next((cp for cp in track.checkpoints if cp.id == next_id), None)
        if target_cp is None:
            return 0.0
        dist = math.hypot(target_cp.rect.centerx - element.car.x, target_cp.rect.centery - element.car.y)
        return max(0.0, 1.0 - min(dist, 450.0) / 450.0) * 0.6

    def fitness(self, element, track, max_steps = 2000):
        cps_per_lap = max(1, len(track.checkpoints))
        raw_progress = (element.car.lap_count * cps_per_lap) + element.car.checkpoint_reached
        partial_progress = self._next_checkpoint_bonus(element, track)
        net_progress = (raw_progress + partial_progress) - (element.car.reverse_hits * 4.0)

        readings = element.car.sensor.readings
        avg_clearance = (sum(readings) / len(readings)) if readings else 0.0

        if net_progress <= 0:
            return float((element.car.steps_taken / max(1, max_steps)) * (0.1 + 0.4 * avg_clearance))

        base_score = net_progress ** 1.5

        effective_steps = max(1, element.car.steps_taken)
        progress_per_step = net_progress / effective_steps
        expected_progress_per_step = cps_per_lap / max(1, max_steps)
        pace_ratio = max(0.0, min(1.5, progress_per_step / max(1e-6, expected_progress_per_step)))

        speed_ratio = max(0.0, min(1.0, max(0.0, element.car.speed) / max(0.01, element.car.max_speed)))
        speed_bonus = 0.50 * pace_ratio + 0.25 * speed_ratio + 0.20 * avg_clearance

        return float(base_score * (1.0 + speed_bonus))

    def evaluate_training_tracks(self, candidate, training_tracks, max_steps = 2000, turning_power = 1.0, stall_limit = 220):
        if candidate is None or not training_tracks:
            return 0.0

        total_score = 0.0
        for track in training_tracks:
            test_el = candidate.clone()
            test_el.prepare_for_track(track, is_training = False)

            for _ in range(max_steps):
                car = test_el.car
                if not car.is_alive:
                    break

                action = test_el.choose_action()
                car.apply_action(action, turning_power = turning_power, allow_reverse = test_el.allow_reverse)
                car.update_position(track.mask)

                car.steps_without_progress += 1
                car.steps_taken += 1

                if car.check_for_collision(track.mask) or car.steps_without_progress > stall_limit:
                    car.is_alive = False
                    car.speed = 0.0
                else:
                    car.checkpoint_check(track.checkpoints)

            total_score += self.fitness(test_el, track, max_steps = max_steps)

        return float(total_score / len(training_tracks))

    def get_best_element(self):
        if self.best_element is not None:
            return self.best_element.clone()
        return self.elements[0].clone() if self.elements else None

    def evolve(self, track, max_steps = 2000, training_tracks = None, turning_power = 1.0, stall_limit = 220):
        scored = []
        for el in self.elements:
            score = self.fitness(el, track, max_steps = max_steps)
            scored.append((score, el))

        scored.sort(key = lambda pair: pair[0], reverse = True)

        completed_max_laps = max((el.car.lap_count for _, el in scored), default = 0)
        completed_max_cp = max((el.car.checkpoint_reached for _, el in scored), default = 0)
        completed_max_steps = max((el.car.steps_taken for _, el in scored), default = 0)

        if scored and scored[0][0] > 0:
            tracks_to_eval = training_tracks if training_tracks else [track]
            train_score = self.evaluate_training_tracks(
                scored[0][1],
                tracks_to_eval,
                max_steps = max_steps,
                turning_power = turning_power,
                stall_limit = stall_limit,
            )
            if train_score > self.best_train_score:
                self.best_train_score = train_score
                self.best_element = scored[0][1].clone()
        elif self.best_element is None and scored:
            self.best_element = scored[0][1].clone()

        breeding_pool = []
        for score, el in scored:
            if el.car.reverse_hits > 0:
                continue
            if score > 0:
                weight = max(1, min(int(math.floor(score)) + 1, 60))
                breeding_pool.extend([el] * weight)

        if not breeding_pool:
            self.elements = self.generate_population(track)
            return {
                "best_fitness": scored[0][0] if scored else 0.0,
                "avg_fitness": 0.0,
                "max_laps": completed_max_laps,
                "max_cp": completed_max_cp,
                "max_steps": completed_max_steps,
                "breeding_pool": 0,
                "immigrants": 0,
            }

        elite_count = max(1, int(self.population_size * self.elite_fraction)) if self.elite_fraction > 0 else 0
        elite_count = min(elite_count, len(scored))

        next_gen = []
        for _, elite in scored[:elite_count]:
            cloned = elite.clone()
            cloned.prepare_for_track(track, is_training = False)
            next_gen.append(cloned)

        immigrant_count = int(self.population_size * self.immigrant_fraction)
        immigrant_count = min(immigrant_count, max(0, self.population_size - len(next_gen)))
        offspring_target = self.population_size - immigrant_count

        while len(next_gen) < offspring_target:
            p1 = random.choice(breeding_pool)
            p2 = random.choice(breeding_pool)
            child = p1.breed(p2, track)
            child.mutate(mutation_rate = 0.08, mutation_scale = 0.04)
            child.prepare_for_track(track, is_training = False)
            next_gen.append(child)

        for _ in range(immigrant_count):
            imm = DWNNElement(
                hidden_neurons = self.hidden_neurons,
                ray_count = self.ray_count,
                start_pos = track.start_pos,
                start_angle = track.start_angle,
                color = self.color,
                allow_reverse = self.allow_reverse,
            )
            imm.prepare_for_track(track, is_training = False)
            next_gen.append(imm)

        self.elements = next_gen
        avg_fit = sum(s for s, _ in scored) / max(1, len(scored))
        return {
            "best_fitness": scored[0][0],
            "avg_fitness": avg_fit,
            "max_laps": completed_max_laps,
            "max_cp": completed_max_cp,
            "max_steps": completed_max_steps,
            "breeding_pool": len(breeding_pool),
            "immigrants": immigrant_count,
        }