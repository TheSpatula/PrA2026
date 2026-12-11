import math
import random
from Z_car import Car


class _NeuralController:
    """Kompaktes Feedforward-Netzwerk mit Tanh-Hidden-Layer und linearem Output-Layer."""

    def __init__(self, input_size, hidden_size, output_size, rng=None, weights=None):
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.output_size = int(output_size)
        rng = rng or random

        if weights is not None:
            self.w1 = [list(row) for row in weights[0]]
            self.b1 = list(weights[1])
            self.w2 = [list(row) for row in weights[2]]
            self.b2 = list(weights[3])
        else:
            scale1 = 1.0 / math.sqrt(max(1, self.input_size))
            scale2 = 1.0 / math.sqrt(max(1, self.hidden_size))
            self.w1 = [
                [rng.uniform(-scale1, scale1) for _ in range(self.input_size)]
                for _ in range(self.hidden_size)
            ]
            self.b1 = [rng.uniform(-0.1, 0.1) for _ in range(self.hidden_size)]
            self.w2 = [
                [rng.uniform(-scale2, scale2) for _ in range(self.hidden_size)]
                for _ in range(self.output_size)
            ]
            self.b2 = [rng.uniform(-0.1, 0.1) for _ in range(self.output_size)]

    def clone_weights(self):
        return (
            [list(row) for row in self.w1],
            list(self.b1),
            [list(row) for row in self.w2],
            list(self.b2),
        )

    @staticmethod
    def crossover(parent_a, parent_b, rng):
        """Uniformes / blockweises Crossover über Gewichte und Biases zweier Eltern."""
        def mix_list(a, b):
            if rng.random() < 0.5:
                cut = rng.randint(0, len(a))
                return a[:cut] + b[cut:]
            return [x if rng.random() < 0.5 else y for x, y in zip(a, b)]

        def mix_matrix(ma, mb):
            if rng.random() < 0.5:
                return [
                    a_row[:] if rng.random() < 0.5 else b_row[:]
                    for a_row, b_row in zip(ma, mb)
                ]
            return [
                [va if rng.random() < 0.5 else vb for va, vb in zip(ra, rb)]
                for ra, rb in zip(ma, mb)
            ]

        child_w1 = mix_matrix(parent_a.w1, parent_b.w1)
        child_b1 = mix_list(parent_a.b1, parent_b.b1)
        child_w2 = mix_matrix(parent_a.w2, parent_b.w2)
        child_b2 = mix_list(parent_a.b2, parent_b.b2)
        return _NeuralController(
            parent_a.input_size,
            parent_a.hidden_size,
            parent_a.output_size,
            weights=(child_w1, child_b1, child_w2, child_b2),
        )

    def mutate(self, rng, mutation_rate=0.18, mutation_sigma=0.35):
        """Gaußsche Mutation mit gelegentlichen stärkeren Sprüngen zur Diversitätserhaltung."""
        def mutate_vec(vec):
            for i in range(len(vec)):
                if rng.random() < mutation_rate:
                    sigma = mutation_sigma * (2.2 if rng.random() < 0.08 else 1.0)
                    vec[i] += rng.gauss(0.0, sigma)
                    vec[i] = max(-6.0, min(6.0, vec[i]))

        for row in self.w1:
            mutate_vec(row)
        mutate_vec(self.b1)
        for row in self.w2:
            mutate_vec(row)
        mutate_vec(self.b2)

    def forward(self, inputs):
        hidden = []
        for h_idx in range(self.hidden_size):
            acc = self.b1[h_idx]
            row = self.w1[h_idx]
            for i_idx, val in enumerate(inputs):
                acc += row[i_idx] * val
            hidden.append(math.tanh(acc))

        outputs = []
        for o_idx in range(self.output_size):
            acc = self.b2[o_idx]
            row = self.w2[o_idx]
            for h_idx, h_val in enumerate(hidden):
                acc += row[h_idx] * h_val
            outputs.append(acc)
        return outputs


class NeuroIndividual:
    """Einzelnes Individuum mit zugehörigem Car und neuronalem Regler."""

    def __init__(self, ray_count=7, hidden_size=12, color="WHITE", allow_reverse=False, rng=None, controller=None):
        self.ray_count = max(1, int(ray_count))
        self.hidden_size = int(hidden_size)
        self.color = color
        self.allow_reverse = bool(allow_reverse)
        self._rng = rng or random.Random()

        # Eingaben: ray_count Sensorwerte + normierte Geschwindigkeit + Fortschritts-Indikator + Bias-Hilfswert
        input_size = self.ray_count + 3
        output_size = 6 if self.allow_reverse else 5

        self.controller = controller or _NeuralController(
            input_size=input_size,
            hidden_size=self.hidden_size,
            output_size=output_size,
            rng=self._rng,
        )

        self.car = Car(0, 0, ray_count=self.ray_count, color=self.color)
        self._current_track = None
        self._best_cp_distance = None
        self._last_fitness = 0.0

    def _target_checkpoint_distance(self, track):
        """Euklidischer Abstand vom Fahrzeugmittelpunkt zum nächsten erwarteten Checkpoint."""
        if track is None or not getattr(track, "checkpoints", None):
            return 0.0
        checkpoints = track.checkpoints
        total = len(checkpoints)
        next_id = (self.car.checkpoint_reached % total) + 1
        target_cp = next((cp for cp in checkpoints if cp.id == next_id), checkpoints[0])
        cx, cy = target_cp.rect.center
        return math.hypot(cx - self.car.x, cy - self.car.y)

    def prepare_for_track(self, track, is_training=True):
        """Setzt das Fahrzeug auf den Startpunkt des Tracks und aktualisiert Sensoren sowie Tracking."""
        del is_training
        self._current_track = track
        start_x, start_y = track.start_pos
        start_angle = track.start_angle

        if getattr(self.car.sensor, "ray_count", self.ray_count) != self.ray_count:
            from Z_sensor import Sensor
            self.car.sensor = Sensor(self.car, ray_count=self.ray_count)

        self.car.reset(start_x, start_y, angle=start_angle, color=self.color)

        if getattr(track, "mask", None) is not None:
            self.car.sensor.update(track.mask)
        else:
            self.car.sensor.readings = [1.0] * self.ray_count

        self._best_cp_distance = self._target_checkpoint_distance(track)

    def update_progress_tracking(self, track):
        """Aktualisiert den nächsten erreichten Zielabstand für feingranulares Fortschritts-Feedback."""
        if track is None:
            return
        dist = self._target_checkpoint_distance(track)
        if self._best_cp_distance is None or dist < self._best_cp_distance:
            self._best_cp_distance = dist

    def choose_action(self):
        """Wählt anhand aktueller Sensorwerte und Fahrzeugzustände eine gültige action_id."""
        readings = getattr(self.car.sensor, "readings", None)
        if not readings or len(readings) != self.ray_count:
            readings = [1.0] * self.ray_count

        norm_readings = [max(0.0, min(1.0, float(r))) for r in readings]
        max_spd = max(0.1, float(getattr(self.car, "max_speed", 5.0)))
        norm_speed = max(-1.0, min(1.0, float(self.car.speed) / max_spd))

        stall_ratio = min(1.0, float(getattr(self.car, "steps_without_progress", 0)) / 220.0)
        progress_hint = 1.0 - stall_ratio

        features = norm_readings + [norm_speed, progress_hint, 1.0]
        logits = self.controller.forward(features)

        max_action = 5 if self.allow_reverse else 4
        valid_logits = logits[: max_action + 1]

        best_idx = 0
        best_val = valid_logits[0]
        for idx in range(1, len(valid_logits)):
            if valid_logits[idx] > best_val:
                best_val = valid_logits[idx]
                best_idx = idx

        return int(best_idx)


class NeuroEvolutionModel:
    """Vollständiges Neuroevolutions-Modell für das 2D-Rennspiel."""

    def __init__(
        self,
        name="Gemini",
        population_size=300,
        ray_count=7,
        hidden_size=12,
        color="WHITE",
        allow_reverse=False,
        seed=None,
    ):
        self.name = str(name)
        self.population_size = max(4, int(population_size))
        self.ray_count = max(1, int(ray_count))
        self.hidden_size = max(4, int(hidden_size))
        self.color = color
        self.allow_reverse = bool(allow_reverse)
        self._rng = random.Random(seed)

        self.elements = []
        self._scored_elements = []
        self._champion = None

    def generate_population(self, track):
        """Erzeugt die Startpopulation und bereitet alle Individuen auf den Track vor."""
        self.elements = [
            NeuroIndividual(
                ray_count=self.ray_count,
                hidden_size=self.hidden_size,
                color=self.color,
                allow_reverse=self.allow_reverse,
                rng=self._rng,
            )
            for _ in range(self.population_size)
        ]
        for element in self.elements:
            element.prepare_for_track(track, is_training=True)

        self._scored_elements = [(0.0, el) for el in self.elements]
        self._champion = self.elements[0] if self.elements else None

    def _compute_fitness(self, element, track, max_steps, stall_limit):
        """Berechnet eine strukturierte Fitness basierend auf Runden, Checkpoints, Annäherung und Überleben."""
        car = element.car
        element.update_progress_tracking(track)

        total_cp = len(getattr(track, "checkpoints", None) or [])
        cp_scale = max(1, total_cp)

        laps = float(getattr(car, "lap_count", 0))
        cp = float(getattr(car, "checkpoint_reached", 0))
        steps = float(getattr(car, "steps_taken", 0))
        rev_hits = float(getattr(car, "reverse_hits", 0))

        # Dominanter Fortschritt über Runden und Checkpoints
        lap_score = laps * 2500.0
        cp_score = cp * 120.0

        # Teilfortschritt zum nächsten Checkpoint über Annäherung an den Start-/Zielabstand
        start_x, start_y = track.start_pos
        if total_cp > 0:
            next_id = (car.checkpoint_reached % total_cp) + 1
            target_cp = next((c for c in track.checkpoints if c.id == next_id), track.checkpoints[0])
            tx, ty = target_cp.rect.center
            initial_dist = max(1.0, math.hypot(tx - start_x, ty - start_y))
            current_dist = math.hypot(tx - car.x, ty - car.y)
            best_dist = element._best_cp_distance if element._best_cp_distance is not None else current_dist
            effective_dist = min(current_dist, best_dist)
            approach_ratio = max(0.0, min(1.25, (initial_dist - effective_dist) / initial_dist))
        else:
            approach_ratio = 0.0

        approach_score = approach_ratio * 65.0

        # Kontinuierliche Vorwärtsbewegung / Überlebensdauer ohne Stillstand
        safe_max_steps = max(1.0, float(max_steps))
        step_ratio = min(1.0, steps / safe_max_steps)
        survival_score = step_ratio * 45.0

        # Sanfter Bonus für sauberes Fahren ohne Rückwärts-Verstöße und ohne reines Rumeiern
        clean_bonus = 15.0 if (rev_hits == 0 and steps > 10) else 0.0
        reverse_penalty = rev_hits * 80.0

        # Kleine Belohnung für höhere checkpoint-Dichte bei schnellem Durchfahren
        pace_bonus = 0.0
        if (laps > 0 or cp > 0) and steps > 0:
            progress_units = laps * cp_scale + cp + approach_ratio
            pace_bonus = min(150.0, (progress_units / max(1.0, steps / 100.0)) * 12.0)

        # Leichte Dämpfung bei langem Stehen am Stall-Limit
        stall_ratio = min(1.0, float(getattr(car, "steps_without_progress", 0)) / max(1.0, float(stall_limit)))
        stall_penalty = stall_ratio * 10.0 if (laps == 0 and cp == 0) else 0.0

        fitness = (
            lap_score
            + cp_score
            + approach_score
            + survival_score
            + clean_bonus
            + pace_bonus
            - reverse_penalty
            - stall_penalty
        )
        return max(0.0, float(fitness))

    def _tournament_select(self, ranked_pool, tournament_size=4):
        if len(ranked_pool) == 1:
            return ranked_pool[0][1]
        k = min(tournament_size, len(ranked_pool))
        contenders = self._rng.sample(ranked_pool, k)
        contenders.sort(key=lambda item: item[0], reverse=True)
        return contenders[0][1]

    def evolve(self, track, max_steps=2400, training_tracks=None, turning_power=1.0, stall_limit=220):
        """Bewertet die aktuelle Population, erzeugt die nächste Generation und liefert die Statistik."""
        del training_tracks, turning_power

        if not self.elements:
            self.generate_population(track)

        scored = []
        max_laps = 0
        max_cp = 0
        max_steps_seen = 0

        for element in self.elements:
            fit = self._compute_fitness(element, track, max_steps=max_steps, stall_limit=stall_limit)
            element._last_fitness = fit
            scored.append((fit, element))

            car = element.car
            if car.lap_count > max_laps:
                max_laps = int(car.lap_count)
            if car.checkpoint_reached > max_cp:
                max_cp = int(car.checkpoint_reached)
            if car.steps_taken > max_steps_seen:
                max_steps_seen = int(car.steps_taken)

        scored.sort(key=lambda item: item[0], reverse=True)
        self._scored_elements = scored

        best_fitness = float(scored[0][0]) if scored else 0.0
        avg_fitness = float(sum(f for f, _ in scored) / len(scored)) if scored else 0.0

        # Champion aktualisieren (mit Track-Unabhängigkeit durch Vergleich über Leistung)
        current_best = scored[0][1]
        if self._champion is None:
            self._champion = current_best
        else:
            champ_car = self._champion.car
            best_car = current_best.car
            champ_key = (
                getattr(champ_car, "lap_count", 0),
                getattr(champ_car, "checkpoint_reached", 0),
                getattr(self._champion, "_last_fitness", 0.0),
            )
            best_key = (
                getattr(best_car, "lap_count", 0),
                getattr(best_car, "checkpoint_reached", 0),
                best_fitness,
            )
            if best_key >= champ_key:
                self._champion = current_best

        # Breeding Pool: obere Hälfte (mindestens 2 Individuen)
        breeding_pool_size = max(2, min(len(scored), max(4, len(scored) // 2)))
        breeding_pool = scored[:breeding_pool_size]

        # Elitismus: Top-Individuen direkt mit geklonten Gewichten übernehmen
        elite_count = max(1, min(len(scored), self.population_size // 25))
        next_elements = []

        for idx in range(elite_count):
            elite_src = scored[idx][1]
            elite_ctrl = _NeuralController(
                elite_src.controller.input_size,
                elite_src.controller.hidden_size,
                elite_src.controller.output_size,
                weights=elite_src.controller.clone_weights(),
            )
            elite_ind = NeuroIndividual(
                ray_count=self.ray_count,
                hidden_size=self.hidden_size,
                color=self.color,
                allow_reverse=self.allow_reverse,
                rng=self._rng,
                controller=elite_ctrl,
            )
            next_elements.append(elite_ind)

        # Rest der Generation durch Turnierselektion, Crossover, Mutation und gezielte Neueinsteiger füllen
        fresh_count = max(1, self.population_size // 20) if self.population_size >= 20 else 0
        target_breed_count = max(elite_count, self.population_size - fresh_count)

        # Adaptive Mutationsstärke: leicht höher, wenn die Population kaum Fortschritt macht
        stagnant = max_laps == 0 and max_cp <= 1
        mut_rate = 0.24 if stagnant else 0.16
        mut_sigma = 0.42 if stagnant else 0.28

        while len(next_elements) < target_breed_count:
            parent_a = self._tournament_select(breeding_pool, tournament_size=4).controller
            if self._rng.random() < 0.75:
                parent_b = self._tournament_select(breeding_pool, tournament_size=4).controller
                child_ctrl = _NeuralController.crossover(parent_a, parent_b, self._rng)
            else:
                child_ctrl = _NeuralController(
                    parent_a.input_size,
                    parent_a.hidden_size,
                    parent_a.output_size,
                    weights=parent_a.clone_weights(),
                )

            child_ctrl.mutate(self._rng, mutation_rate=mut_rate, mutation_sigma=mut_sigma)
            next_elements.append(
                NeuroIndividual(
                    ray_count=self.ray_count,
                    hidden_size=self.hidden_size,
                    color=self.color,
                    allow_reverse=self.allow_reverse,
                    rng=self._rng,
                    controller=child_ctrl,
                )
            )

        while len(next_elements) < self.population_size:
            next_elements.append(
                NeuroIndividual(
                    ray_count=self.ray_count,
                    hidden_size=self.hidden_size,
                    color=self.color,
                    allow_reverse=self.allow_reverse,
                    rng=self._rng,
                )
            )

        self.elements = next_elements[: self.population_size]

        return {
            "best_fitness": float(best_fitness),
            "avg_fitness": float(avg_fitness),
            "max_laps": int(max_laps),
            "max_cp": int(max_cp),
            "max_steps": int(max_steps_seen),
            "breeding_pool": int(breeding_pool_size),
        }

    def get_best_element(self):
        """Gibt das beste Individuum (Champion / bestes Element der letzten Bewertung) zurück."""
        if self._champion is not None:
            return self._champion
        if self._scored_elements:
            return self._scored_elements[0][1]
        if self.elements:
            return self.elements[0]
        return None