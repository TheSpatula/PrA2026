import pygame
import sys
import os
from Z_tracks import load_track_1, load_track_2, load_track_3, load_FinalRace
from Z_model_DW_nn import DWNNModel
from Z_model_Gemini_nn import NeuroEvolutionModel

pygame.init()

WIDTH, HEIGHT = 1080, 720
TURNING_POWER = 1.0 #default was 2.5
FPS = 60
HEADLESS_FAST = False

N_PER_MODEL = 300
RAY_COUNT = 7
STEPS = 2400
STALL_LIMIT = 220
GENERATIONS_PER_TRACK = 2
TOTAL_GENERATIONS = 30
TOTAL_RUNS = 3

ACTIVE_MODELS = ["DW", "GEMINI"]
ACTIVE_TRACKS = ["track1", "track2", "track3"]
STATS_PY_FILE = "Z_simulation_stats.py"

MODEL_REGISTRY = {
    "DW": lambda: DWNNModel(
        name = "DW_NN",
        population_size = N_PER_MODEL,
        ray_count = RAY_COUNT,
        color = "WHITE",
    ),
    "GEMINI": lambda: NeuroEvolutionModel(
        name = "Gemini",
        population_size = N_PER_MODEL,
        ray_count = RAY_COUNT,
        color = "CYAN",
    ),
}

TRACK_REGISTRY = {
    "track1": load_track_1,
    "track2": load_track_2,
    "track3": load_track_3,
    "final": load_FinalRace,
}

def build_models(choices):
    models = []
    for choice in choices:
        if choice not in MODEL_REGISTRY:
            raise ValueError(f"Unbekanntes Modell '{choice}'. Verfügbar: {list(MODEL_REGISTRY.keys())}")
        models.append(MODEL_REGISTRY[choice]())
    if not models:
        raise ValueError("ACTIVE_MODELS darf nicht leer sein.")
    return models

def build_tracks(choices):
    tracks = []
    for choice in choices:
        if choice not in TRACK_REGISTRY:
            raise ValueError(f"Unbekannter Track '{choice}'. Verfügbar: {list(TRACK_REGISTRY.keys())}")
        tracks.append(TRACK_REGISTRY[choice]())
    if not tracks:
        raise ValueError("ACTIVE_TRACKS darf nicht leer sein.")
    return tracks

def prepare_elements_for_track(elements, track, is_training = True):
    for element in elements:
        element.prepare_for_track(track, is_training = is_training)

def step_elements(elements, track):
    for element in elements:
        car = element.car
        if not car.is_alive:
            continue

        action = element.choose_action()
        car.apply_action(
            action,
            turning_power = TURNING_POWER,
            allow_reverse = getattr(element, "allow_reverse", True),
        )
        car.update_position(track.mask)

        car.steps_without_progress += 1
        car.steps_taken += 1

        if car.check_for_collision(track.mask) or car.steps_without_progress > STALL_LIMIT:
            car.is_alive = False
            car.speed = 0.0
        else:
            car.checkpoint_check(track.checkpoints)

def all_elements_dead(elements):
    return all(not element.car.is_alive for element in elements)

def check_for_car_collisions(models, track):
    for model in models:
        for element in model.elements:
            if not element.car.is_alive:
                continue

            element.car.update_position(track.mask)
            element.car.steps_without_progress += 1
            element.car.steps_taken += 1

            if element.car.check_for_collision(track.mask) or element.car.steps_without_progress > 300:
                element.car.is_alive = False
                element.car.speed = 0 #freez instead of delete, so we can breed them after
            else:
                element.car.checkpoint_check(track.checkpoints)

def run_race_heat(duration, elements, track, screen, clock, label = ""):
    timer = duration
    while timer >= 0:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN:
                print(f"[Click @ {label}] {pygame.mouse.get_pos()}")

        step_elements(elements, track)
        if all_elements_dead(elements):
            break

        timer -= 1

        screen.fill("BLACK")
        track.draw(screen, show_checkpoints = True)
        for element in elements:
            if element.car.is_alive:
                element.car.draw(screen)
        pygame.display.flip()

        if not HEADLESS_FAST:
            clock.tick(FPS)

def print_gen_table(run_idx, gen_idx, track_name, gen_stats):
    print(f"\n--- Run {run_idx} | Gen {gen_idx}/{TOTAL_GENERATIONS} | Track: {track_name} ---")
    print(f"{'Model':<12} | {'BestFit':>9} | {'AvgFit':>9} | {'MaxLap':>6} | {'MaxCP':>6} | {'MaxStp':>6} | {'Pool':>6}")
    print("-" * 73)
    for row in gen_stats:
        print(
            f"{row['model']:<12} | "
            f"{row['best_fitness']:>9.2f} | "
            f"{row['avg_fitness']:>9.2f} | "
            f"{row['max_laps']:>6d} | "
            f"{row['max_cp']:>6d} | "
            f"{row.get('max_steps', 0):>6d} | "
            f"{row['breeding_pool']:>6d}"
        )

def run_final_race(models, final_track, screen, clock):
    contenders = []
    for model in models:
        best = model.get_best_element()
        if best is not None:
            best.prepare_for_track(final_track, is_training = False)
            contenders.append((model.name, best))

    if not contenders:
        return []

    print(f"\n=== FINAL RACE auf {final_track.name} ({len(contenders)} Modelle) ===")
    only_elements = [el for _, el in contenders]
    run_race_heat(STEPS, only_elements, final_track, screen, clock, label = "FinalRace")

    ranked = sorted(
        contenders,
        key = lambda item: (item[1].car.lap_count, item[1].car.checkpoint_reached, item[1].car.steps_taken),
        reverse = True,
    )

    results = []
    print(f"{'Rank':<5} | {'Model':<12} | {'Laps':>5} | {'CP':>5} | {'Steps':>6} | {'Alive':>5}")
    print("-" * 52)
    for rank, (model_name, el) in enumerate(ranked, start = 1):
        c = el.car
        results.append({
            "rank": rank,
            "model": model_name,
            "laps": c.lap_count,
            "checkpoints": c.checkpoint_reached,
            "steps": c.steps_taken,
            "alive": c.is_alive,
        })
        print(
            f"#{rank:<4} | {model_name:<12} | {c.lap_count:>5d} | "
            f"{c.checkpoint_reached:>5d} | {c.steps_taken:>6d} | {str(c.is_alive):>5}"
        )
    return results

def print_multi_run_summary(all_runs_data):
    summary = {}
    for run_record in all_runs_data:
        for entry in run_record["final_race"]:
            m = entry["model"]
            s = summary.setdefault(m, {"wins": 0, "runs": 0, "total_laps": 0, "total_cp": 0, "avg_rank": 0.0})
            s["runs"] += 1
            s["total_laps"] += entry["laps"]
            s["total_cp"] += entry["checkpoints"]
            s["avg_rank"] += entry["rank"]
            if entry["rank"] == 1:
                s["wins"] += 1

    print(f"\n==================== GESAMTSTATISTIK ({len(all_runs_data)} RUNS) ====================")
    print(f"{'Model':<12} | {'Wins':>5} | {'AvgRank':>7} | {'AvgLaps':>7} | {'AvgCP':>6}")
    print("-" * 52)
    for m, s in sorted(summary.items(), key = lambda kv: (-kv[1]["wins"], kv[1]["avg_rank"] / max(1, kv[1]["runs"]))):
        n = max(1, s["runs"])
        print(
            f"{m:<12} | {s['wins']:>5d} | {s['avg_rank'] / n:>7.2f} | "
            f"{s['total_laps'] / n:>7.2f} | {s['total_cp'] / n:>6.1f}"
        )

def save_stats_as_python(all_runs_data, path = STATS_PY_FILE):
    with open(path, "w", encoding = "utf-8") as f:
        f.write("# Automatisch erzeugte Python-Statistiken\n")
        f.write(f"ALL_RUNS_DATA = {repr(all_runs_data)}\n")
    print(f"\nPython-Statistiken gespeichert in: {os.path.abspath(path)}")

def main():
    screen = pygame.display.set_mode((WIDTH, HEIGHT), vsync = 1)
    pygame.display.set_caption("Multi-Model Neuroevolution & Final Race")
    clock = pygame.time.Clock()

    training_tracks = build_tracks(ACTIVE_TRACKS)
    final_track = load_FinalRace()
    all_runs_data = []

    for run_idx in range(1, TOTAL_RUNS + 1):
        models = build_models(ACTIVE_MODELS)
        first_track = training_tracks[0]
        for model in models:
            model.generate_population(first_track)

        run_history = {"run": run_idx, "generations": [], "final_race": []}

        for gen_idx in range(TOTAL_GENERATIONS):
            track = training_tracks[(gen_idx // GENERATIONS_PER_TRACK) % len(training_tracks)]
            for model in models:
                prepare_elements_for_track(model.elements, track, is_training = True)

            all_elements = [el for model in models for el in model.elements]
            run_race_heat(STEPS, all_elements, track, screen, clock, label = f"Run{run_idx}-Gen{gen_idx + 1}")

            gen_stats = []
            for model in models:
                stats = model.evolve(
                    track,
                    max_steps = STEPS,
                    training_tracks = training_tracks,
                    turning_power = TURNING_POWER,
                    stall_limit = STALL_LIMIT,
                )
                row = {"model": model.name, **stats}
                gen_stats.append(row)
                run_history["generations"].append({
                    "gen": gen_idx + 1,
                    "track": track.name,
                    **row,
                })

            print_gen_table(run_idx, gen_idx + 1, track.name, gen_stats)

        final_results = run_final_race(models, final_track, screen, clock)
        run_history["final_race"] = final_results
        all_runs_data.append(run_history)

    save_stats_as_python(all_runs_data)
    print_multi_run_summary(all_runs_data)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()