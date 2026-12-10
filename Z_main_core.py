import pygame
import sys
from Z_tracks import load_track_1, load_track_2, load_track_3, load_FinalRace
from Z_model_DW_nn import DWNNModel

pygame.init()

WIDTH, HEIGHT = 1080, 720
TURNING_POWER = 1 #default was 2.5
FPS = 60
N_PER_MODEL = 300
STEPS = 2000
GENERATIONS_PER_TRACK = 2
TOTAL_GENERATIONS = 30

# choose which models should race/train together
ACTIVE_MODELS = ["DW"]
ACTIVE_TRACKS = ["track1", "track2", "track3"]

def build_models(choices):
    models = []
    for choice in choices:
        if choice == "DW":
            models.append(DWNNModel(population_size = N_PER_MODEL, hidden_neurons=15, color="WHITE"))
        elif choice == "second":
            raise NotImplementedError("Create model_second.py and append SecondModel(population_size=N_PER_MODEL) here.")
        else:
            raise ValueError(f"Unknown model choice: {choice}")
    if not models:
        raise ValueError("ACTIVE_MODELS cannot be empty.")
    return models

def build_tracks(choices):
    tracks = []
    for choice in choices:
        if choice == "track1":
            tracks.append(load_track_1())
        elif choice == "track2":
            tracks.append(load_track_2())
        elif choice == "track3":
            tracks.append(load_track_3())
        elif choice == "final":
            tracks.append(load_FinalRace())
        else:
            raise ValueError(f"Unknown track choice: {choice}")
    if not tracks:
        raise ValueError("ACTIVE_TRACKS cannot be empty.")
    return tracks

def prepare_elements_for_track(models, track, spatial_jitter = False):
    for model in models:
        for element in model.elements:
            element.reset_for_track(track, spatial_jitter)

def update_all_cars(models):
    for model in models:
        for element in model.elements:
            if not element.car.is_alive:
                continue
            match element.choose_game_input():
                case 0:
                    element.car.speed += element.car.acceleration
                case 1:
                    element.car.speed += element.car.acceleration
                    element.car.angle -= 0.03 * element.car.speed / TURNING_POWER
                case 2:
                    element.car.speed += element.car.acceleration
                    element.car.angle += 0.03 * element.car.speed / TURNING_POWER
                case 3:
                    element.car.angle -= 0.03 * element.car.speed / TURNING_POWER
                case 4:
                    element.car.angle += 0.03 * element.car.speed / TURNING_POWER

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

def all_cars_dead(models):
    return all(
        not element.car.is_alive
        for model in models
        for element in model.elements
    )

def train(duration, models, track, screen, clock):
    timer = duration
    running = True
    while running:
        if timer < 0:
            running = False

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        #checking for coordinates
            if event.type == pygame.MOUSEBUTTONDOWN:
                print(pygame.mouse.get_pos())

        update_all_cars(models)
        check_for_car_collisions(models, track)

        if all_cars_dead(models):
            running = False

        timer -= 1

        screen.fill("BLACK")
        track.draw(screen, show_checkpoints = True)
        for model in models:
            for element in model.elements:
                if element.car.is_alive:
                    element.car.draw(screen)
        pygame.display.flip()

        clock.tick(FPS)

def main():
    screen = pygame.display.set_mode((WIDTH, HEIGHT), vsync=1)
    pygame.display.set_caption("Multi-Model Race & Training")
    clock = pygame.time.Clock()

    tracks = build_tracks(ACTIVE_TRACKS)
    models = build_models(ACTIVE_MODELS)

    current_track = tracks[0]
    for model in models:
        model.elements = model.generate_population(current_track)

    for gen_idx in range(TOTAL_GENERATIONS):
        track = tracks[(gen_idx // GENERATIONS_PER_TRACK) % len(tracks)]

        prepare_elements_for_track(models, track) # Reset car position/state for the active track while keeping trained weights

        train(STEPS, models, track, screen, clock)
        for model in models:
            model.elements = model.evolve_population(model.elements, track, max_steps = STEPS)

        print(
            f"[{track.name}] Gen {gen_idx + 1}/{TOTAL_GENERATIONS} "
            f"(Block {(gen_idx % GENERATIONS_PER_TRACK) + 1}/{GENERATIONS_PER_TRACK})"
        ) 

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()