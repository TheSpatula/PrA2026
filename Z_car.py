import pygame
import math
from Z_sensor import Sensor

class Car:
    def __init__(self, x, y, w, h, ray_count = 7):
        self.color = "WHITE"

        self.x = x - w / 2
        self.y = y - h / 2
        self.w = w
        self.h = h
        self.surf = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        self.surf.fill(self.color)

        self.rect = self.surf.get_rect(center=(self.x, self.y))

        self.speed = 0
        self.acceleration = 0.2
        self.max_speed = 5
        self.friction = 0.05

        self.angle = 0

        self.sensor = Sensor(self, ray_count = ray_count)

        # Neutral race components available to any model
        self.checkpoint_reached = 0
        self.lap_count = 0
        self.reverse_hits = 0

        self.steps_without_progress = 0
        self.steps_taken = 0
        self.steps_at_last_checkpoint = 0
        self.is_alive = True


    
    def update_position(self, track_mask):
        self.x += self.speed * math.sin(self.angle) # always apply self.speed to the player
        self.y -= self.speed * math.cos(self.angle) # same but for y

        self.rect = self.surf.get_rect(center = (self.x, self.y))

        if self.speed > self.max_speed: ## enforce a max speed
            self.speed = self.max_speed

        if self.speed < -self.max_speed: ## enforce a max speed
            self.speed = -self.max_speed

        if self.speed > 0: #slow down the car
            self.speed -= self.friction

        if self.speed < 0: #slow down the car
            self.speed += self.friction

        if abs(self.speed) < self.friction: #special check to make sure car doesnt slowly drift away
            self.speed = 0

        self.sensor.update(track_mask)

    def draw(self, screen): 
        rotated = pygame.transform.rotozoom(self.surf, -math.degrees(self.angle), 1)
        rect = rotated.get_rect(center = (self.x, self.y))
        screen.blit(rotated, rect)
        #self.sensor.draw(screen)

    def check_for_collision(self, track_mask):
        rotated = pygame.transform.rotozoom(self.surf, -math.degrees(self.angle), 1)
        rect = rotated.get_rect(center=(self.x, self.y))
        car_mask = pygame.mask.from_surface(rotated)

        if track_mask.overlap(car_mask, rect.topleft) is not None:
            return True
        return False

    def checkpoint_check(self, checkpoints):
        total_checkpoints = len(checkpoints)
        for checkpoint in checkpoints:
            if self.rect.colliderect(checkpoint.rect):
                if checkpoint.id == 1 and self.checkpoint_reached == total_checkpoints:
                    self.lap_count += 1
                    self.checkpoint_reached = 1
                    self.steps_without_progress = 0
                    self.steps_at_last_checkpoint = self.steps_taken
                elif checkpoint.id == self.checkpoint_reached + 1:
                    self.checkpoint_reached = checkpoint.id
                    self.steps_without_progress = 0
                    self.steps_at_last_checkpoint = self.steps_taken
                elif checkpoint.id < self.checkpoint_reached or (
                    self.checkpoint_reached == 1 and checkpoint.id == total_checkpoints
                ):
                    self.reverse_hits += 1
                    self.is_alive = False
                    self.speed = 0
                    return