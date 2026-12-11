import pygame
import math
from Z_sensor import Sensor

class Car:
    def __init__(self, x, y, w = 15, h = 30, ray_count = 7, ray_length = 150, color = "WHITE"):
        self.w = w
        self.h = h
        self.color = color
        self.surf = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        self.surf.fill(self.color)

        self.acceleration = 0.2
        self.max_speed = 5
        self.friction = 0.05

        self.sensor = Sensor(self, ray_count, ray_length)
        self.reset(x, y, angle = 0, color = color)

    def reset(self, x, y, angle = 0, color=None):
        self.x = float(x)
        self.y = float(y)
        self.angle = float(angle)
        if color is not None:
            self.color = color
            self.surf.fill(self.color)

        self.rect = self.surf.get_rect(center = (self.x, self.y))
        self.speed = 0.0

        self.checkpoint_reached = 0
        self.lap_count = 0
        self.reverse_hits = 0
        self.steps_without_progress = 0
        self.steps_taken = 0
        self.steps_at_last_checkpoint = 0
        self.is_alive = True

    def apply_action(self, action_id, turning_power = 1.0, allow_reverse = True):
        turn_delta = 0.03 * self.speed / max(0.01, turning_power)
        if action_id == 0:
            self.speed += self.acceleration
        elif action_id == 1:
            self.speed += self.acceleration
            self.angle -= turn_delta
        elif action_id == 2:
            self.speed += self.acceleration
            self.angle += turn_delta
        elif action_id == 3:
            self.angle -= turn_delta
        elif action_id == 4:
            self.angle += turn_delta
        elif action_id == 5:
            if allow_reverse:
                self.speed -= self.acceleration * 1.2
            else:
                self.speed = max(0.0, self.speed - self.acceleration * 1.2)

    def update_position(self, track_mask):
        self.x += self.speed * math.sin(self.angle) # always apply self.speed to the player
        self.y -= self.speed * math.cos(self.angle) # same but for y
        self.rect = self.surf.get_rect(center = (self.x, self.y))

        if self.speed > self.max_speed: # enforce a max speed
            self.speed = self.max_speed
        elif self.speed < -self.max_speed: # enforce a max speed
            self.speed = -self.max_speed

        if self.speed > 0: # slow down the car
            self.speed -= self.friction
        elif self.speed < 0: 
            self.speed += self.friction

        if abs(self.speed) < self.friction: #special check to make sure car doesnt slowly drift away
            self.speed = 0.0

        self.sensor.update(track_mask)

    def draw(self, screen): 
        rotated = pygame.transform.rotozoom(self.surf, -math.degrees(self.angle), 1)
        rect = rotated.get_rect(center = (self.x, self.y))
        screen.blit(rotated, rect)
        #self.sensor.draw(screen)

    def check_for_collision(self, track_mask):
        w_img, h_img = track_mask.get_size()
        if self.x < 0 or self.y < 0 or self.x >= w_img or self.y >= h_img:
            return True

        rotated = pygame.transform.rotozoom(self.surf, -math.degrees(self.angle), 1)
        rect = rotated.get_rect(center = (self.x, self.y))
        car_mask = pygame.mask.from_surface(rotated)
        return track_mask.overlap(car_mask, rect.topleft) is not None

    def checkpoint_check(self, checkpoints):
        total_checkpoints = len(checkpoints)
        if total_checkpoints == 0:
            return
        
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