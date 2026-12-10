import pygame
import math
from Z_checkpoint import Checkpoint


class Track:
    def __init__(self, image_path, checkpoints, start_pos = (50, 479), start_angle = 0, name = ""):
        self.name = name or image_path
        self.image = pygame.image.load(image_path).convert_alpha()
        self.mask = pygame.mask.from_surface(self.image)
        self.checkpoints = checkpoints
        self.start_pos = start_pos
        self.start_angle = start_angle

    def draw(self, screen, show_checkpoints = False):
        if show_checkpoints:
            for checkpoint in self.checkpoints:
                checkpoint.draw(screen)
        screen.blit(self.image, (0, 0))


def load_track_1():
    checkpoints = [
        Checkpoint(15, 381, 120, 20, 1), Checkpoint(4, 260, 120, 20, 2), 
        Checkpoint(4, 140, 120, 20, 3), Checkpoint(120, 20, 20, 120, 4), 
        Checkpoint(244, 20, 20, 120, 5), Checkpoint(360, 14, 20, 120, 6),
        Checkpoint(480, 24, 20, 120, 7), Checkpoint(610, 24, 20, 120, 8), 
        Checkpoint(740, 24, 20, 120, 9), Checkpoint(878, 21, 20, 130, 10), 
        Checkpoint(880, 127, 150, 20, 11), Checkpoint(870, 180, 160, 20, 12), 
        Checkpoint(880, 187, 20, 120, 13), Checkpoint(740, 197, 20, 100, 14), 
        Checkpoint(600, 195, 20, 100, 15), Checkpoint(470, 198, 20, 100, 16), 
        Checkpoint(330, 200, 20, 120, 17), Checkpoint(183, 290, 170, 20, 18), 
        Checkpoint(183, 336, 170, 20, 19), Checkpoint(330, 349, 20, 120, 20), 
        Checkpoint(470, 360, 20, 120, 21), Checkpoint(600, 355, 20, 120, 22), 
        Checkpoint(740, 356, 20, 120, 23), Checkpoint(880, 373, 20, 130, 24),
        Checkpoint(930, 480, 130, 20, 25), Checkpoint(930, 570, 130, 20, 26), 
        Checkpoint(893, 585, 20, 100, 27), Checkpoint(755, 510, 20, 120, 28), 
        Checkpoint(650, 560, 20, 120, 29), Checkpoint(532, 498, 20, 120, 30), 
        Checkpoint(415, 572, 20, 120, 31), Checkpoint(280, 600, 20, 100, 32), 
        Checkpoint(130, 613, 20, 100, 33), Checkpoint(10, 591, 130, 20, 34), 
        Checkpoint(10, 500, 100, 20, 35), 
    ]
    return Track("assets/Z_RaceTrack1.png", checkpoints, start_pos = (70, 479), start_angle = 0, name = "Z_RaceTrack1")

def load_track_2():
    checkpoints = [
        Checkpoint(150, 335, 120, 20, 1), Checkpoint(94, 266, 120, 20, 2), 
        Checkpoint(42, 180, 120, 20, 3), Checkpoint(46, 119, 75, 20, 4), 
        Checkpoint(116, 21, 20, 120, 5), Checkpoint(210, 85, 20, 120, 6), 
        Checkpoint(305, 140, 20, 120, 7), Checkpoint(375, 50, 20, 150, 8), 
        Checkpoint(440, 155, 20, 130, 9), Checkpoint(492, 231, 20, 120, 10), 
        Checkpoint(547, 152, 20, 120, 11), Checkpoint(608, 207, 20, 120, 12), 
        Checkpoint(623, 214, 120, 20, 13), Checkpoint(686, 86, 20, 90, 14), 
        Checkpoint(777, 82, 20, 120, 15), Checkpoint(870, 103, 20, 120, 16), 
        Checkpoint(890, 214, 120, 20, 17), Checkpoint(904, 310, 120, 20, 18), 
        Checkpoint(856, 393, 120, 20, 19), Checkpoint(800, 457, 120, 20, 20), 
        Checkpoint(751, 520, 120, 20, 21), Checkpoint(740, 533, 20, 120, 22), 
        Checkpoint(672, 500, 20, 120, 23), Checkpoint(600, 500, 20, 120, 24), 
        Checkpoint(530, 500, 20, 120, 25), Checkpoint(440, 500, 20, 120, 26), 
        Checkpoint(340, 500, 20, 120, 27), Checkpoint(250, 520, 20, 120, 28), 
        Checkpoint(200, 490, 20, 120, 29), Checkpoint(100, 490, 160, 20, 30), 
        
    ]
    return Track("assets/Z_RaceTrack2.png", checkpoints, start_pos = (210, 440), start_angle = math.pi / 6, name = "Z_RaceTrack2")

def load_track_3():
    checkpoints = [
        Checkpoint(600, 510, 20, 190, 1), Checkpoint(740, 510, 20, 190, 2), 
        Checkpoint(880, 510, 20, 190, 3), Checkpoint(1005, 510, 20, 190, 4), 
        Checkpoint(1005, 500, 120, 20, 5), Checkpoint(1005, 400, 120, 20, 6), 
        Checkpoint(1005, 45, 20, 400, 7), Checkpoint(880, 45, 20, 400, 8), 
        Checkpoint(740, 45, 20, 400, 9), Checkpoint(600, 45, 20, 400, 10), 
        Checkpoint(491, 45, 20, 400, 11), Checkpoint(320, 45, 20, 400, 12), 
        Checkpoint(186, 45, 20, 400, 13),  Checkpoint(5, 400, 185, 20, 14), 
        Checkpoint(5, 500, 185, 20, 15), Checkpoint(185, 510, 20, 190, 16), 
        Checkpoint(320, 510, 20, 190, 17), Checkpoint(460, 510, 20, 190, 18), 
    ]
    return Track("assets/Z_RaceTrack3.png", checkpoints, start_pos = (550, 625), start_angle = math.pi / 2, name = "Z_RaceTrack3")

def load_FinalRace():
    checkpoints = [
        Checkpoint(360, 615, 25, 110, 1),
        Checkpoint(540, 610, 25, 110, 2),
        Checkpoint(720, 615, 25, 110, 3),
        Checkpoint(890, 560, 25, 120, 4),
        Checkpoint(965, 420, 120, 25, 5),
        Checkpoint(920, 280, 120, 25, 6),
        Checkpoint(760, 250, 25, 120, 7),
        Checkpoint(630, 310, 110, 25, 8),
        Checkpoint(550, 170, 110, 25, 9),
        Checkpoint(430, 290, 110, 25, 10),
        Checkpoint(340, 160, 110, 25, 11),
        Checkpoint(220, 280, 110, 25, 12),
        Checkpoint(110, 330, 110, 25, 13),
        Checkpoint(45, 470, 110, 25, 14),
        Checkpoint(115, 615, 25, 110, 15),
    ]
    return Track("assets/Z_FinalRaceTrack.png", checkpoints, start_pos = (200, 650), start_angle = 0, name = "Z_FinalRaceTrack")