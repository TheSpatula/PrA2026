#sensors - work by raycasting

the breeding feels week, the gens dont get much better.
--> when one gets far, it can be that the next gen is dummer and wont reach as far as the previous did

implement :

    Elitism
    Random Immigrants
    Start-Variation

    make the fitness more inteligant
        this code rewards also for how far the car got tho the next checkpoint (only minor improvements)

        def generate_breeding_pool(elements, checkpoints):
            breeding_pool = []
            for element in elements:
                # Basis-Fitness durch geschaffte Checkpoints und Laps
                base_fitness = (element.car.lap_count * 25) + element.car.checkpoint_reached
                
                # ZUSATZ: Finde heraus, welcher Checkpoint als nächstes dran ist
                next_cp_index = element.car.checkpoint_reached % len(checkpoints)
                target_checkpoint = checkpoints[next_cp_index]
                
                # Berechne die Distanz vom Auto zum nächsten Checkpoint (Mittelpunkt des Rects)
                cp_center_x = target_checkpoint.rect.centerx
                cp_center_y = target_checkpoint.rect.centery
                distance = math.hypot(element.car.x - cp_center_x, element.car.y - cp_center_y)
                
                # Je kleiner die Distanz, desto höher der Bonus (wir skalieren das herunter, z.B. / 1000)
                # Wenn es nah am Checkpoint war, kriegt es einen kleinen Dezimal-Bonus (z.B. +0.5 Punkte)
                distance_bonus = max(0, 1.0 - (distance / 1000.0))
                
                total_fitness = base_fitness + distance_bonus
                
                # Füge das Auto entsprechend seiner Gesamt-Fitness in den Pool ein
                for _ in range(math.floor(max(0, total_fitness * 10))): # *10 damit die Nachkommastellen greifen
                    breeding_pool.append(element)
                    
            if not breeding_pool:
                print("Niemand hat Fortschritt erzielt! Starte neue Zufalls-Population...")
                breeding_pool = generate_population(N, HIDDEN_LAYER_NEURONS)
                
            return breeding_pool




TODO: 
    a way to keep the best element after the entire simulatuion finished, so we can let it race against the student car
    
Prompt used: 

Erstelle ein vollständiges Neuroevolutions-Modell ausschließlich in einer einzigen Datei namens `modell.py`.

Harte Randbedingungen:
1. Schreibe den gesamten Code ausschließlich in `modell.py`. Verändere KEINE anderen Dateien des Projekts (weder `Z_main_core.py`, `Z_car.py`, `Z_sensor.py`, `Z_tracks.py`, `Z_checkpoint.py`, `Z_utils.py` noch bestehende Hilfs- oder Statistikdateien).
2. Nutze ausschließlich die bereitgestellten Mittel und Abhängigkeiten (Python-Standardbibliothek, `numpy` falls installiert bzw. reines Python/`math`, `pygame` sowie die vorhandenen Klassen und Funktionen aus `Z_car.py`, `Z_sensor.py`, `Z_tracks.py`, `Z_checkpoint.py` und `Z_utils.py`). Keine externen Dateien nachladen oder schreiben und keine Netzwerkzugriffe einbauen.
3. Gib keine festen Vorgaben für die interne Architektur vor: Entwirf Netztopologie, Aktivierungsfunktionen, Fitnessfunktion, Selektion, Crossover, Mutation, Elitismus und ggf. Speziation/Diversität selbstständig und sinnvoll für dieses 2D-Rennspiel mit Raycast-Sensoren und Checkpoints.

Erwartete Schnittstelle & Outputs:
Das Modell muss sauber mit `Z_main_core.py` zusammenarbeiten und alle dort erwarteten Attribute, Methoden und Rückgabewerte liefern:
- Modell-Attribute: `name` (str), `elements` (Liste von Individuen/Elementen), `allow_reverse` (bool).
- Jedes Element in `self.elements` besitzt ein `car` (`Car`-Instanz), eine Methode `prepare_for_track(track, is_training=True)` (setzt `car.reset(...)` auf `track.start_pos` und `track.start_angle`, initialisiert/aktualisiert den Sensor und setzt ggf. track-spezifische Tracking-Variablen zurück) sowie `choose_action()` (gibt eine gültige `action_id` aus `0..5` bzw. `0..4` bei `allow_reverse=False` zurück, basierend auf `car.sensor.readings` und relevanten Fahrzuständen).
- Modell-Methoden:
  * `generate_population(track)`: Erzeugt die Startpopulation (`population_size` Elemente mit `Car`-Instanzen passend zu `ray_count` und `color`) und bereitet sie auf `track` vor.
  * `evolve(track, max_steps=..., training_tracks=..., turning_power=..., stall_limit=...)`: Bewertet die Population anhand einer klaren Fitnessfunktion, führt die Evolution zur nächsten Generation aus und gibt zwingend ein Dict mit genau diesen Schlüsseln zurück:
    - `"best_fitness"` (float)
    - `"avg_fitness"` (float)
    - `"max_laps"` (int)
    - `"max_cp"` (int)
    - `"max_steps"` (int)
    - `"breeding_pool"` (int)
  * `get_best_element()`: Gibt das beste Individuum (z. B. Elite / bestes Element der letzten Bewertung) für `run_final_race` zurück.

Prüfe vor der Ausgabe, dass alle Imports, Typen und Rückgabewerte widerspruchsfrei sind und keine Seiteneffekte außerhalb von `modell.py` entstehen.