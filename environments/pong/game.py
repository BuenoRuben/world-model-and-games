"""Ricochet, jeu de raquettes binaire utilisable sans fenêtre."""

from random import Random

MOVES = {"up": -1, "idle": 0, "down": 1}


class Rally:
    """Simuler un échange sur une grille, à raison d'une commande par image."""

    def __init__(self, width=64, height=48, seed=42):
        """Préparer un générateur indépendant et lancer le premier échange."""
        if width < 16 or height < 16:
            raise ValueError("Terrain trop petit")
        self.width, self.height = width, height
        self.length = height // 5
        self.random = Random(seed)
        self.reset()

    def reset(self):
        """Centrer les raquettes et servir à une hauteur tirée au sort."""
        self.paddles = [(self.height - self.length) // 2] * 2
        self.x = self.width // 2 - 1
        self.y = self.random.randrange(self.height - 1)
        self.dx = self.random.choice((-1, 1))
        self.dy = self.random.choice((-1, 1))
        self.done = False
        return self.frame()

    def step(self, actions):
        """Avancer d'un pas et renvoyer les pixels et la fin éventuelle du point."""
        if self.done:
            raise RuntimeError("Appeler reset() avant le prochain échange")
        if len(actions) != 2 or any(a not in MOVES for a in actions):
            raise ValueError("Une commande valide est attendue par joueur")
        limit = self.height - self.length
        for i, action in enumerate(actions):
            self.paddles[i] = min(limit, max(0, self.paddles[i] + MOVES[action]))

        if not 0 <= self.y + self.dy <= self.height - 2:
            self.dy *= -1
        self.y += self.dy
        side = int(self.dx > 0)
        contact = self.width - 4 if side else 2
        top = self.paddles[side]
        if self.x == contact and top - 1 <= self.y < top + self.length:
            self.dx *= -1
            # Une frappe dirigée permet de choisir la pente du retour.
            self.dy = MOVES[actions[side]] or self.dy
        self.x += self.dx
        self.done = self.x in (0, self.width - 2)
        return self.frame(), self.done

    def frame(self):
        """Produire une image binaire sans score, en ordre ligne par ligne."""
        pixels = bytearray(self.width * self.height)
        for x, top in zip((1, self.width - 2), self.paddles):
            for y in range(top, top + self.length):
                pixels[y * self.width + x] = 1
        for row in (self.y, self.y + 1):
            start = row * self.width + self.x
            pixels[start:start + 2] = b"\x01\x01"
        return bytes(pixels)
