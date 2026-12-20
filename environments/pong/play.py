"""Interface clavier de Ricochet. Le simulateur reste indépendant de Tk."""

from .game import Rally


def commands(keys):
    """Traduire les touches maintenues, avec priorité neutre en cas de conflit."""
    actions = []
    for up, down in (("z", "s"), ("up", "down")):
        direction = int(down in keys) - int(up in keys)
        actions.append(("up", "idle", "down")[direction + 1])
    return tuple(actions)


def play(config):
    """Afficher les images agrandies et avancer à fréquence fixe."""
    import tkinter as tk

    options = config["games"]["pong"]
    game = Rally(options["width"], options["height"], config["experiment"]["seed"])
    scale = options["scale"]
    interval = max(1, round(1000 / options["fps"]))
    root = tk.Tk()
    root.title("Ricochet")
    root.resizable(False, False)
    root.configure(bg="#101420")
    keys = set()
    paused = True

    def label(text, size=11):
        """Ajouter une ligne de texte hors de l'image du jeu."""
        widget = tk.Label(root, text=text, font=("Consolas", size, "bold"),
                          fg="#9debd9", bg="#101420")
        widget.pack(pady=10)
        return widget

    label("Z / S           R I C O C H E T           ↑ / ↓", 14)
    screen = tk.Label(root, bd=0, highlightthickness=1,
                      highlightbackground="#39475b")
    screen.pack(padx=18)
    status = label("Espace pour servir")
    header = f"P5\n{game.width} {game.height}\n255\n".encode()
    palette = bytes([0, 255] + [0] * 254)

    def draw(frame):
        """Agrandir les pixels binaires sans interpolation."""
        image = tk.PhotoImage(data=header + frame.translate(palette), format="PPM")
        screen.image = image.zoom(scale)
        screen.configure(image=screen.image)

    def press(event):
        """Gérer le service, la pause et la fermeture."""
        nonlocal paused
        key = event.keysym.lower()
        if key == "escape":
            root.destroy()
            return
        if key == "space" and key not in keys:
            if game.done:
                draw(game.reset())
            paused = not paused
            status.configure(text="Espace pour reprendre" if paused else
                             "Espace : pause     Échap : quitter")
        keys.add(key)

    def tick():
        """Afficher une transition par appel pendant l'échange."""
        nonlocal paused
        if not paused:
            frame, paused = game.step(commands(keys))
            draw(frame)
            if paused:
                status.configure(text="Fin de l’échange   ·   Espace pour servir")
        root.after(interval, tick)

    root.bind("<KeyPress>", press)
    root.bind("<KeyRelease>", lambda event: keys.discard(event.keysym.lower()))
    root.bind("<FocusOut>", lambda event: keys.clear())
    draw(game.frame())
    tick()
    root.mainloop()
