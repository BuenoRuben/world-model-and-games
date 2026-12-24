"""Comparaison synchronisée des originaux et des reconstructions dans Pygame."""

from pathlib import Path

import pygame

from utils.affichage import surface_image
from utils.evaluer_autoencodeur import mesurer_reconstruction
from utils.navigation import Navigation
from utils.visualisation_ae import (
    PARTITIONS, SourceAE, colorer_erreurs, reconstruire,
)


FOND = "#0C1320"
PANNEAU = "#162338"
CLAIR = "#EFF5FF"
GRIS = "#A6B8D1"
MENTHE = "#68E5CC"
BLEU = "#95BAFF"


class Visionneuse:
    """Conserver le pas, la sélection temporelle et les commandes de lecture."""

    def __init__(self, source, nom, split, episode, fps):
        """Ouvrir en pause sur la dernière image de la première fenêtre demandée."""
        self.source = source
        self.police = pygame.font.SysFont("segoeui,dejavusans", 16)
        self.gras = pygame.font.SysFont("segoeui,dejavusans", 17, bold=True)
        self.mode = "Brut"
        self.gain = 1
        self.nav = Navigation(1100, 620, fps)
        self.actions = {}
        self.menu = None
        self.saisie = None
        self.alerte = ""
        self.decalage = 0
        self.ouvrir(nom, split, episode)

    def ouvrir(self, nom, split, episode, source=None):
        """Conserver la vue précédente en cas de modèle ou partition incompatible."""
        source = source or self.source
        modele, donnees = source.ouvrir(nom, split)
        images, sorties = reconstruire(modele, donnees, episode, source.taille)
        self.source = source
        self.modele, self.donnees = modele, donnees
        self.nom, self.split = nom, split
        self.monochrome = (donnees.forme_image[0] == 1 and donnees.pixel_min == 0
                           and donnees.pixel_max == 1)
        self.binaire = self.monochrome  # B affiche les gris de la sortie brute
        self.selection = donnees.longueur_historique - 1
        self.changer_episode(episode, (images, sorties))

    def changer_episode(self, numero, contenu=None):
        """Repartir du début et conserver la position choisie dans l’historique."""
        self.images, self.sorties = contenu or reconstruire(
            self.modele, self.donnees, numero, self.source.taille
        )
        self.cle_vue = None
        self.episode = numero
        self.pas = 0
        self.pause = True
        self.temps = 0.
        self.decalage = max(0, self.selection - 2)

    def avancer(self, secondes):
        """Enchaîner les épisodes sans franchir la fin de la partition."""
        if self.pause:
            self.temps = 0.
            return
        self.temps += secondes * self.nav.fps
        if self.temps >= 1:
            self.temps -= 1
            if self.pas + 1 < len(self.images):
                self.pas += 1
            elif self.episode < len(self.donnees.episodes):
                self.changer_episode(self.episode + 1)
                self.pause = False
            else:
                self.pause = True

    def texte(self, texte, x, y, couleur=CLAIR, gras=False, largeur=None):
        """Aligner verticalement une légende et limiter les noms longs."""
        police = self.gras if gras else self.police
        if largeur and police.size(texte)[0] > largeur:
            while texte and police.size(texte + "…")[0] > largeur:
                texte = texte[:-1]
            texte += "…"
        surface = police.render(texte, True, couleur)
        self.ecran.blit(surface, surface.get_rect(midleft=(x, y)))

    def bouton(self, rect, texte, action, actif=False):
        """Associer une action à sa zone visible."""
        rect = pygame.Rect(rect)
        survol = rect.collidepoint(pygame.mouse.get_pos())
        fond = "#2D445E" if survol else PANNEAU
        pygame.draw.rect(self.ecran, MENTHE if actif else fond, rect, border_radius=6)
        self.texte(texte, rect.x + 10, rect.centery, FOND if actif else CLAIR,
                   largeur=rect.w - (38 if action in ("modele", "split") else 18))
        if action in ("avant", "apres"):
            x, y = rect.center
            sens = 1 if action == "apres" else -1
            pygame.draw.polygon(self.ecran, CLAIR,
                                [(x+6*sens, y), (x-4*sens, y-7), (x-4*sens, y+7)])
        if action in ("modele", "split"):
            x, y = rect.right - 18, rect.centery
            pygame.draw.polygon(self.ecran, GRIS, [(x-5, y-2), (x+5, y-2), (x, y+3)])
        self.actions[action] = rect

    def image(self, pixels, cadre):
        """Centrer l’image en gardant ses proportions et ses pixels nets."""
        surface = surface_image(pixels.numpy())
        rect = surface.get_rect().fit(cadre)
        pygame.draw.rect(self.ecran, "#050910", cadre, border_radius=5)
        self.ecran.blit(pygame.transform.scale(surface, rect.size), rect)

    def colonne(self, x, largeur, titre, couleur, serie):
        """Mettre l’image sélectionnée en avant et aligner la série chronologique."""
        h = self.ecran.get_height()
        n = len(serie)
        self.texte(titre, x, 86, couleur, True)
        self.texte(self.instant(self.selection), x + largeur - 54, 86, couleur, True)
        self.image(serie[self.selection], pygame.Rect(x, 106, largeur, h - 361))
        visible = max(1, largeur // 104)
        self.decalage = min(self.decalage, max(0, n - visible))
        y = h - 242
        fin = min(n, self.decalage + visible)
        for position, i in enumerate(range(self.decalage, fin)):
            cadre = pygame.Rect(x + 2 + position * 104, y, 92, 63)
            self.image(serie[i], cadre)
            teinte = couleur if i == self.selection else GRIS
            if i == self.selection:
                pygame.draw.rect(self.ecran, couleur, cadre.inflate(6, 6), 2, 4)
            self.texte(self.instant(i), cadre.x + 30, cadre.bottom + 14, teinte)
            self.actions[("image", i, x)] = cadre

    def instant(self, indice):
        """Nommer chaque position temporelle depuis la fin de la fenêtre."""
        age = self.donnees.longueur_historique - 1 - indice
        return f"t−{age}" if age else "t"

    def actualiser(self):
        """Recalculer les diagnostics uniquement quand la sélection change."""
        cle = self.pas, self.selection, self.mode, self.gain, self.binaire
        if self.cle_vue == cle:
            return
        original, prediction = self.images[self.pas], self.sorties[self.pas]
        self.rendu = colorer_erreurs(original, prediction, self.mode,
                                     self.gain, self.binaire)
        self.mesures = []
        for indice in (self.selection, slice(None)):
            valeurs = mesurer_reconstruction(prediction[indice], original[indice])
            textes = []
            for nom in ("mae", "mse", "bce"):
                valeur = valeurs[nom]
                nombre = "N/D" if valeur is None else f"{valeur:.5f}"
                textes.append(f"{nom.upper()} {nombre}")
            self.mesures.append("    ".join(textes))
        self.cle_vue = cle

    def diagnostics(self, largeur, hauteur):
        """Afficher les deux niveaux de mesure et les réglages de la vue."""
        droite = 42 + largeur
        self.texte("Image", 22, hauteur - 139, MENTHE, True)
        self.texte(self.mesures[0], 91, hauteur - 139)
        self.texte("Historique", droite, hauteur - 139, BLEU, True)
        self.texte(self.mesures[1], droite + 100, hauteur - 139)
        self.bouton((droite + 149, 70, 133, 31), f"E   {self.mode}", "erreurs",
                    self.mode != "Brut")
        if self.mode != "Brut":
            self.bouton((droite + 290, 70, 83, 31), f"A   ×{self.gain}", "gain")
        if self.monochrome and self.mode != "Carte":
            self.bouton((136, 70, 227, 31), "B   Seuil de sortie à 0,5", "seuil",
                        self.binaire)

    def dessiner(self, ecran):
        """Recomposer les deux colonnes et la barre de lecture après navigation."""
        self.actualiser()
        self.ecran = ecran
        w, h = ecran.get_size()
        self.actions.clear()
        ecran.fill(FOND)
        self.texte(self.source.jeu.upper(), 22, 32, MENTHE, True, 110)
        self.bouton((140, 14, 242, 36), self.nom, "modele")
        self.bouton((392, 14, 165, 36), self.split, "split")
        mode = "Conjoint" if len(self.modele.forme_entree) == 4 else "Séparé"
        self.texte(f"{mode}  ·  Latent {self.modele.dimension_latente}",
                   576, 32, GRIS)
        pygame.draw.line(ecran, "#30415A", (22, 62), (w - 22, 62))
        largeur = (w - 64) // 2
        self.colonne(22, largeur, "Original", MENTHE, self.images[self.pas])
        self.colonne(42 + largeur, largeur, "Reconstruction", BLEU,
                     self.rendu)
        self.diagnostics(largeur, h)
        self.bouton((w - 120, 14, 98, 36), "TOML…", "config")
        self.commandes(w, h)
        if self.menu:
            self.liste(h)
        if self.alerte:
            pygame.draw.rect(ecran, "#602D38", (16, 62, w - 32, 42), border_radius=6)
            self.texte(self.alerte, 26, 83, largeur=w - 52)

    def commandes(self, w, h):
        """Dessiner les boutons, le curseur et les champs numériques du replay."""
        nav = self.nav
        y = h - 114
        nav.barre_progression = pygame.Rect(24, y, w - 48, 6)
        fraction = self.pas / max(1, len(self.images) - 1)
        x = round((w - 48) * fraction)
        pygame.draw.rect(self.ecran, "#354967", nav.barre_progression, border_radius=3)
        pygame.draw.rect(self.ecran, MENTHE, (24, y, x, 6))
        pygame.draw.circle(self.ecran, MENTHE, (24 + x, y + 3), 8)
        y += 22
        self.bouton((22, y, 40, 35), "", "avant")
        self.bouton((68, y, 90, 35), "Lire" if self.pause else "Pause", "pause", True)
        self.bouton((164, y, 40, 35), "", "apres")
        self.texte(f"Pas {self.pas + 1} / {len(self.images)}", 220, y + 17, GRIS)
        self.bouton((370, y, 36, 35), "‹", "precedent")
        numero = self.saisie + "|" if self.saisie is not None else str(self.episode)
        self.bouton((412, y, 198, 35),
                    f"Épisode {numero} / {len(self.donnees.episodes)}", "episode")
        self.bouton((616, y, 36, 35), "›", "suivant")
        nav.ralentir = pygame.Rect(w - 209, y, 36, 35)
        nav.encadre_cadence = pygame.Rect(w - 167, y, 104, 35)
        nav.accelerer = pygame.Rect(w - 57, y, 36, 35)
        valeur = nav.saisie + "|" if nav.saisie is not None else str(nav.fps)
        self.bouton(nav.ralentir, "−", "moins")
        self.bouton(nav.encadre_cadence, valeur + " FPS", "fps")
        self.bouton(nav.accelerer, "+", "plus")
        ligne = self.donnees.episodes[self.episode - 1]
        info = f"{ligne['fichier']}   ·   Graine {ligne['graine']}"
        self.texte(info, 22, h - 27, GRIS, largeur=w - 610)
        self.texte("Espace  Lecture    Flèches  Pas / épisode    Molette  Historique",
                   w - 580, h - 27, GRIS)

    def liste(self, hauteur):
        """Présenter les modèles ou partitions dans une liste défilante."""
        options = self.source.noms if self.menu == "modele" else PARTITIONS
        rect = self.actions[self.menu]
        nombre = max(1, (hauteur - 80) // 38)
        self.premier = max(0, min(self.premier, len(options) - nombre))
        self.actions.clear()
        for i, nom in enumerate(options[self.premier:self.premier + nombre]):
            self.bouton((rect.x, 54 + 38 * i, 320, 38), nom, ("choix", nom),
                        nom == (self.nom if self.menu == "modele" else self.split))

    def valider(self):
        """Valider le numéro d’épisode sans perdre le pas en cas d’erreur."""
        valeur, self.saisie = self.saisie, None
        if valeur:
            self.changer_episode(int(valeur))

    def choisir_config(self):
        """Remplacer la session après ouverture réussie d’un autre TOML."""
        try:
            from tkinter import Tk, filedialog
        except ImportError as erreur:
            raise RuntimeError("Tk indisponible. Utiliser --config.") from erreur
        fenetre = Tk()
        try:
            fenetre.withdraw()
            chemin = filedialog.askopenfilename(
                parent=fenetre, title="Ouvrir une configuration",
                filetypes=[("Configuration TOML", "*.toml")],
            )
        finally:
            fenetre.destroy()
        if chemin:
            source = SourceAE(Path(chemin))
            self.ouvrir(source.nom, self.split, 1, source)
            pygame.display.set_caption(f"Reconstructions AE · {source.dossier.name}")

    def action(self, cle):
        """Interpréter de la même façon les boutons et les raccourcis."""
        if cle == "erreurs":
            self.mode = {"Brut": "Erreurs", "Erreurs": "Carte", "Carte": "Brut"}[
                self.mode
            ]
            return
        if cle == "gain":
            if self.mode != "Brut":
                self.gain = {1: 5, 5: 10, 10: 1}[self.gain]
            return
        if cle == "seuil":
            if self.monochrome and self.mode != "Carte":
                self.binaire = not self.binaire
            return
        if cle == "pause":
            self.pause = not self.pause
            return
        self.pause = True
        if cle == "config":
            self.choisir_config()
        elif cle in ("avant", "apres"):
            pas = self.pas + (1 if cle == "apres" else -1)
            self.pas = max(0, min(len(self.images) - 1, pas))
        elif cle in ("precedent", "suivant"):
            numero = self.episode + (1 if cle == "suivant" else -1)
            if 1 <= numero <= len(self.donnees.episodes):
                self.changer_episode(numero)
        elif cle == "episode":
            self.saisie = ""
        elif cle in ("modele", "split"):
            self.menu, self.premier = cle, 0
        elif isinstance(cle, tuple) and cle[0] == "image":
            self.selection = cle[1]
        elif isinstance(cle, tuple) and cle[0] == "choix":
            menu, self.menu = self.menu, None
            if menu == "modele":
                self.ouvrir(cle[1], self.split, self.episode)
            else:
                self.ouvrir(self.nom, cle[1], 1)

    def traiter(self, ev):
        """Traiter la saisie, le défilement, le déplacement et la fermeture."""
        if ev.type == pygame.QUIT:
            return False
        clic = ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1
        touche = ev.key if ev.type == pygame.KEYDOWN else None
        if clic or touche is not None:
            self.alerte = ""
        if self.menu:
            if ev.type == pygame.MOUSEWHEEL:
                self.premier -= ev.y
            elif touche == pygame.K_ESCAPE:
                self.menu = None
            elif clic:
                for cle, rect in self.actions.items():
                    if isinstance(cle, tuple) and rect.collidepoint(ev.pos):
                        self.action(cle)
                        break
                self.menu = None
            return True
        if self.saisie is not None:
            if ev.type == pygame.TEXTINPUT:
                self.saisie += "".join(c for c in ev.text if c in "0123456789")
                self.saisie = self.saisie[:8]
            if touche in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.valider()
            elif touche == pygame.K_ESCAPE or ev.type == pygame.WINDOWFOCUSLOST:
                self.saisie = None
            elif touche == pygame.K_BACKSPACE:
                self.saisie = self.saisie[:-1]
            elif clic:
                self.valider()
            return True
        if self.nav.changer_cadence(ev):
            self.nav.fps = min(self.nav.fps, 9999)
            return True
        cible = self.nav.positionner(ev, len(self.images))
        if cible is not None:
            self.pas, self.pause = cible, True
        elif clic:
            for cle, rect in self.actions.items():
                if rect.collidepoint(ev.pos):
                    self.action(cle)
                    break
        elif ev.type == pygame.MOUSEWHEEL:
            self.decalage = max(0, self.decalage - ev.y)
        elif touche == pygame.K_ESCAPE:
            return False
        elif touche is not None:
            raccourcis = {pygame.K_SPACE: "pause", pygame.K_LEFT: "avant",
                          pygame.K_RIGHT: "apres", pygame.K_UP: "precedent",
                          pygame.K_DOWN: "suivant", pygame.K_e: "erreurs",
                          pygame.K_a: "gain", pygame.K_b: "seuil"}
            if touche in raccourcis:
                self.action(raccourcis[touche])
        return True
