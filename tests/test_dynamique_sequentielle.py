"""Vérifier RNN, GRU et Transformer, de la lecture de l'historique au lanceur."""

from unittest.mock import patch

import pytest
import torch
from torch import nn

from models.autoencoders import AutoencodeurConvolutif
from models.chargement import charger_world_model
from models.dynamiques import MLP
from models.world_model import WorldModel
from scripts.entrainer import entrainer
from tests.test_lanceur_dynamique import regler
from utils.custom.gatel0rd import GateL0RD
from utils.custom.rnn import GRU, RNN
from utils.custom.transformer import Transformer
from utils.simulation import Simulation

# Une cellule de PyTorch calcule un seul élément : référence indépendante de la couche.
CELLULES = [(RNN, nn.RNNCell), (GRU, nn.GRUCell)]


@pytest.mark.parametrize("classe", [MLP, RNN, GRU, GateL0RD, Transformer])
def test_un_latent_par_fenetre(classe):
    """Les trois pixels successifs occupent les trois premières coordonnées de z."""
    bloc = dict(canaux=[], kernel_size=[], stride=[], padding=[], activation=[])
    ae = AutoencodeurConvolutif((1, 1, 1), dict(
        architecture="conv", encodage="conjoint", dimension_latente=64,
        encodeur=bloc, decodeur=bloc,
    ), 3)
    for couche in ae.encodeur.modules():
        if isinstance(couche, nn.Linear):
            nn.init.eye_(couche.weight)
            nn.init.zeros_(couche.bias)
    options = {}
    if classe is MLP:
        options["config"] = dict(architecture="mlp", mlp=dict(
            dimensions_cachees=[], activation=[],
        ))
    dynamique = classe(64, 3, 1, "conjoint", **options)
    modele = WorldModel(ae, dynamique).eval()
    pixels = torch.arange(12).reshape(4, 3).float() / 12
    attendu = torch.zeros(4, 64)
    attendu[:, :3] = pixels
    with patch.object(dynamique, "avancer", wraps=dynamique.avancer) as avancer:
        modele(pixels.reshape(4, 3, 1, 1, 1), torch.ones(4, 1))
    avancer.assert_called_once()
    torch.testing.assert_close(avancer.call_args.args[0], attendu)


@pytest.mark.parametrize("classe", [RNN, GRU])
def test_sortie_directe_sans_memoire(classe):
    """Transmettre le latent même quand la récurrence ne peut rien retenir."""
    modele = classe(1, 1, 1, "conjoint", dimension=4, memoire=2,
                    entree_sortie="latent_action_memoire")
    with torch.no_grad():
        for parametre in modele.parameters():
            parametre.zero_()
        # Seule la coordonnée du latent traverse les deux projections.
        modele.sortie[0].weight[0, 0] = 1
        modele.sortie[2].weight[0, 0] = 1
    latents = torch.tensor([[1.], [3.]])
    sortie, memoire = modele.avancer(latents, torch.ones(2, 1))
    torch.testing.assert_close(memoire, torch.zeros(2, 1, 2))
    torch.testing.assert_close(sortie, latents)


def test_mlp_refuse_une_autre_architecture():
    """1. Citer l'architecture reçue et celle attendue."""
    with pytest.raises(ValueError, match="\"mlp\", ici 'utils.custom.rnn.GRU'"):
        MLP(2, 2, 1, "separe", {"architecture": "utils.custom.rnn.GRU"})


@pytest.mark.parametrize("classe, cellule", CELLULES)
def test_ordre_de_lecture(classe, cellule):
    """2. Lire les images dans l'ordre, la touche collée à la dernière."""
    torch.manual_seed(0)
    modele = classe(2, 3, 1, "separe", dimension=4)
    reference = cellule(4, 4)
    reference.load_state_dict({
        nom.removesuffix("_l0"): poids
        for nom, poids in modele.recurrence.state_dict().items()
    })
    ancienne, milieu, recente = torch.tensor([[1., 0.], [0., 2.], [-1., 1.]])
    touche = torch.tensor([1.])

    memoire = torch.zeros(1, 4)
    for latent, commande in ((ancienne, 0 * touche), (milieu, 0 * touche),
                             (recente, touche)):
        element = modele.entree(torch.cat((latent, commande)))
        memoire = reference(element[None], memoire)

    historique = torch.stack((ancienne, milieu, recente))[None]
    torch.testing.assert_close(
        modele(historique, touche[None]), modele.sortie(memoire)
    )


def test_changement_nul():
    """3. Avec predict_delta, prédire 0 garde le latent de la dernière image."""
    modele = GRU(2, 2, 1, "separe", True, dimension=4)
    nn.init.zeros_(modele.sortie.weight)
    nn.init.zeros_(modele.sortie.bias)
    historique = torch.tensor([[[1., 2.], [3., 4.]]])
    assert torch.equal(modele(historique, torch.ones(1, 1)), torch.tensor([[3., 4.]]))


def test_memoire_remise_a_zero():
    """4. Une autre partie lue entre-temps ne change pas la prédiction."""
    torch.manual_seed(0)
    modele = GRU(2, 2, 1, "separe", dimension=4)
    partie, autre = torch.zeros(1, 2, 2), torch.full((1, 2, 2), 5.)
    touche = torch.ones(1, 1)
    premiere = modele(partie, touche)
    assert not torch.equal(modele(autre, touche), premiere)
    assert torch.equal(modele(partie, touche), premiere)


@pytest.fixture
def chemin(experience_ae):
    """Choisir une petite dynamique GRU dans le TOML temporaire."""
    chemin = experience_ae()
    regler(chemin, "autoencodeur", nom="ae")
    regler(chemin, "dynamique", nom="dyn", architecture="utils.custom.rnn.GRU",
           architecture_params={"dimension": 4})
    return chemin


@pytest.mark.parametrize("classe", [RNN, GRU, Transformer])
def test_entrainement_et_rechargement(chemin, classe):
    """5. Retrouver sur disque la classe, sa taille et ses prédictions."""
    regler(chemin, "dynamique", architecture=f"{classe.__module__}.{classe.__name__}")
    entraines = []
    original = WorldModel.entrainer

    def suivre(modele, *arguments, **parametres):
        entraines.append(modele)
        return original(modele, *arguments, **parametres)

    with patch.object(WorldModel, "entrainer", suivre):
        sorties = entrainer(chemin)
    recharge, _ = charger_world_model(
        "demo", sorties.world_model.name, racine=chemin.parent / "runs"
    )
    assert type(recharge.dynamique) is classe
    assert recharge.dynamique.dimension == 4
    assert recharge.fige
    poids = entraines[0].state_dict()
    for nom, valeur in recharge.state_dict().items():
        assert torch.equal(valeur, poids[nom]), nom
    historique = torch.rand(3, 4, 1, 8, 8)
    touches = torch.tensor([[0.], [1.], [0.]])
    with torch.inference_mode():
        attendu = entraines[0].eval()(historique, touches)
        # Deux copies d'une couche récurrente de PyTorch peuvent différer d'un arrondi.
        torch.testing.assert_close(recharge(historique, touches), attendu)


@pytest.mark.parametrize("pas_latents, attendus", [(5, [1, 7]), (-1, [1])])
def test_passages_par_l_encodeur(monkeypatch, pas_latents, attendus):
    """6. Encoder 2 images avant les pas du schéma de models/dynamiques."""
    bloc = dict(canaux=[], kernel_size=[], stride=[], padding=[], activation=[])
    ae = AutoencodeurConvolutif((1, 1, 1), dict(
        architecture="conv", encodage="separe", dimension_latente=2,
        encodeur=bloc, decodeur=bloc,
    ), 2)
    simulation = Simulation(WorldModel(ae, GRU(2, 2, 1, "separe", dimension=4)), ["x"],
                            pas_latents=pas_latents)
    original, encodes = ae.encoder, []

    def encoder(images):
        assert images.shape[:2] == (1, 2)
        encodes.append(pas)
        return original(images)

    monkeypatch.setattr(ae, "encoder", encoder)
    simulation.reinitialiser(torch.zeros(1, 1, 1, dtype=torch.uint8))
    for pas in range(1, 9):
        simulation.step([])
    assert encodes == attendus


@pytest.mark.parametrize("section, reglages, erreur", [
    ("dynamique", {"architecture": "utils.custom.rnn.LSTM"}, "introuvable.*LSTM"),
    ("dynamique", {"architecture": "torch.nn.GRU"}, "doit hériter de Dynamique"),
    ("dynamique", {"architecture_params": {"taille": 4}}, "taille"),
    ("dynamique", {"architecture_params": {"dimension": 0}}, "dimension.*positif"),
])
def test_reglages_refuses(chemin, section, reglages, erreur):
    """7. Expliquer le refus avant de créer le moindre dossier de résultats."""
    verifier_refus(chemin, section, reglages, erreur)


def verifier_refus(chemin, section, reglages, erreur):
    """Lancer l'entraînement et vérifier l'erreur et l'absence de résultats."""
    regler(chemin, section, **reglages)
    with pytest.raises(ValueError, match=erreur):
        entrainer(chemin)
    assert not (chemin.parent / "runs").exists()


def test_memoire_apres_chaque_image():
    """8. Donner 2 valeurs par image, égales à celles d'une lecture plus courte."""
    torch.manual_seed(0)
    modele = GRU(2, 3, 1, "separe", dimension=8, memoire=2)
    latents = torch.rand(4, 3, 2)
    memoires = modele.memoires(latents)
    assert memoires.shape == (4, 3, 2)
    # La mémoire après une image ne dépend pas des images suivantes.
    torch.testing.assert_close(modele.memoires(latents[:, :1]), memoires[:, :1])
    lues = []
    modele.recurrence.register_forward_hook(lambda *appel: lues.append(appel[2][0]))
    for touche in (0., 1.):
        modele(latents, torch.full((4, 1), touche))
        # La touche n'est lue qu'avec la dernière image.
        torch.testing.assert_close(lues[-1][:, :2], memoires[:, :2])
    torch.testing.assert_close(lues[0], memoires)
    assert not torch.allclose(lues[1][:, 2], memoires[:, 2])


def test_memoire_selon_l_image_precedente():
    """9. Séparer l'aller du retour, alors que la dernière image est la même."""
    torch.manual_seed(0)
    modele = GRU(2, 2, 1, "separe", dimension=8, memoire=2)
    aller = torch.tensor([[[0., 1.], [1., 1.]]])
    retour = torch.tensor([[[2., 1.], [1., 1.]]])
    assert torch.equal(modele.latents_visibles(aller)[:, -1],
                       modele.latents_visibles(retour)[:, -1])
    ecart = modele.memoires(aller)[0, -1] - modele.memoires(retour)[0, -1]
    assert ecart.norm() > 1e-3


@pytest.mark.parametrize("classe", [RNN, GRU])
def test_memoire_nulle_refusee(classe):
    """10. Citer le réglage fautif."""
    with pytest.raises(ValueError, match="memoire doit être un entier positif"):
        classe(2, 2, 1, "separe", memoire=0)


def test_transformer_ordre_des_images():
    """11. Distinguer les mêmes images lues dans l'autre sens."""
    torch.manual_seed(0)
    modele = Transformer(2, 3, 1, "separe").eval()
    latents, touche = torch.tensor([[[1., 0.], [0., 2.], [-1., 1.]]]), torch.ones(1, 1)
    ecart = modele(latents, touche) - modele(latents.flip(1), touche)
    # Sans positions, l'écart se limiterait aux arrondis, vers 1e-7.
    assert ecart.norm() > 1e-4


def test_transformer_masque_causal():
    """12. L'état d'une image ne dépend pas des suivantes, même avec 2 couches."""
    torch.manual_seed(0)
    modele = Transformer(2, 3, 1, "separe", couches=2).eval()
    latents = torch.rand(1, 3, 2)
    modifies = latents.clone()
    modifies[:, 2] += 5
    etats, autres = modele.memoires(latents), modele.memoires(modifies)
    torch.testing.assert_close(autres[:, :2], etats[:, :2])
    assert (autres[:, 2] - etats[:, 2]).norm() > 1e-2


@pytest.mark.parametrize("section, reglages, erreur", [
    ("dynamique", {"architecture_params": {"dimension": 30}}, "divisible.*tetes = 4"),
    ("dynamique", {"architecture_params": {"couches": 0}}, "couches.*positif"),
    ("dynamique", {"architecture_params": {"memoire": 2}}, "memoire"),
])
def test_transformer_reglages_refuses(chemin, section, reglages, erreur):
    """13. Expliquer le refus avant de créer le moindre dossier de résultats."""
    regler(chemin, "dynamique", architecture="utils.custom.transformer.Transformer",
           architecture_params={})
    verifier_refus(chemin, section, reglages, erreur)
