import os
import re
import threading
import time
from collections import Counter

from flask import Flask, flash, jsonify, redirect, render_template, request, url_for

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "changez-moi-par-une-cle-secrete")
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024  # 1 Mo max par requête
app.json.ensure_ascii = False  # affiche correctement l'arabe dans l'API JSON

# Modèle multilingue (anglais, français, arabe, etc.), environ 540 Mo
NOM_MODELE = os.environ.get(
    "MODELE_SENTIMENT",
    "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
)
MAX_CARACTERES = 5000
MAX_PHRASES = 40

LANGUES = {"fr": "Français", "en": "English", "ar": "العربية"}
CLES = ("positif", "neutre", "negatif")

META = {
    "positif": {"libelle": "Positif", "emoji": "😊", "classe": "success"},
    "neutre": {"libelle": "Neutre", "emoji": "😐", "classe": "secondary"},
    "negatif": {"libelle": "Négatif", "emoji": "😠", "classe": "danger"},
}


# ======================================================================
# NORMALISATION ET TOKENISATION
# ======================================================================
_TASHKEEL = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0640]")


def normaliser(texte: str) -> str:
    """Minuscules + normalisation de l'arabe (diacritiques, alif, ya, ta marbouta)."""
    texte = _TASHKEEL.sub("", texte)
    texte = re.sub("[إأآٱ]", "ا", texte)
    texte = texte.replace("ى", "ي").replace("ة", "ه")
    return texte.lower()


def tokeniser(texte: str) -> list:
    return re.findall(r"\w+", normaliser(texte))


def variantes(mot: str) -> set:
    """Variantes d'un mot arabe : sans « ال » et sans « ة/ه » final."""
    v = {mot}
    if mot.startswith("ال") and len(mot) > 4:
        v.add(mot[2:])
    for x in list(v):
        if x.endswith("ه") and len(x) > 3:
            v.add(x[:-1])
    return v


# ======================================================================
# LEXIQUES (utilisés pour le repli, les mots-clés et la détection de langue)
# ======================================================================
LEXIQUES_BRUTS = {
    "fr": {
        "pos": """bon bonne bien excellent excellente super génial géniale magnifique parfait
            parfaite heureux heureuse content contente aime adore formidable merveilleux
            merveilleuse fantastique agréable satisfait satisfaite recommande rapide joli
            jolie beau belle incroyable sympa top bravo merci qualité meilleur meilleure
            ravi ravie plaisir facile utile efficace superbe génialissime""",
        "neg": """mauvais mauvaise mal nul nulle horrible terrible déteste décevant décevante
            déçu déçue triste lent lente cher chère problème pire affreux affreuse
            catastrophique arnaque inutile difficile ennuyeux ennuyeuse colère énervé
            désagréable médiocre cassé honte dégoûtant insatisfait lamentable""",
        "negations": "pas jamais aucun aucune sans ni",
    },
    "en": {
        "pos": """good great excellent amazing love loved like happy wonderful fantastic
            perfect best awesome nice beautiful enjoy enjoyed recommend pleased easy useful
            fast brilliant superb delighted lovely outstanding""",
        "neg": """bad terrible awful horrible hate hated worst poor disappointing disappointed
            sad slow expensive problem useless boring angry broken waste ugly difficult
            annoying disgusting scam mediocre""",
        "negations": "not no never t nothing without cannot neither nor",
    },
    "ar": {
        "pos": """جيد ممتاز رائع جميل احب أحببت سعيد مذهل عظيم ممتع مفيد سريع شكرا فرح سعادة
            افضل أفضل لطيف مريح نظيف انصح أنصح ناجح مبهر محترم متميز""",
        "neg": """سيء سيئ رديء فظيع اكره أكره حزين بطيء غالي مشكلة اسوا أسوأ سخيف ممل مزعج غاضب
            مكسور خيبه مخيب فاشل قبيح صعب احتيال كارثه مقرف ضعيف""",
        "negations": "لا لم لن ليس ليست ما غير بدون عدم",
    },
}

STOPWORDS_BRUTS = {
    "fr": """le la les un une des du de et en à au aux ce cet cette ces je tu il elle nous vous
        ils elles on est sont était être a ont avoir pour par sur dans avec que qui ne pas
        plus mais ou donc car se sa son ses mon ma mes ton ta tes leur leurs y d l c s n j m
        t qu très tout tous été suis es sommes êtes ça cela ceci""",
    "en": """the a an and or but is are was were be been to of in on at for with that this it
        its i you he she we they my your his her our their as by from not have has had do
        does did so very am me him them us what which who""",
    "ar": """في من على الى إلى عن مع هذا هذه ذلك تلك هو هي هم انا أنا نحن انت أنت كان كانت يكون
        التي الذي الذين ان أن إن و ثم او أو لكن كل قد لقد ما لا لم لن هناك هنا كما حتى""",
}


def _construire(brut: str) -> set:
    return {normaliser(m) for m in brut.split()}


LEXIQUES = {
    langue: {cle: _construire(valeur) for cle, valeur in lex.items()}
    for langue, lex in LEXIQUES_BRUTS.items()
}
STOPWORDS = {langue: _construire(brut) for langue, brut in STOPWORDS_BRUTS.items()}


# ======================================================================
# DÉTECTION DE LA LANGUE
# ======================================================================
def detecter_langue(texte: str) -> str:
    lettres = re.findall(r"[^\W\d_]", texte)
    if not lettres:
        return "en"
    arabes = re.findall(r"[\u0600-\u06FF\u0750-\u077F]", texte)
    if len(arabes) / len(lettres) > 0.3:
        return "ar"

    mots = tokeniser(texte)
    score_fr = sum(1 for m in mots if m in STOPWORDS["fr"])
    score_en = sum(1 for m in mots if m in STOPWORDS["en"])
    score_fr += len(re.findall(r"[éèêàçùôîâû]", texte.lower()))
    return "fr" if score_fr > score_en else "en"


# ======================================================================
# MOTEUR 1 : MODÈLE IA (transformers)
# ======================================================================
_pipeline = None
_erreur_ia = None
_verrou = threading.Lock()


def obtenir_pipeline():
    """Charge le modèle une seule fois. Retourne None s'il est indisponible."""
    global _pipeline, _erreur_ia
    if _pipeline is not None or _erreur_ia is not None:
        return _pipeline
    with _verrou:
        if _pipeline is None and _erreur_ia is None:
            try:
                from transformers import pipeline

                _pipeline = pipeline(
                    "text-classification", model=NOM_MODELE, top_k=None
                )
            except Exception as e:  # transformers/torch absents, pas de réseau...
                _erreur_ia = str(e)
    return _pipeline


def scorer_ia(phrases: list) -> list:
    pipe = obtenir_pipeline()
    sorties = pipe(phrases, truncation=True, max_length=512, batch_size=8)
    if sorties and isinstance(sorties[0], dict):
        sorties = [sorties]

    resultats = []
    for sortie in sorties:
        p = {"positif": 0.0, "neutre": 0.0, "negatif": 0.0}
        for item in sortie:
            etiquette = item["label"].lower()
            if etiquette.startswith("pos"):
                p["positif"] = float(item["score"])
            elif etiquette.startswith("neg"):
                p["negatif"] = float(item["score"])
            else:
                p["neutre"] = float(item["score"])
        resultats.append(p)
    return resultats


# ======================================================================
# MOTEUR 2 : LEXIQUE (repli rapide, sans téléchargement)
# ======================================================================
def scorer_lexique(texte: str, langue: str) -> dict:
    lex = LEXIQUES[langue]
    mots = tokeniser(texte)
    pos = neg = 0
    for i, mot in enumerate(mots):
        formes = variantes(mot)
        est_pos = bool(formes & lex["pos"])
        est_neg = bool(formes & lex["neg"])
        if not (est_pos or est_neg):
            continue
        negation = bool(set(mots[max(0, i - 3):i]) & lex["negations"])
        if est_pos != negation:  # positif sans négation, ou négatif nié
            pos += 1
        else:
            neg += 1
    total = pos + neg + 1
    return {"positif": pos / total, "negatif": neg / total, "neutre": 1 / total}


# ======================================================================
# ANALYSE GLOBALE
# ======================================================================
def decouper_phrases(texte: str) -> list:
    morceaux = re.split(r"(?<=[.!?؟…])\s+|\n+", texte)
    phrases = [m.strip() for m in morceaux if m and m.strip()]
    return phrases[:MAX_PHRASES] or [texte]


def mots_cles(texte: str, langue: str, nombre: int = 10) -> list:
    lex = LEXIQUES[langue]
    compteur = Counter(
        m
        for m in tokeniser(texte)
        if m not in STOPWORDS[langue] and not m.isdigit() and len(m) >= 3
    )
    resultat = []
    for mot, n in compteur.most_common(nombre):
        formes = variantes(mot)
        if formes & lex["pos"]:
            classe = "success"
        elif formes & lex["neg"]:
            classe = "danger"
        else:
            classe = "secondary"
        resultat.append({"mot": mot, "n": n, "classe": classe})
    return resultat


def analyser_texte(texte: str, langue_choisie: str = "auto", moteur: str = "ia") -> dict:
    debut = time.time()
    texte = texte.strip()[:MAX_CARACTERES]

    langue = detecter_langue(texte) if langue_choisie not in LANGUES else langue_choisie
    phrases = decouper_phrases(texte)

    # --- Choix du moteur
    scores, moteur_utilise, avertissement = None, "lexique", None
    if moteur == "ia":
        if obtenir_pipeline() is not None:
            try:
                scores = scorer_ia(phrases)
                moteur_utilise = "ia"
            except Exception as e:
                avertissement = f"Erreur du modèle IA ({e}). Lexique utilisé à la place."
        else:
            avertissement = (
                "Le modèle IA n'est pas disponible (installez « transformers » et "
                "« torch »). Le moteur à lexique a été utilisé à la place."
            )
    if scores is None:
        scores = [scorer_lexique(p, langue) for p in phrases]

    # --- Score global (moyenne pondérée par la longueur des phrases)
    poids = [max(len(p), 1) for p in phrases]
    total = sum(poids)
    globaux = {
        cle: sum(s[cle] * w for s, w in zip(scores, poids)) / total for cle in CLES
    }
    label = max(globaux, key=globaux.get)
    polarite = globaux["positif"] - globaux["negatif"]

    # --- Détail par phrase
    detail = []
    for phrase, s in zip(phrases, scores):
        lab = max(s, key=s.get)
        detail.append(
            {
                "texte": phrase,
                "polarite": round(s["positif"] - s["negatif"], 2),
                "confiance": round(s[lab] * 100),
                **META[lab],
            }
        )

    return {
        "texte": texte,
        "langue": langue,
        "langue_nom": LANGUES[langue],
        "rtl": langue == "ar",
        "label": label,
        "confiance": round(globaux[label] * 100, 1),
        "polarite": round(polarite, 3),
        "position": round((polarite + 1) / 2 * 100, 1),  # position sur la jauge
        "scores": {k: round(v * 100, 1) for k, v in globaux.items()},
        "nb_mots": len(tokeniser(texte)),
        "nb_phrases": len(phrases),
        "mots_cles": mots_cles(texte, langue),
        "phrases": detail,
        "moteur": moteur_utilise,
        "avertissement": avertissement,
        "temps": round(time.time() - debut, 3),
        **META[label],
    }


# ======================================================================
# ROUTES
# ======================================================================
@app.route("/")
def index():
    return render_template("index.html", r=None, texte="", langue_choisie="auto", moteur="ia")


@app.route("/analyse", methods=["GET", "POST"])
def analyse():
    if request.method == "GET":
        return redirect(url_for("index"))

    texte = request.form.get("rawtext", "").strip()
    langue_choisie = request.form.get("langue", "auto")
    moteur = request.form.get("moteur", "ia")

    if not texte:
        flash("Veuillez saisir un texte à analyser.", "warning")
        return redirect(url_for("index"))
    if len(texte) > MAX_CARACTERES:
        flash(f"Texte tronqué à {MAX_CARACTERES} caractères.", "info")

    try:
        resultat = analyser_texte(texte, langue_choisie, moteur)
    except Exception as e:
        flash(f"Erreur lors de l'analyse : {e}", "danger")
        return redirect(url_for("index"))

    return render_template(
        "index.html", r=resultat, texte=texte, langue_choisie=langue_choisie, moteur=moteur
    )


@app.route("/api/analyse", methods=["POST"])
def api_analyse():
    """Exemple : curl -X POST -H "Content-Type: application/json"
    -d '{"texte": "J'adore ce produit !"}' http://127.0.0.1:5000/api/analyse"""
    donnees = request.get_json(silent=True) or {}
    texte = (donnees.get("texte") or "").strip()
    if not texte:
        return jsonify(erreur="Le champ « texte » est obligatoire."), 400
    resultat = analyser_texte(
        texte, donnees.get("langue", "auto"), donnees.get("moteur", "ia")
    )
    return jsonify(resultat)


def prechauffer():
    """Charge le modèle en arrière-plan pour accélérer la première analyse."""
    threading.Thread(target=obtenir_pipeline, daemon=True).start()


if __name__ == "__main__":
    prechauffer()
    app.run(debug=True, use_reloader=False)