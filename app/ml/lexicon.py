"""Listas de palabras que usa el extractor de señales del lenguaje.

Todo el análisis de alztest se apoya en listas como estas, escritas a mano,
en lugar de un modelo de lenguaje "caja negra". La ventaja es que cualquier
persona puede abrir este archivo y ver exactamente qué cuenta como muletilla,
como palabra vacía o como detalle de la imagen.

Hay una versión en español (la que usa el producto) y otra en inglés (para
poder entrenar con DementiaBank, que está en inglés).

La imagen es la "Cookie Theft" (robo de galletas) del Boston Diagnostic
Aphasia Examination (Goodglass y Kaplan, 1972). Las unidades de información
siguen la idea de Croisile et al. (1996): cuántos elementos clave de la escena
nombra la persona.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PictureDetail:
    """Un elemento clave de la imagen y las palabras que lo nombran.

    Una palabra que termina en "*" acepta cualquier final:
    "galleta*" reconoce "galleta", "galletas" y "galletita".
    """

    name: str
    words: tuple[str, ...]


@dataclass(frozen=True)
class Lexicon:
    """Todas las listas de palabras de un idioma."""

    language: str
    function_words: frozenset[str]
    pronouns: frozenset[str]
    vague_words: frozenset[str]
    fillers: frozenset[str]
    word_finding_phrases: tuple[str, ...]
    picture_details: tuple[PictureDetail, ...]


# ---------------------------------------------------------------------------
# Español
# ---------------------------------------------------------------------------

SPANISH = Lexicon(
    language="es",
    # Palabras gramaticales: artículos, preposiciones, conjunciones y verbos
    # auxiliares. No aportan contenido por sí solas.
    function_words=frozenset(
        """
        el la los las un una unos unas lo al del de a en con por para sin sobre
        entre hacia hasta desde tras y e o u ni que pero sino porque como cuando
        donde si no ya muy más menos también tampoco entonces luego pues así
        es son está están estaba estaban era eran ser estar hay había ha han he
        tiene tienen va van voy vamos se me te le les nos mi mis tu tus su sus
        él ella ellos ellas yo vos usted ustedes eso esto aquello este esta estos
        estas ese esa esos esas aquel aquella
        """.split()
    ),
    # Pronombres que reemplazan a una persona o cosa sin nombrarla.
    pronouns=frozenset("él ella ellos ellas eso esto aquello lo le les".split()),
    # Palabras "vacías": señalan algo sin decir qué es.
    vague_words=frozenset("cosa cosas coso cosito algo ahí allí allá aquí acá".split()),
    # Muletillas y sonidos de duda.
    fillers=frozenset("eh ehh ehm em emm mm mmm mhm ah ahh uh um".split()),
    # Frases que aparecen cuando una palabra "no sale".
    word_finding_phrases=(
        "cómo se llama",
        "como se llama",
        "cómo se dice",
        "como se dice",
        "no me sale",
        "no me acuerdo",
        "no recuerdo",
        "no sé cómo",
        "no se como",
    ),
    picture_details=(
        PictureDetail("niño", ("niño", "nene", "chico", "chiquito", "muchacho", "hijo")),
        PictureDetail("niña", ("niña", "nena", "chica", "chiquita", "muchacha", "hija", "hermanita")),
        PictureDetail("mujer", ("mujer", "madre", "mamá", "señora")),
        PictureDetail("galletas", ("galleta*",)),
        PictureDetail("frasco", ("frasco*", "tarro*", "bote")),
        PictureDetail("banquito", ("banco", "banquito", "taburete", "banqueta")),
        PictureDetail("se cae", ("cae", "caer*", "cayendo", "cayó", "caída")),
        PictureDetail("armario", ("armario*", "alacena*", "estante*", "repisa*")),
        PictureDetail("platos", ("plato", "platos", "vajilla", "taza*")),
        PictureDetail("trapo", ("trapo", "repasador", "toalla")),
        PictureDetail("fregadero", ("fregadero", "lavaplatos", "pileta", "lavadero")),
        PictureDetail("agua", ("agua",)),
        PictureDetail("se desborda", ("desbord*", "rebals*", "derram*", "rebos*")),
        PictureDetail("ventana", ("ventana*",)),
        PictureDetail("cortinas", ("cortina*",)),
        PictureDetail("cocina", ("cocina",)),
    ),
)


# ---------------------------------------------------------------------------
# Inglés (solo para entrenar con corpus en inglés, como DementiaBank)
# ---------------------------------------------------------------------------

ENGLISH = Lexicon(
    language="en",
    function_words=frozenset(
        """
        the a an of to in on at by for with from into onto over under up down out
        and or but so because if then than as that which who whom whose this these
        those there here is are was were be been being am do does did have has had
        will would can could should may might must not no it its he she they them
        his her their we us our i me my you your one
        """.split()
    ),
    pronouns=frozenset("he she they him her them it this that these those".split()),
    vague_words=frozenset("thing things stuff something there here".split()),
    fillers=frozenset("uh um er ah eh hm hmm mm mhm".split()),
    word_finding_phrases=(
        "what do you call",
        "what's it called",
        "what is it called",
        "i don't know what",
        "i can't remember",
        "i forget",
    ),
    picture_details=(
        PictureDetail("boy", ("boy", "son", "brother", "kid")),
        PictureDetail("girl", ("girl", "daughter", "sister")),
        PictureDetail("woman", ("woman", "mother", "mom", "lady")),
        PictureDetail("cookies", ("cookie*",)),
        PictureDetail("jar", ("jar*",)),
        PictureDetail("stool", ("stool*",)),
        PictureDetail("falling", ("fall*", "tip*", "topple*")),
        PictureDetail("cupboard", ("cupboard*", "cabinet*", "shel*")),
        PictureDetail("dishes", ("dish*", "plate*", "cup*")),
        PictureDetail("cloth", ("cloth", "towel", "rag")),
        PictureDetail("sink", ("sink",)),
        PictureDetail("water", ("water",)),
        PictureDetail("overflowing", ("overflow*", "spill*", "run*")),
        PictureDetail("window", ("window*",)),
        PictureDetail("curtains", ("curtain*",)),
        PictureDetail("kitchen", ("kitchen",)),
    ),
)


LEXICONS: dict[str, Lexicon] = {"es": SPANISH, "en": ENGLISH}


def get_lexicon(language: str) -> Lexicon:
    """Devuelve las listas de palabras del idioma pedido ("es" o "en")."""
    if language not in LEXICONS:
        supported = ", ".join(sorted(LEXICONS))
        raise ValueError(f"Idioma '{language}' no soportado. Opciones: {supported}.")
    return LEXICONS[language]
